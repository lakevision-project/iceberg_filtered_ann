"""GPU index build (cuVS): same blob layout, comparable recall, write path wiring.

Synthetic vectors only (no data/ directory, no network). Every test but the
last needs cuVS, CuPy and a CUDA device, and is skipped otherwise. What is
pinned down:

  1. kernels     gpu.assign picks the nearest centroid, in chunks or not;
                 gpu.kmeans returns finite centroids; small inputs get
                 min(k, rows) clusters
  2. blob        a GPU-built blob is a valid IFVI blob (postings are a
                 permutation, offsets consistent) and round-trips
  3. recall      GPU- and CPU-built files of the same rows search with
                 comparable recall@10 against exact search
  4. write path  write_indexed_table / attach_indexes with gpu=True give a
                 table every front end searches exactly at full probe
  5. fail fast   gpu=True without a usable GPU raises before any work

Run from the repo root:  .venv/bin/pytest -q tests/test_gpu.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pyarrow as pa
import pyarrow.fs as pafs
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from lakehouse_ann import gpu                                            # noqa: E402
from lakehouse_ann.build import assign, build_blob, embedding_matrix, index_table  # noqa: E402
from lakehouse_ann.format import parse, serialize                        # noqa: E402
from lakehouse_ann.iceberg import create_table_from_files, vector_search  # noqa: E402
from lakehouse_ann.search import DISTANCE_COL, SearchConfig, search_file  # noqa: E402
from lakehouse_ann.write import attach_indexes, write_indexed_table      # noqa: E402

needs_gpu = pytest.mark.skipif(not gpu.available(), reason="needs cuVS, CuPy and a CUDA device")

DIM = 32
FULL = 10_000                     # nprobe that covers every cluster -> exact answers


def _vectors(n, seed=0, topics=50):
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((topics, DIM)).astype(np.float32) * 3
    return centers[rng.integers(0, topics, n)] + rng.standard_normal((n, DIM)).astype(np.float32)


def _table(n, seed):
    rng = np.random.default_rng(seed + 1000)
    v = _vectors(n, seed)
    return pa.table({
        "id": np.arange(n, dtype=np.int64) + seed * 100_000,
        "category": rng.choice(["tech", "news", "sports"], n),
        "embedding": pa.FixedSizeListArray.from_arrays(pa.array(v.ravel()), DIM),
    })


def _exact(src, q, mask=None, k=10):
    d = np.linalg.norm(embedding_matrix(src["embedding"]) - q, axis=1)
    if mask is not None:
        d[~mask] = np.inf
    return set(src["id"].to_numpy()[np.argsort(d)[:k]].tolist())


@needs_gpu
def test_assign_is_nearest_centroid():
    x = _vectors(20_000)
    cent = gpu.kmeans(x, 64)
    assert cent.shape == (64, DIM) and cent.dtype == np.float32 and np.isfinite(cent).all()
    d = ((x.astype(np.float64)[:, None, :] - cent.astype(np.float64)[None]) ** 2).sum(-1)
    rows, best = np.arange(len(x)), d.min(1)
    a_cpu = assign(x, cent)
    # chunk sizes that made cuvs kmeans.predict (26.10) pick a farther cluster
    for chunk in (None, 3000, 256):
        a_gpu = gpu.assign(x, cent, chunk=chunk)
        assert a_gpu.dtype == np.int64 and a_gpu.shape == (len(x),)
        assert np.all(d[rows, a_gpu] <= best * (1 + 1e-5)), chunk      # nearest, up to float32 ties
        assert (a_gpu == a_cpu).mean() > 0.999


@needs_gpu
@pytest.mark.parametrize("n,k", [(1, 8), (10, 64), (500, 8)])
def test_small_inputs(n, k):
    blob = build_blob(_vectors(n), k, gpu=True)
    assert blob.n_clusters == min(k, n) and blob.n_rows == n
    assert sorted(blob.postings.tolist()) == list(range(n))


@needs_gpu
def test_gpu_blob_is_valid_and_roundtrips():
    x = _vectors(5000, seed=3)
    b = build_blob(x, 32, gpu=True)
    assert b.n_clusters == 32 and b.n_rows == 5000
    assert int(b.offsets[0]) == 0 and int(b.offsets[-1]) == 5000
    assert np.all(np.diff(b.offsets.astype(np.int64)) >= 0)
    assert sorted(b.postings.tolist()) == list(range(5000))
    for c in range(b.n_clusters):                       # ascending row ids within a cluster
        p = b.posting(c)
        assert np.all(np.diff(p.astype(np.int64)) > 0)
    b2 = parse(serialize(b))
    assert np.array_equal(b2.postings, b.postings) and np.array_equal(b2.offsets, b.offsets)
    np.testing.assert_array_equal(b2.centroids, b.centroids)


@needs_gpu
def test_recall_matches_cpu(tmp_path):
    src = _table(30_000, seed=5)
    paths = {}
    for name, use_gpu in (("cpu", False), ("gpu", True)):
        paths[name] = str(tmp_path / f"{name}.parquet")
        index_table(src, paths[name], "embedding", 128, row_group_size=512,
                    compress_embedding=True, gpu=use_gpu)
    E = embedding_matrix(src["embedding"])
    ids = src["id"].to_numpy()
    rng = np.random.default_rng(9)
    queries = E[rng.integers(0, len(E), 30)] + 0.3 * rng.standard_normal((30, DIM)).astype(np.float32)
    fs = pafs.LocalFileSystem()
    recall = {}
    for name, path in paths.items():
        out_schema = pa.schema([pa.field("id", pa.int64()), pa.field(DISTANCE_COL, pa.float32())])
        hits = 0
        for q in queries:
            want = set(ids[np.argsort(np.linalg.norm(E - q, axis=1))[:10]].tolist())
            with fs.open_input_file(path) as f:
                got = search_file(f, path, "embedding", q, SearchConfig(k=10, nprobe=8), out_schema)
            hits += len(want & set(got["id"].to_pylist()))
        recall[name] = hits / (10 * len(queries))
    assert recall["gpu"] >= 0.9, recall
    assert recall["gpu"] >= recall["cpu"] - 0.03, recall


@pytest.fixture()
def cat(tmp_path):
    from pyiceberg.catalog.sql import SqlCatalog
    return SqlCatalog("t", uri=f"sqlite:///{tmp_path}/cat.db", warehouse=f"file://{tmp_path}/wh")


@needs_gpu
def test_write_indexed_table_with_gpu(cat, tmp_path):
    staging = tmp_path / "staging"
    staging.mkdir()
    tables = [_table(3000, s) for s in range(2)]
    for i, t in enumerate(tables):
        pq.write_table(t, staging / f"part-{i}.parquet")
    src = pa.concat_tables(tables)
    t = write_indexed_table(cat, "vec.docs", str(staging / "*.parquet"), "embedding",
                            partition_by=["category"], n_clusters=16, gpu=True, log=lambda *a: None)
    assert sum(f.file.record_count for f in t.scan().plan_files()) == src.num_rows
    q = embedding_matrix(src["embedding"])[42] + 0.05
    mask = src["category"].to_numpy(zero_copy_only=False) == "news"
    got = vector_search(t, "embedding", q, k=10, row_filter="category = 'news'",
                        nprobe=FULL, selected_fields=("id",))
    assert set(got["id"].to_pylist()) == _exact(src, q, mask)


@needs_gpu
def test_attach_indexes_with_gpu(cat, tmp_path):
    d = tmp_path / "plain"
    d.mkdir()
    tables, paths = [_table(2000, s) for s in range(2)], []
    for i, t in enumerate(tables):
        p = str(d / f"part-{i}.parquet")
        pq.write_table(t, p, row_group_size=500)
        paths.append(p)
    tbl = create_table_from_files(cat, "vec.plain", paths)
    entries, skipped = attach_indexes(tbl, "embedding", n_clusters=8, gpu=True, log=lambda *a: None)
    assert len(entries) == 2 and not skipped
    src = pa.concat_tables(tables)
    q = embedding_matrix(src["embedding"])[7] + 0.05
    got = vector_search(cat.load_table("vec.plain"), "embedding", q, k=10, nprobe=FULL,
                        selected_fields=("id",))
    assert set(got["id"].to_pylist()) == _exact(src, q)


def test_gpu_flag_fails_fast_without_cuda(cat, tmp_path, monkeypatch):
    monkeypatch.setattr(gpu, "available", lambda: False)
    pq.write_table(_table(100, 0), tmp_path / "in.parquet")
    with pytest.raises(RuntimeError, match="needs cuVS"):
        write_indexed_table(cat, "vec.docs", str(tmp_path / "in.parquet"), "embedding",
                            gpu=True, log=lambda *a: None)
    with pytest.raises(Exception):                      # nothing was created
        cat.load_table("vec.docs")

"""GPU search (cuVS IVF-Flat over the stored per-file IVF): same answers as the CPU reader.

Synthetic vectors only, local catalog. Every test needs cuVS, CuPy and a CUDA
device, and is skipped otherwise. What is pinned down:

  1. parity      GpuIndex.search_batch returns the rows and distances
                 iceberg.vector_search returns, at partial and full probe
  2. batching    a batch gives the same rows as one query at a time
  3. filters     a partition filter prunes files and probes the rest as usual;
                 a residual filter is answered exactly over matching rows,
                 from cached columns or by reading them from the file
  4. no index    a file that lost its index (copy-on-write delete) is scanned
                 exactly
  5. deletes     positionally deleted rows are never returned
  6. streams     threads searching on their own CUDA streams get the same rows
  7. batcher     threads searching through a Batcher get the same rows, from
                 shared batches of at most max_batch queries

Run from the repo root:  .venv/bin/pytest -q tests/test_gpu_search.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from lakehouse_ann import gpu, iceberg                     # noqa: E402
from lakehouse_ann.build import embedding_matrix           # noqa: E402
from lakehouse_ann.iceberg import vector_search            # noqa: E402
from lakehouse_ann.write import write_indexed_table        # noqa: E402

pytestmark = pytest.mark.skipif(not gpu.available(), reason="needs cuVS, CuPy and a CUDA device")

DIM = 32
FULL = 10_000


def _vectors(n, seed=0, topics=50):
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((topics, DIM)).astype(np.float32) * 3
    return centers[rng.integers(0, topics, n)] + rng.standard_normal((n, DIM)).astype(np.float32)


def _source(n_files=3, rows=3000):
    parts = []
    for s in range(n_files):
        rng = np.random.default_rng(s + 1000)
        v = _vectors(rows, s)
        parts.append(pa.table({
            "id": np.arange(rows, dtype=np.int64) + s * 100_000,
            "category": rng.choice(["tech", "news", "sports"], rows),
            "embedding": pa.FixedSizeListArray.from_arrays(pa.array(v.ravel()), DIM),
        }))
    return parts


@pytest.fixture()
def table(tmp_path):
    from pyiceberg.catalog.sql import SqlCatalog
    cat = SqlCatalog("t", uri=f"sqlite:///{tmp_path}/cat.db", warehouse=f"file://{tmp_path}/wh")
    staging = tmp_path / "staging"
    staging.mkdir()
    parts = _source()
    for i, t in enumerate(parts):
        pq.write_table(t, staging / f"part-{i}.parquet")
    tbl = write_indexed_table(cat, "vec.docs", str(staging / "*.parquet"), "embedding",
                              n_clusters=16, row_group_size=256, compress_embedding=False,
                              gpu=True, log=lambda *a: None)
    return cat, tbl, pa.concat_tables(parts)


def _queries(src, n=20, seed=9):
    e = embedding_matrix(src["embedding"])
    rng = np.random.default_rng(seed)
    return e[rng.integers(0, len(e), n)] + 0.3 * rng.standard_normal((n, DIM)).astype(np.float32)


def _cpu(tbl, q, nprobe, k=10, **kw):
    got = vector_search(tbl, "embedding", q, k=k, nprobe=nprobe, selected_fields=("id",), **kw)
    return got["id"].to_numpy(), got["_distance"].to_numpy()


def _load(tbl, columns=("id", "category")):
    from lakehouse_ann.gpu_search import GpuIndex
    return GpuIndex.load(tbl, "embedding", columns=columns)


@pytest.mark.parametrize("nprobe", [1, 4, FULL])
def test_matches_cpu_vector_search(table, nprobe):
    _, tbl, src = table
    gi = _load(tbl)
    assert gi.n_rows == src.num_rows and all(f.n_clusters == 16 for f in gi.files)
    Q = _queries(src)
    d, p = gi.search_batch(Q, k=10, nprobe=nprobe)
    ids = gi.take(p, "id")
    for i, q in enumerate(Q):
        want_ids, want_d = _cpu(tbl, q, nprobe)
        assert ids[i].tolist() == want_ids.tolist()
        np.testing.assert_allclose(d[i], want_d, rtol=1e-4, atol=1e-4)


def test_batch_equals_single_queries(table):
    _, tbl, src = table
    gi = _load(tbl)
    Q = _queries(src, n=8)
    d, p = gi.search_batch(Q, k=10, nprobe=4)
    for i, q in enumerate(Q):
        d1, p1 = gi.search_batch(q, k=10, nprobe=4)
        assert p1[0].tolist() == p[i].tolist()
        np.testing.assert_allclose(d1[0], d[i], rtol=1e-5)
    t = gi.search(Q[0], k=10, nprobe=4)
    assert t.column_names == ["id", "category", "_distance"]
    assert t["id"].to_pylist() == gi.take(p[0], "id").tolist()


def test_threads_on_their_own_streams(table):
    import threading

    import cupy as cp
    _, tbl, src = table
    gi = _load(tbl)
    Q = _queries(src, n=40)
    _, want = gi.search_batch(Q, k=10, nprobe=4)
    got = np.zeros_like(want)

    def work(t):
        s = cp.cuda.Stream(non_blocking=True)
        for _ in range(3):
            for i in range(t, len(Q), 4):
                got[i] = gi.search_batch(Q[i], k=10, nprobe=4, stream=s)[1][0]

    threads = [threading.Thread(target=work, args=(t,)) for t in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert got.tolist() == want.tolist()


def test_batcher_shares_batches_between_threads(table, monkeypatch):
    import threading
    import time

    from lakehouse_ann.gpu_search import Batcher
    _, tbl, src = table
    gi = _load(tbl)
    Q = _queries(src, n=40)
    _, want = gi.search_batch(Q, k=10, nprobe=4)
    sizes, real = [], gi.search_batch

    def spy(q, *a, **kw):
        if not sizes:
            time.sleep(0.2)                            # the other threads queue up meanwhile
        sizes.append(len(q))
        return real(q, *a, **kw)

    monkeypatch.setattr(gi, "search_batch", spy)
    got = np.zeros_like(want)
    with Batcher(gi, k=10, nprobe=4, max_batch=6) as b:
        def work(t):
            for i in range(t, len(Q), 8):
                got[i] = b.search(Q[i])[1][0]

        threads = [threading.Thread(target=work, args=(t,)) for t in range(8)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        assert b.search(Q[:2])[1].tolist() == want[:2].tolist()
    assert got.tolist() == want.tolist()
    assert sum(sizes) == len(Q) + 2 and 1 < max(sizes) <= 6
    with pytest.raises(RuntimeError, match="closed"):
        b.search(Q[0])


@pytest.mark.parametrize("columns", [("id", "category"), ("id",)])
def test_residual_filter_is_exact(table, columns):
    _, tbl, src = table
    gi = _load(tbl, columns)
    e = embedding_matrix(src["embedding"])
    mask = src["category"].to_numpy(zero_copy_only=False) == "news"
    for q in _queries(src, n=5):
        d, p = gi.search_batch(q, k=10, nprobe=1, row_filter="category = 'news'")
        dist = np.linalg.norm(e - q, axis=1)
        dist[~mask] = np.inf
        want = src["id"].to_numpy()[np.argsort(dist)[:10]]
        assert set(gi.take(p[0], "id").tolist()) == set(want.tolist())


def test_partition_filter_prunes_files(tmp_path):
    from pyiceberg.catalog.sql import SqlCatalog
    cat = SqlCatalog("t", uri=f"sqlite:///{tmp_path}/cat.db", warehouse=f"file://{tmp_path}/wh")
    staging = tmp_path / "staging"
    staging.mkdir()
    for i, t in enumerate(_source(2)):
        pq.write_table(t, staging / f"part-{i}.parquet")
    tbl = write_indexed_table(cat, "vec.parts", str(staging / "*.parquet"), "embedding",
                              partition_by=["category"], n_clusters=8, gpu=True, log=lambda *a: None)
    gi = _load(tbl)
    src = pa.concat_tables(_source(2))
    for q in _queries(src, n=5):
        _, p = gi.search_batch(q, k=10, nprobe=2, row_filter="category = 'news'")
        want, _ = _cpu(tbl, q, 2, row_filter="category = 'news'")
        assert gi.take(p[0], "id").tolist() == want.tolist()
        assert set(gi.take(p[0], "category").tolist()) == {"news"}


def test_file_without_index_is_scanned_exactly(table):
    cat, tbl, src = table
    tbl.delete("id >= 100000 and id < 100010")         # rewrites that file without an index
    tbl = cat.load_table("vec.docs")
    gi = _load(tbl)
    assert sorted(f.n_clusters for f in gi.files) == [1, 16, 16]
    for q in _queries(src, n=5):
        _, p = gi.search_batch(q, k=10, nprobe=4)
        want, _ = _cpu(tbl, q, 4)
        assert gi.take(p[0], "id").tolist() == want.tolist()


def test_positional_deletes_are_never_returned(table, monkeypatch):
    _, tbl, src = table
    q = _queries(src, n=1)[0]
    first = _load(tbl)
    _, p = first.search_batch(q, k=10, nprobe=FULL)
    hit = first.files[[f.start <= p[0][0] < f.start + f.n_rows for f in first.files].index(True)]
    gone = {int(x) - hit.start for x in p[0] if hit.start <= x < hit.start + hit.n_rows}
    real = iceberg._deleted_positions

    def fake(t, task):
        if task.file.file_path == hit.path:
            return np.array(sorted(gone), np.int64)
        return real(t, task)

    monkeypatch.setattr(iceberg, "_deleted_positions", fake)
    gi = _load(tbl)
    _, p2 = gi.search_batch(q, k=10, nprobe=FULL)
    assert not (set(p2[0].tolist()) & {hit.start + g for g in gone})
    assert (p2[0] >= 0).all()


def test_dim_mismatch_raises(table):
    _, tbl, _ = table
    gi = _load(tbl)
    with pytest.raises(ValueError, match="dim"):
        gi.search_batch(np.zeros(DIM + 1, np.float32))

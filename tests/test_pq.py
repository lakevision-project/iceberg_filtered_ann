"""PQ codes in Puffin (pq.py): format, scoring, write path and search wiring.

Synthetic vectors only (no data/ directory, no network). What is pinned down:

  1. format      encode -> serialize -> parse round-trips; every CRC (head,
                 each cluster's codes) catches a flipped byte; the head is
                 readable on its own
  2. scoring     ADC with one table per cluster equals the squared distance
                 to the reconstructed vector; codes approximate the rows well;
                 GPU-trained codes are as good as CPU-trained ones
  3. search      tables written / attached with pq_subspaces carry a PQ blob
                 per file; searches rank on the codes ("ivf+pq" plans), read
                 fewer vector bytes and keep recall; filtered plans too
  4. safety      codes built for a different IVF blob are ignored (plain IVF
                 plan, exact answers); bad options fail before any work

Run from the repo root:  .venv/bin/pytest -q tests/test_pq.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from lakehouse_ann import gpu, pq as ifpq                               # noqa: E402
from lakehouse_ann.build import build_blob, embedding_matrix            # noqa: E402
from lakehouse_ann.format import FormatError, parse, serialize          # noqa: E402
from lakehouse_ann.iceberg import create_table_from_files, vector_search  # noqa: E402
from lakehouse_ann.puffin import index_refs, register                   # noqa: E402
from lakehouse_ann.search import STATS                                  # noqa: E402
from lakehouse_ann.write import _write_puffins, attach_indexes, write_indexed_table  # noqa: E402

needs_gpu = pytest.mark.skipif(not gpu.available(), reason="needs cuVS, CuPy and a CUDA device")

DIM, M = 32, 8
FULL = 10_000                     # nprobe that covers every cluster
quiet = dict(log=lambda *a: None)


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


def _encoded(n=4000, k=16, seed=0):
    x = _vectors(n, seed)
    blob = build_blob(x, k)
    ivf = serialize(blob)
    blob = parse(ivf)
    return x, blob, ivf, ifpq.build(x, blob, ivf, M)


def _reconstruct(blob, head, codes):
    """Every row's decoded vector, in posting order."""
    cluster = np.repeat(np.arange(blob.n_clusters), blob.cluster_sizes().astype(np.int64))
    parts = [head.codebooks[m][codes[:, m]] for m in range(head.n_subspaces)]
    return blob.centroids[cluster] + np.concatenate(parts, axis=1)


# ── format ───────────────────────────────────────────────────────────────────

def test_roundtrip_and_layout():
    x, blob, ivf, buf = _encoded()
    head, codes = ifpq.parse(buf, blob)
    assert (head.dim, head.n_subspaces, head.n_clusters, head.n_rows) == (DIM, M, 16, 4000)
    assert head.ifvi_crc == blob.crc32 == ifpq.ifvi_crc(ivf)
    assert len(buf) == ifpq.head_size(DIM, M, 16) + 4000 * M
    assert codes.shape == (4000, M) and codes.dtype == np.uint8
    assert ifpq.n_subspaces_of(buf) == M
    # the head parses alone, and each cluster's range holds exactly its codes
    alone = ifpq.parse_head(buf[:head.size])
    for c in range(blob.n_clusters):
        off, n = alone.code_range(blob, c)
        lo, hi = int(blob.offsets[c]), int(blob.offsets[c + 1])
        np.testing.assert_array_equal(alone.codes_of(c, buf[off:off + n]), codes[lo:hi])


def test_crcs_catch_corruption():
    _, blob, _, buf = _encoded()
    head = ifpq.parse_head(buf)
    bad = bytearray(buf)
    bad[40] ^= 1                                       # inside the codebooks
    with pytest.raises(FormatError, match="head CRC"):
        ifpq.parse_head(bytes(bad))
    c = int(np.argmax(blob.cluster_sizes()))
    off, n = head.code_range(blob, c)
    bad = bytearray(buf)
    bad[off + n // 2] ^= 1                             # one code byte of cluster c
    with pytest.raises(FormatError, match=f"cluster {c}"):
        head.codes_of(c, bytes(bad[off:off + n]))
    with pytest.raises(FormatError, match="cluster"):
        ifpq.parse(bytes(bad), blob)
    with pytest.raises(FormatError, match="magic"):
        ifpq.parse_head(b"NOPE" + buf[4:])
    with pytest.raises(FormatError, match="unsupported"):
        ifpq.parse_head(buf[:4] + b"\x02" + buf[5:])
    with pytest.raises(ValueError, match="divide"):
        ifpq.encode(_vectors(100), build_blob(_vectors(100), 4), 5)


# ── scoring ──────────────────────────────────────────────────────────────────

def test_adc_equals_distance_to_reconstruction():
    x, blob, _, buf = _encoded()
    head, codes = ifpq.parse(buf, blob)
    q = _vectors(1, seed=7)[0]
    recon = _reconstruct(blob, head, codes)
    for c in range(blob.n_clusters):
        lo, hi = int(blob.offsets[c]), int(blob.offsets[c + 1])
        want = ((q - recon[lo:hi]) ** 2).sum(1)
        got = ifpq.adc(head.table(blob.centroids[c], q), codes[lo:hi])
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-3)


def _relative_error(x, blob, buf):
    head, codes = ifpq.parse(buf, blob)
    xs = x[blob.postings.astype(np.int64)]
    cluster = np.repeat(np.arange(blob.n_clusters), blob.cluster_sizes().astype(np.int64))
    err = ((xs - _reconstruct(blob, head, codes)) ** 2).sum(1).mean()
    return err / ((xs - blob.centroids[cluster]) ** 2).sum(1).mean()


def test_codes_approximate_rows():
    x, blob, _, buf = _encoded()
    assert _relative_error(x, blob, buf) < 0.25        # vs. coding every row as its centroid


@needs_gpu
def test_gpu_codes_match_cpu_quality():
    x, blob, ivf, cpu_buf = _encoded()
    gpu_buf = ifpq.build(x, blob, ivf, M, gpu=True)
    head, _ = ifpq.parse(gpu_buf, blob)
    assert head.ifvi_crc == blob.crc32
    e_cpu, e_gpu = _relative_error(x, blob, cpu_buf), _relative_error(x, blob, gpu_buf)
    assert e_gpu < e_cpu * 1.1, (e_cpu, e_gpu)


# ── search ───────────────────────────────────────────────────────────────────

@pytest.fixture()
def cat(tmp_path):
    from pyiceberg.catalog.sql import SqlCatalog
    return SqlCatalog("t", uri=f"sqlite:///{tmp_path}/cat.db", warehouse=f"file://{tmp_path}/wh")


def _staged(tmp_path, n=4000, parts=2):
    d = tmp_path / "staging"
    d.mkdir()
    tables = [_table(n, s) for s in range(parts)]
    for i, t in enumerate(tables):
        pq.write_table(t, d / f"part-{i}.parquet")
    return str(d / "*.parquet"), pa.concat_tables(tables)


def _search(t, q, **kw):
    STATS.clear()
    got = vector_search(t, "embedding", q, k=10, selected_fields=("id",), **kw)
    return set(got["id"].to_pylist()), list(STATS)


def test_write_and_search_with_pq(cat, tmp_path):
    glob, src = _staged(tmp_path)
    t = write_indexed_table(cat, "vec.docs", glob, "embedding", n_clusters=16,
                            pq_subspaces=M, **quiet)
    refs = index_refs(t, "embedding")
    assert len(refs) == 2 and all(r.pq_offset and r.pq_subspaces == M for r in refs.values())
    E = embedding_matrix(src["embedding"])
    rng = np.random.default_rng(3)
    hits, n_q = {"pq": 0, "ivf": 0}, 20
    for i in rng.integers(0, len(E), n_q):
        q = E[i] + 0.3 * rng.standard_normal(DIM).astype(np.float32)
        want = _exact(src, q)
        got, st = _search(t, q, nprobe=FULL, pq_rerank=50)
        assert {s.plan for s in st} == {"ivf+pq"}
        assert all(s.candidates == 50 and s.pq_scored == s.n_rows and s.pq_bytes for s in st)
        hits["pq"] += len(got & want)
        got, st_ivf = _search(t, q, nprobe=FULL, use_pq=False)
        assert {s.plan for s in st_ivf} == {"ivf"}
        assert got == want
        assert sum(s.vector_bytes_read for s in st) < sum(s.vector_bytes_read for s in st_ivf)
    assert hits["pq"] / (10 * n_q) >= 0.95, hits


def test_filtered_search_with_pq(cat, tmp_path):
    glob, src = _staged(tmp_path)
    t = write_indexed_table(cat, "vec.docs", glob, "embedding", n_clusters=16,
                            pq_subspaces=M, **quiet)
    E = embedding_matrix(src["embedding"])
    mask = src["category"].to_numpy(zero_copy_only=False) == "news"
    rng = np.random.default_rng(4)
    hits, plans = 0, set()
    for i in rng.integers(0, len(E), 10):
        q = E[i] + 0.3 * rng.standard_normal(DIM).astype(np.float32)
        got, st = _search(t, q, row_filter="category = 'news'", nprobe=FULL, pq_rerank=50)
        hits += len(got & _exact(src, q, mask))
        plans |= {s.plan for s in st}
    assert "ivf+pq:filtered" in plans, plans
    assert hits / 100 >= 0.95


@pytest.mark.parametrize("row_filter", [None, "category = 'news'"])
def test_query_wide_rerank(cat, tmp_path, row_filter):
    glob, src = _staged(tmp_path)
    t = write_indexed_table(cat, "vec.docs", glob, "embedding", n_clusters=16,
                            pq_subspaces=M, **quiet)
    E = embedding_matrix(src["embedding"])
    mask = None if row_filter is None else src["category"].to_numpy(zero_copy_only=False) == "news"
    rng = np.random.default_rng(6)
    hits, n_q = 0, 10
    for i in rng.integers(0, len(E), n_q):
        q = E[i] + 0.3 * rng.standard_normal(DIM).astype(np.float32)
        kw = {} if row_filter is None else {"row_filter": row_filter}
        got, st = _search(t, q, nprobe=FULL, pq_rerank=50, pq_rerank_scope="query", **kw)
        plans = [s.plan for s in st]
        shortlisted = [p for p in plans if p.startswith("ivf+pq")]
        if shortlisted:              # 50 rows in all, not 50 per file
            assert sum(s.candidates for s in st if s.plan == "pq-rerank") == 50
            assert 1 <= plans.count("pq-rerank") <= len(shortlisted)
        assert row_filter is not None or len(shortlisted) == 2
        hits += len(got & _exact(src, q, mask))
    assert hits / (10 * n_q) >= 0.95


def test_attach_with_pq(cat, tmp_path):
    d = tmp_path / "plain"
    d.mkdir()
    tables, paths = [_table(3000, s) for s in range(2)], []
    for i, t in enumerate(tables):
        p = str(d / f"part-{i}.parquet")
        pq.write_table(t, p, row_group_size=500)
        paths.append(p)
    tbl = create_table_from_files(cat, "vec.plain", paths)
    entries, _ = attach_indexes(tbl, "embedding", n_clusters=8, pq_subspaces=M, **quiet)
    assert all(e["pq"] for e in entries)
    src = pa.concat_tables(tables)
    q = embedding_matrix(src["embedding"])[7] + 0.05
    got, st = _search(cat.load_table("vec.plain"), q, nprobe=4, pq_rerank=200)
    assert {s.plan for s in st} == {"ivf+pq"}
    got, _ = _search(cat.load_table("vec.plain"), q, nprobe=FULL, pq_rerank=FULL)
    assert got == _exact(src, q)


# ── safety ───────────────────────────────────────────────────────────────────

def test_codes_for_another_index_are_ignored(cat, tmp_path):
    d = tmp_path / "plain"
    d.mkdir()
    src = _table(3000, 0)
    path = str(d / "part-0.parquet")
    pq.write_table(src, path)
    tbl = create_table_from_files(cat, "vec.plain", [path])
    f = next(iter(tbl.scan().plan_files())).file
    x = embedding_matrix(src["embedding"])
    ivf_a, ivf_b = serialize(build_blob(x, 8, seed=1)), serialize(build_blob(x, 8, seed=2))
    stale = ifpq.build(x, parse(ivf_b), ivf_b, M)
    entry = {"data_file": f.file_path, "size": f.file_size_in_bytes, "rows": f.record_count,
             "ivf": ivf_a, "runs": None, "pq": stale}
    register(tbl, "embedding", _write_puffins(tbl, "embedding", [entry]))
    tbl = cat.load_table("vec.plain")
    q = x[11] + 0.05
    got, st = _search(tbl, q, nprobe=FULL, pq_rerank=20)
    assert [s.plan for s in st] == ["ivf"] and st[0].pq_bytes > 0
    assert got == _exact(src, q)


def test_bad_pq_options_fail_before_any_work(cat, tmp_path):
    pq.write_table(_table(100, 0), tmp_path / "in.parquet")
    glob = str(tmp_path / "in.parquet")
    with pytest.raises(ValueError, match="Puffin"):
        write_indexed_table(cat, "vec.docs", glob, "embedding", index_location="footer",
                            pq_subspaces=M, **quiet)
    with pytest.raises(ValueError, match="divide"):
        write_indexed_table(cat, "vec.docs", glob, "embedding", pq_subspaces=5, **quiet)
    with pytest.raises(Exception):                      # nothing was created
        cat.load_table("vec.docs")

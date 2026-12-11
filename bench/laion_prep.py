"""Stage the public LAION CLIP ViT-L/14 embedding sets used by the cuVS Bench
sweep (bench/cuvs_bench/) and pq_bench.py as Parquet files of 200k rows.

    hf download lance-format/laion2b-en-clip-vit-l14-10m --type dataset --local-dir /data/laion/l14-10m
    python bench/laion_prep.py laion10m --src /data/laion/l14-10m --out /data/laion/10m
    python bench/laion_prep.py laion1m --out /data/laion/1m     # reads the Hub directly

  laion10m  lance-format/laion2b-en-clip-vit-l14-10m: 10M LAION-2B-en image
            embeddings (`id`, `embedding`) and its 4,992 held-out image
            embeddings as queries, with their published exact neighbours.
            No captions or other metadata.
  laion1m   lance-format/laion-1m: 1.16M LAION rows, of which --holdout are
            set aside as queries (their captions are embedded with the CLIP
            text tower by `pq_bench.py queries`); the rest keep `id`,
            `caption`, `nsfw`, `similarity`, `width`, `height` and
            `embedding`. Only those columns are fetched, not the images.

Embeddings are scaled to unit length, so the L2 ranking lakehouse-ann uses is
the cosine ranking both sets were published for. Needs pylance, which pins
its own pyarrow: run it from a separate virtualenv.
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

L1M = "hf://datasets/lance-format/laion-1m/data/train.lance"
L1M_COLUMNS = {"caption": "caption", "NSFW": "nsfw", "similarity": "similarity",
               "width": "width", "height": "height"}


def _unit(v: np.ndarray) -> np.ndarray:
    return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)


def _fsl(v: np.ndarray) -> pa.FixedSizeListArray:
    return pa.FixedSizeListArray.from_arrays(pa.array(v.ravel()), v.shape[1])


def _write(t: pa.Table, out: str, rows_per_file: int, start: int = 0) -> int:
    os.makedirs(out, exist_ok=True)
    for i, lo in enumerate(range(0, t.num_rows, rows_per_file), start):
        pq.write_table(t.slice(lo, rows_per_file), os.path.join(out, f"part-{i:03d}.parquet"),
                       row_group_size=50_000)
    return i + 1


def cmd_laion10m(a):
    import lance
    base = lance.dataset(os.path.join(a.src, "base.lance"))
    n, start, t0 = 0, 0, time.perf_counter()
    for frag in base.get_fragments():
        v = frag.to_table(columns=["vector"])["vector"].combine_chunks()
        v = _unit(v.values.to_numpy().reshape(len(v), -1))
        start = _write(pa.table({"id": np.arange(n, n + len(v), dtype=np.int64), "embedding": _fsl(v)}),
                       os.path.join(a.out, "corpus"), a.rows_per_file, start)
        n += len(v)
        print(f"  {n:,} rows in {start} files ({time.perf_counter() - t0:.0f}s)", flush=True)
    q = lance.dataset(os.path.join(a.src, "queries.lance")).to_table()
    v = q["vector"].combine_chunks()
    nb = np.stack([np.asarray(x[:100], np.int64) for x in q["neighbors"].to_pylist()])
    pq.write_table(pa.table({"query_id": q["query_id"], "embedding": _fsl(_unit(v.values.to_numpy()
                   .reshape(len(v), -1))), "neighbors": pa.array(list(nb))}),
                   os.path.join(a.out, "queries.parquet"))
    print(f"  {q.num_rows:,} queries", flush=True)


def cmd_laion1m(a):
    import lance
    ds = lance.dataset(a.src)
    t0 = time.perf_counter()
    t = ds.to_table(columns=list(L1M_COLUMNS) + ["img_emb"], batch_size=65_536)
    print(f"  fetched {t.num_rows:,} rows, {t.nbytes / 1e9:.1f} GB ({time.perf_counter() - t0:.0f}s)",
          flush=True)
    v = t["img_emb"].combine_chunks()
    v = v.values.to_numpy().reshape(len(v), -1)
    ok = np.isfinite(v).all(1) & (np.linalg.norm(v, axis=1) > 0)
    cols = {new: t[old] for old, new in L1M_COLUMNS.items()}
    t = pa.table({"id": np.arange(t.num_rows, dtype=np.int64), **cols, "embedding": _fsl(_unit(
        np.where(ok[:, None], v, 1)))}).filter(pa.array(ok))
    held = np.zeros(t.num_rows, bool)
    held[np.random.default_rng(a.seed).choice(t.num_rows, a.holdout, replace=False)] = True
    os.makedirs(a.out, exist_ok=True)
    pq.write_table(t.filter(pa.array(held)), os.path.join(a.out, "holdout.parquet"))
    files = _write(t.filter(pa.array(~held)), os.path.join(a.out, "corpus"), a.rows_per_file)
    print(f"  {(~held).sum():,} rows in {files} files, {held.sum():,} held out "
          f"({(~ok).sum()} rows without an embedding dropped)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("laion10m")
    p.add_argument("--src", required=True, help="local copy of lance-format/laion2b-en-clip-vit-l14-10m")
    q = sub.add_parser("laion1m")
    q.add_argument("--src", default=L1M)
    q.add_argument("--holdout", type=int, default=1000)
    q.add_argument("--seed", type=int, default=0)
    for s in (p, q):
        s.add_argument("--out", required=True)
        s.add_argument("--rows-per-file", type=int, default=200_000)
    a = ap.parse_args()
    {"laion10m": cmd_laion10m, "laion1m": cmd_laion1m}[a.cmd](a)


if __name__ == "__main__":
    main()

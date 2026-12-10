"""GPU vs CPU index build: the 50M-row rebuild of docs/writing.md, on one machine.

    python bench/gpu_build_bench.py make    --out /data/staging --files 250
    python bench/gpu_build_bench.py build   --staging '/data/staging/*.parquet' --warehouse /data/wh \\
        --cpus 40 --gpus 1 --json bench/results/gpu_build_50m.json
    python bench/gpu_build_bench.py quality --file /data/staging/part-0003.parquet \\
        --json bench/results/gpu_build_quality.json

  make   synthetic staging files shaped like the 50M table of benchmarks §6:
         200k rows x 384-dim unit vectors per file (Gaussian mixture), an
         800-byte text column, and customer_id inside one 200-wide band per
         file (5 bands), so `truncate[200]` keeps one output file per input;
  build  for each --modes entry, a fresh table written by write_indexed_table
         on a local Ray cluster of --cpus CPUs (and --gpus GPUs): one task per
         file with 2 CPUs, k-means of 256 clusters, cluster sort, 512-row
         groups, zstd, Puffin indexes. Then recall@10 of every table against
         exact search (computed on the GPU over the staging files) with nprobe 32;
quality  index quality alone, on one file: recall@10 inside the file at
         several nprobe, for CPU k-means and cuVS k-means (same 65,536-row
         sample, and the GPU default of all rows). No I/O, no planner.

The GPU run uses the same CPUs plus the GPUs, with each task's GPU share set
so that the GPUs never limit how many tasks run at once. The staging files are
read once before each mode, so both start from a warm page cache.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

DIM, TOPICS, BANDS, TEXT_BYTES = 384, 20_000, 5, 800


def _centers():
    return np.random.default_rng(0).standard_normal((TOPICS, DIM)).astype(np.float32)


def make_file(args):
    import pyarrow as pa
    import pyarrow.parquet as pq
    path, i, rows = args
    rng = np.random.default_rng(1000 + i)
    v = _centers()[rng.integers(0, TOPICS, rows)] + 0.6 * rng.standard_normal((rows, DIM)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    letters = rng.integers(97, 123, rows * TEXT_BYTES, dtype=np.uint8)
    text = pa.StringArray.from_buffers(rows, pa.py_buffer(np.arange(0, rows * TEXT_BYTES + 1, TEXT_BYTES,
                                                                    dtype=np.int32)),
                                       pa.py_buffer(letters))
    band = i % BANDS
    t = pa.table({
        "id": np.arange(rows, dtype=np.int64) + i * rows,
        "customer_id": rng.integers(band * 200, band * 200 + 200, rows),
        "text": text,
        "embedding": pa.FixedSizeListArray.from_arrays(pa.array(v.ravel()), DIM),
    })
    pq.write_table(t, path, row_group_size=50_000)
    return path


def cmd_make(a):
    os.makedirs(a.out, exist_ok=True)
    jobs = [(os.path.join(a.out, f"part-{i:04d}.parquet"), i, a.rows) for i in range(a.files)]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(a.procs) as ex:
        for n, p in enumerate(ex.map(make_file, jobs), 1):
            if n % 25 == 0 or n == len(jobs):
                print(f"  {n}/{len(jobs)} files ({time.perf_counter() - t0:.0f}s)", flush=True)


def queries(n, seed=123):
    """Perturbed rows of the staging data: unit vectors near real points."""
    import pyarrow.parquet as pq
    from lakehouse_ann.build import embedding_matrix
    rng = np.random.default_rng(seed)
    files = sorted(glob.glob(A.staging))
    out = []
    for f in rng.choice(files, n):
        E = embedding_matrix(pq.read_table(f, columns=["embedding"])["embedding"])
        q = E[rng.integers(len(E))] + 0.03 * rng.standard_normal(DIM).astype(np.float32)
        out.append(q / np.linalg.norm(q))
    return np.stack(out).astype(np.float32)


def ground_truth(qs, k, cache):
    """Exact top-k ids per query over every staging file, scored on the GPU."""
    if cache and os.path.exists(cache):
        return [set(x) for x in json.load(open(cache))]
    import cupy as cp
    import pyarrow.parquet as pq
    from lakehouse_ann.build import embedding_matrix
    t0 = time.perf_counter()
    qd = cp.asarray(qs)
    best = [[] for _ in qs]
    for f in sorted(glob.glob(A.staging)):
        t = pq.read_table(f, columns=["id", "embedding"])
        E = cp.asarray(embedding_matrix(t["embedding"]))
        d = (E * E).sum(1)[None, :] - 2 * qd @ E.T
        top = cp.argpartition(d, k, axis=1)[:, :k].get()
        dd = d.get()
        ids = t["id"].to_numpy()
        for i in range(len(qs)):
            best[i] = sorted(best[i] + list(zip(dd[i, top[i]].tolist(), ids[top[i]].tolist())))[:k]
    gt = [{int(i) for _, i in b} for b in best]
    print(f"  ground truth: {len(qs)} queries over {len(glob.glob(A.staging))} files "
          f"({time.perf_counter() - t0:.0f}s)")
    if cache:
        json.dump([sorted(g) for g in gt], open(cache, "w"))
    return gt


def warm(paths):
    def read(p):
        with open(p, "rb") as f:
            while f.read(64 << 20):
                pass
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(read, paths))


def build(cat, mode, a):
    from lakehouse_ann.write import write_indexed_table
    warm(sorted(glob.glob(a.staging)))
    lines = []

    def log(msg):
        lines.append(msg)
        if "built" not in msg or len(lines) % 25 == 0:
            print(f"  [{mode}] {msg}", flush=True)

    t0 = time.perf_counter()
    tbl = write_indexed_table(
        cat, f"vec.{mode}", a.staging, "embedding", partition_by=["customer_id:truncate[200]"],
        n_clusters=256, row_group_size=512, runner="ray", ray_cpus_per_task=2, ray_memory_gb=6,
        gpu=mode == "gpu", ray_gpus_per_task=a.gpus / (a.cpus / 2) if a.gpus else 0.1, log=log)
    wall = time.perf_counter() - t0
    per = [tuple(map(int, m.groups())) for m in
           (re.search(r"read (\d+)s index (\d+)s upload (\d+)s", x) for x in lines) if m]
    med = {s: statistics.median(p[j] for p in per) for j, s in enumerate(("read_s", "index_s", "upload_s"))}
    return tbl, {"wall_s": round(wall, 1), "files": len(per), "median_per_file": med}


def recall(tbl, qs, gt, k, nprobe):
    from lakehouse_ann.iceberg import vector_search
    vector_search(tbl, "embedding", qs[0], k=k, nprobe=nprobe, selected_fields=("id",))   # warm-up
    hits, times = [], []
    for q, want in zip(qs, gt):
        t0 = time.perf_counter()
        got = vector_search(tbl, "embedding", q, k=k, nprobe=nprobe, selected_fields=("id",))
        times.append(time.perf_counter() - t0)
        hits.append(len(want & set(got["id"].to_pylist())) / k)
    return {"recall_at_10": round(float(np.mean(hits)), 4), "min_recall": min(hits),
            "query_s_median": round(statistics.median(times), 2)}


def cmd_build(a):
    import ray
    from pyiceberg.catalog.sql import SqlCatalog
    os.makedirs(a.warehouse, exist_ok=True)
    cat = SqlCatalog("bench", uri=f"sqlite:///{a.warehouse}/catalog.db", warehouse=f"file://{a.warehouse}")
    ray.init(num_cpus=a.cpus, num_gpus=a.gpus, object_store_memory=8 << 30, include_dashboard=False)
    qs = queries(a.queries)
    gt = ground_truth(qs, 10, os.path.join(a.warehouse, "gt.json"))
    out = {"setup": {"files": len(glob.glob(a.staging)), "cpus": a.cpus, "gpus": a.gpus,
                     "cpus_per_task": 2, "n_clusters": 256, "row_group_size": 512, "nprobe": a.nprobe,
                     "queries": a.queries, "dim": DIM}}
    for mode in a.modes:
        try:
            cat.drop_table(f"vec.{mode}")
        except Exception:
            pass
        tbl, res = build(cat, mode, a)
        res.update(recall(tbl, qs, gt, 10, a.nprobe))
        out[mode] = res
        print(f"{mode}: {json.dumps(res)}", flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)


def cmd_quality(a):
    import pyarrow.parquet as pq
    from threadpoolctl import threadpool_limits
    from lakehouse_ann import build, gpu
    E = build.embedding_matrix(pq.read_table(a.file, columns=["embedding"])["embedding"])
    rng = np.random.default_rng(5)
    Q = E[rng.integers(len(E), size=a.queries)] + 0.03 * rng.standard_normal((a.queries, DIM)).astype(np.float32)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    d = (E * E).sum(1)[None] - 2 * Q @ E.T
    truth = np.argsort(d, axis=1)[:, :10]
    nprobes = (4, 8, 16, 32)

    def recall(blob, nprobe):
        hits = 0
        for qi, q in enumerate(Q):
            probe = np.argsort(((blob.centroids - q) ** 2).sum(1))[:nprobe]
            cand = np.concatenate([blob.posting(c) for c in probe]).astype(np.int64)
            hits += len(set(cand[np.argsort(d[qi, cand])[:10]]) & set(truth[qi]))
        return round(hits / (10 * len(Q)), 4)

    def blob(cent, assign):
        a_ = assign(E, cent)
        counts = np.bincount(a_, minlength=len(cent))
        return build.IndexBlob(dim=DIM, n_rows=len(E), centroids=cent,
                               offsets=np.concatenate([[0], np.cumsum(counts)]).astype(np.uint64),
                               postings=np.argsort(a_, kind="stable").astype(np.uint64))

    gpu.assign(E, gpu.kmeans(E[:4096], 256))                       # CUDA context, kernels
    variants = [("cpu, 65,536-row sample (default)", lambda: blob(build.kmeans(E, 256), build.assign)),
                ("gpu, 65,536-row sample", lambda: blob(gpu.kmeans(E, 256, sample=65536), gpu.assign)),
                ("gpu, all rows (default)", lambda: blob(gpu.kmeans(E, 256), gpu.assign))]
    out = {"file": a.file, "rows": len(E), "n_clusters": 256, "queries": a.queries}
    for name, make in variants:
        with threadpool_limits(8):
            t0 = time.perf_counter()
            b = make()
            secs = time.perf_counter() - t0
        out[name] = {"build_s": round(secs, 2), **{f"recall_nprobe_{n}": recall(b, n) for n in nprobes}}
        print(f"{name:34s} build {secs:6.2f}s  " +
              "  ".join(f"nprobe {n}: {out[name][f'recall_nprobe_{n}']:.3f}" for n in nprobes), flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)


def main():
    global A
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--out", required=True)
    m.add_argument("--files", type=int, default=250)
    m.add_argument("--rows", type=int, default=200_000)
    m.add_argument("--procs", type=int, default=16)
    b = sub.add_parser("build")
    b.add_argument("--staging", required=True, help="glob of staging Parquet files")
    b.add_argument("--warehouse", required=True)
    b.add_argument("--cpus", type=int, default=40)
    b.add_argument("--gpus", type=int, default=1)
    b.add_argument("--modes", nargs="+", default=["cpu", "gpu"], choices=["cpu", "gpu"])
    b.add_argument("--queries", type=int, default=20)
    b.add_argument("--nprobe", type=int, default=32)
    b.add_argument("--json")
    q = sub.add_parser("quality")
    q.add_argument("--file", required=True, help="one staging Parquet file")
    q.add_argument("--queries", type=int, default=200)
    q.add_argument("--json")
    A = ap.parse_args()
    {"make": cmd_make, "build": cmd_build, "quality": cmd_quality}[A.cmd](A)


if __name__ == "__main__":
    main()

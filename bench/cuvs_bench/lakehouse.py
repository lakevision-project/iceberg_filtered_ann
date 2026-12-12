"""cuVS Bench backend for lakehouse-ann: build and search Pareto plots made by
cuVS Bench's own sweep, recall, CSV export and plotting code.

cuVS Bench (https://github.com/NVIDIA/cuvs/tree/main/python/cuvs_bench) runs
an algorithm's build x search parameter grid from a YAML file, scores every
point against a ground-truth file, writes <dataset>/result/{build,search}/*.csv
(with the throughput and latency Pareto frontiers) and plots them. This module
registers a `lakehouse` backend with it, the way its OpenSearch and
Elasticsearch backends plug in:

  build   write_indexed_table: an Iceberg table on object storage with a
          Puffin IVF index per data file.
          Build time is the whole write: read, k-means, Parquet + Puffin, upload.
          With `search: gpu`, plus the table's load into GPU memory, which
          builds the cuVS indexes the search runs on.
  search  `search: cpu` (default): vector_search, reading object storage for
          every query (a batch is its queries one after another); each point
          also records the bytes and requests a query makes.
          `search: gpu`: lakehouse_ann.gpu_search.GpuIndex, the table loaded
          into GPU memory once (counted in the build time), one search_batch
          per batch; with `dynamic_batching: true`, a Batcher merges the
          batches of concurrent threads into one search_batch.
          Both run cuVS Bench's search loop (_run): -m latency times batches
          on one thread; -m throughput runs -t threads that pipeline batches
          and reports queries over the end-to-end time. Latency is the time
          of a batch.

Algorithms are algos/lakehouse*.yaml (`gpu:` picks the k-means engine,
`search:` the search engine, `table_from:` searches another algorithm's
tables; `constraints:` names build / search checks as in cuVS Bench, e.g.
lakehouse_ivf_search below), datasets are datasets/datasets.yaml; the
backend's own settings (catalog, object store, staged source files) come from
--backend-config:

    python bench/cuvs_bench/lakehouse.py prep --data /data/laion/10m \\
        --n 50 --dataset-path /data/cuvs_bench --dataset laion-10M-768-image
    python bench/cuvs_bench/lakehouse.py run --backend-config backend.yaml \\
        --dataset laion-10M-768-image --dataset-path /data/cuvs_bench \\
        --algorithms lakehouse_ivf_flat_cuvs --groups base -k 10 -bs 1 -m latency --build --search
    python bench/cuvs_bench/lakehouse.py run --backend-config backend.yaml \\
        --dataset laion-10M-768-image-throughput --dataset-path /data/cuvs_bench \\
        --algorithms lakehouse_ivf_flat_cuvs_gpu_search --groups base -k 10 -bs 1 \\
        -m throughput -t 1:16 --build --search
    python bench/cuvs_bench/lakehouse.py plot --dataset laion-10M-768-image \\
        --dataset-path /data/cuvs_bench --output-filepath plots -k 10 -bs 1 --mode throughput
    python bench/cuvs_bench/lakehouse.py summary --dataset laion-10M-768-image \\
        --dataset-path /data/cuvs_bench --out results.md

`run` and `plot` are cuVS Bench's CLIs (python -m cuvs_bench.run / .plot) with
this backend registered; they need the cuvs_bench package (pip install
cuvs-bench, or PYTHONPATH=<cuvs checkout>/python/cuvs_bench) and matplotlib.
A finished build is recorded next to the index (<dataset>/index/<name>.json)
and every search point is cached (<dataset>/index/<name>.search/), so an
interrupted run resumes where it stopped; pass -f to redo them.
"""
from __future__ import annotations

import argparse
import collections
import functools
import glob
import importlib
import json
import math
import os
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))

from cuvs_bench.backends.base import BenchmarkBackend, BuildResult, SearchResult  # noqa: E402
from cuvs_bench.backends.registry import (  # noqa: E402
    _CONFIG_LOADER_REGISTRY,
    get_registry,
    register_backend,
    register_config_loader,
)
from cuvs_bench.orchestrator.config_loaders import (  # noqa: E402
    BenchmarkConfig,
    ConfigLoader,
    IndexConfig,
)

BACKEND_KEYS = ("catalog_db", "warehouse", "s3_endpoint", "source", "namespace", "column",
                "build_workers", "row_group_size", "max_rows_per_file")


def lakehouse_ivf_search(params, build_params, k, batch_size) -> bool:
    """Search constraint (cuVS Bench's constraints signature): probe at most a
    quarter of each file's clusters, the share nprobe 64 probes at 256 clusters.
    Beyond that IVF reads most of the table, and the cap keeps a point's cost
    about the same across cluster counts."""
    if "nprobe" in params and "n_clusters" in build_params:
        return 4 * params["nprobe"] <= build_params["n_clusters"]
    return True


def _constraint(constraints: dict, kind: str):
    """The function named by an algorithm's `constraints: {build|search: module.func}`."""
    if kind not in constraints:
        return None
    module, _, func = constraints[kind].rpartition(".")
    return getattr(importlib.import_module(module), func)


class LakehouseConfigLoader(ConfigLoader):
    """algos/lakehouse*.yaml next to this file (plus --configuration), and
    datasets/datasets.yaml (or --dataset-configuration)."""

    def __init__(self, config_path: str | None = None):
        self.config_path = config_path or HERE

    @property
    def backend_type(self) -> str:
        return "lakehouse"

    def _discover_algo_groups(self, dataset_conf, dataset, dataset_path, **kwargs):
        files = [f for f in self.gather_algorithm_configs(self.config_path,
                                                          kwargs.get("algorithm_configuration"))
                 if os.path.basename(f).startswith("lakehouse")]
        algos = {a.strip() for a in (kwargs.get("algorithms") or "").split(",") if a.strip()}
        groups = {g.strip() for g in (kwargs.get("groups") or "base").split(",")}
        found = []
        for f in files:
            conf = self.load_yaml_file(f)
            if algos and conf["name"] not in algos:
                continue
            for group, group_conf in conf.get("groups", {}).items():
                if group in groups:
                    found.append((conf["name"], group, group_conf,
                                  {"gpu": bool(conf.get("gpu")), "constraints": conf.get("constraints", {}),
                                   "search": conf.get("search", "cpu"), "table_from": conf.get("table_from")}))
        return found

    def _build_benchmark_configs(self, dataset_config, dataset_conf, dataset, dataset_path,
                                 expanded_groups, **kwargs):
        settings = {k: kwargs[k] for k in BACKEND_KEYS if k in kwargs}
        namespace = settings.get("namespace", "cuvs_bench")
        count, batch_size = kwargs.get("count", 10), kwargs.get("batch_size", 1)
        configs = []
        for algo, group, _, builds, searches, meta in expanded_groups:
            prefix = algo if group == "base" else f"{algo}_{group}"
            check_build = _constraint(meta["constraints"], "build")
            check_search = _constraint(meta["constraints"], "search")
            for build in builds:
                name = ".".join([prefix] + [f"{k}{v}" for k, v in build.items()])
                if check_build and not check_build(build, dataset_conf.get("dims")):
                    print(f"[lakehouse] {name}: skipped by the build constraint", flush=True)
                    continue
                points = [s for s in searches
                          if not check_search or check_search(s, build, count, batch_size)]
                if len(points) < len(searches):
                    print(f"[lakehouse] {name}: {len(searches) - len(points)} of {len(searches)} search "
                          f"points skipped by the search constraint", flush=True)
                index_dir = os.path.join(dataset_path, dataset, "index")
                built = name if not meta["table_from"] else ".".join(
                    [meta["table_from"]] + [f"{k}{v}" for k, v in build.items()])
                # Tables are named without the dataset, so datasets with the same
                # rows (e.g. one per search mode) share them and their build record.
                record = os.path.join(index_dir, built + ".json")
                if not os.path.exists(record):
                    record = next(iter(sorted(glob.glob(os.path.join(dataset_path, "*", "index", built + ".json")))),
                                  record)
                index = IndexConfig(name=name, algo=algo, build_param=build, search_params=points,
                                    file=os.path.join(index_dir, name))
                configs.append(BenchmarkConfig(indexes=[index], backend_config={
                    "name": name, "algo": algo, "group": group, "gpu": meta["gpu"],
                    "search": meta["search"], "table_from": meta["table_from"], "record": record,
                    "table": f"{namespace}.{built.replace('.', '_')}", **settings}))
        return configs


class LakehouseBackend(BenchmarkBackend):
    @property
    def algo(self) -> str:
        return self.config["algo"]

    @property
    def column(self) -> str:
        return self.config.get("column", "embedding")

    def _catalog(self):
        from pyiceberg.catalog.sql import SqlCatalog
        props = {}
        if self.config.get("s3_endpoint"):
            props = {"s3.endpoint": self.config["s3_endpoint"], "s3.region": "us-east-1",
                     "s3.access-key-id": os.environ.get("AWS_ACCESS_KEY_ID", "minioadmin"),
                     "s3.secret-access-key": os.environ.get("AWS_SECRET_ACCESS_KEY", "minioadmin")}
        return SqlCatalog("cuvs_bench", uri=f"sqlite:///{self.config['catalog_db']}",
                          warehouse=self.config["warehouse"], **props)

    def build(self, dataset, indexes, force=False, dry_run=False) -> BuildResult:
        index = indexes[0]
        params = dict(index.build_param)
        meta = {"group": self.config["group"]}
        table = self.config["table"]
        if dry_run:
            print(f"[lakehouse] would build {table} with {params}, gpu={self.config['gpu']}")
            return BuildResult(index_path=index.name, build_time_seconds=0.0, index_size_bytes=0,
                               algorithm=self.algo, build_params=params, metadata=meta)
        record = self.config["record"]
        cat = self._catalog()
        borrowed = self.config.get("table_from")
        if borrowed and not (os.path.exists(record) and cat.table_exists(table)):
            raise RuntimeError(f"{index.name} searches the tables of {borrowed}: build that first "
                               f"({record} or {table} is missing)")
        if (borrowed or not force) and os.path.exists(record) and cat.table_exists(table):
            with open(record) as f:
                done = json.load(f)
            print(f"[lakehouse] {index.name}: built before in {done['build_time_seconds']:.0f}s, "
                  f"reusing {table}", flush=True)
            seconds, info = done["build_time_seconds"], {**meta, **done["metadata"]}
            if self.config.get("search") == "gpu":
                load = self._gpu_load(index, cat.load_table(table), force)
                info.update(table_build_s=round(seconds, 1), **load)
                seconds += load["load_s"]
            return BuildResult(index_path=index.name, build_time_seconds=seconds,
                               index_size_bytes=done["index_size_bytes"], algorithm=self.algo,
                               build_params=params, metadata=info)
        from pyiceberg.exceptions import NoSuchTableError

        from lakehouse_ann.puffin import index_refs
        from lakehouse_ann.write import write_indexed_table
        try:
            cat.drop_table(table)
        except NoSuchTableError:
            pass
        layout = params.get("layout", "zstd")
        t0 = time.perf_counter()
        tbl = write_indexed_table(cat, table, self.config["source"], self.column,
                                  n_clusters=params.get("n_clusters", 256),
                                  row_group_size=self.config.get("row_group_size", 512),
                                  compress_embedding=layout == "zstd",
                                  max_rows_per_file=self.config.get("max_rows_per_file", 200_000),
                                  gpu=self.config["gpu"], max_workers=self.config.get("build_workers", 4),
                                  log=lambda msg: print(f"[lakehouse] {msg}", flush=True))
        seconds = time.perf_counter() - t0
        refs = list(index_refs(tbl, self.column).values())
        files = list(tbl.scan().plan_files())
        info = {"gpu": self.config["gpu"], "table": table, "files": len(files),
                "rows": sum(f.file.record_count for f in files),
                "data_bytes": sum(f.file.file_size_in_bytes for f in files),
                "ivf_bytes": sum(r.length for r in refs),
                "runs_bytes": sum(r.runs_length or 0 for r in refs)}
        size = info["ivf_bytes"] + info["runs_bytes"]
        os.makedirs(os.path.dirname(record), exist_ok=True)
        with open(record, "w") as f:
            json.dump({"build_time_seconds": seconds, "index_size_bytes": size, "metadata": info}, f, indent=1)
        print(f"[lakehouse] {index.name}: built in {seconds:.1f}s, {info}", flush=True)
        return BuildResult(index_path=index.name, build_time_seconds=seconds, index_size_bytes=size,
                           algorithm=self.algo, build_params=params, metadata={**meta, **info})

    def _gpu_load(self, index, tbl, force) -> dict:
        """The table's load into GPU memory, timed as the search does it: the
        build of the GPU index (recorded next to it; -f measures it again)."""
        path = index.file + ".load.json"
        if not force and os.path.exists(path):
            with open(path) as f:
                return json.load(f)
        searcher = _GpuSearcher(tbl, self.column)
        try:
            load = searcher.stats(0)
        finally:
            searcher.close()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(load, f)
        return load

    def search(self, dataset, indexes, k, batch_size=1, mode="latency", force=False,
               search_threads=None, dry_run=False) -> list[SearchResult]:
        index = indexes[0]
        meta = {"group": self.config["group"], "index_name": index.name}
        params = index.search_params or [{}]
        threads = _thread_counts(search_threads, mode)
        if dry_run:
            return [SearchResult(neighbors=np.zeros((0, k), np.int64), distances=np.zeros((0, k), np.float32),
                                 search_time_ms=0.0, queries_per_second=0.0, recall=0.0, algorithm=self.algo,
                                 search_params=[p], metadata={**meta, "threads": t, "dry_run": True})
                    for p in params for t in threads]
        Q = dataset.query_vectors
        if batch_size < 1 or len(Q) % batch_size:
            raise ValueError(f"batch size {batch_size} must divide the {len(Q)} queries, "
                             f"so that every query is scored")
        cache_dir = index.file + ".search"
        os.makedirs(cache_dir, exist_ok=True)
        searcher, results = None, []
        try:
            for p in params:
                key = ".".join(f"{name}{value}" for name, value in p.items()) or "default"
                for t in threads:
                    # Latency mode at batch size 1 keeps the name of the original
                    # one-query-at-a-time cache, which measured the same thing.
                    run = "" if (mode, batch_size, t) == ("latency", 1, 1) else f"{mode}.bs{batch_size}.t{t}."
                    cache = os.path.join(cache_dir, f"k{k}.n{len(Q)}.{run}{key}.npz")
                    if force or not os.path.exists(cache):
                        if searcher is None:
                            searcher = self._searcher()
                        _measure(searcher, Q, k, p, batch_size, t, cache)
                    results.append(self._result(cache, index.name, p, batch_size, meta))
        finally:
            if searcher is not None:
                searcher.close()
        return results

    def _searcher(self):
        tbl = self._catalog().load_table(self.config["table"])
        if self.config.get("search") == "gpu":
            return _GpuSearcher(tbl, self.column)
        return _CpuSearcher(tbl, self.column)

    def _result(self, cache, name, p, batch_size, meta) -> SearchResult:
        z = np.load(cache)
        times, info = z["times"], json.loads(str(z["info"]))
        spans = z["spans"] if "spans" in z.files else np.array([times.sum()])
        latency = float(spans.sum()) / len(times)                 # per batch, as seen by each thread
        qps = len(times) * batch_size / float(spans.mean())
        ms = np.percentile(times, [50, 95, 99]) * 1e3
        info.setdefault("threads", 1)
        io = (f", {info['total_bytes'] / 1e6:.1f} MB and {info['total_requests']} requests per query"
              if "total_bytes" in info else "")
        print(f"[lakehouse] {name} {p} threads {info['threads']}: {qps:.3f} QPS, "
              f"latency {latency * 1e3:.1f} ms{io}", flush=True)
        return SearchResult(
            neighbors=z["neighbors"], distances=z["distances"], search_time_ms=float(spans.mean()) * 1e3,
            queries_per_second=qps, recall=0.0, algorithm=self.algo, search_params=[p],
            latency_percentiles={"p50": ms[0], "p95": ms[1], "p99": ms[2]},
            metadata={**meta, "latency_seconds": latency, "p50_ms": round(ms[0], 2),
                      "p95_ms": round(ms[1], 2), **info})


WARMUP_SECONDS = 1.0      # cuVS Bench's --warmup-time default
MIN_SECONDS = 0.5         # Google Benchmark's minimum measured time, which cuVS Bench keeps


def _thread_counts(spec, mode: str) -> list[int]:
    """cuVS Bench's -t/--search-threads: `n` or `min:max`, run at min, the powers
    of two between, and max (Google Benchmark's ThreadRange); by default 1 to
    the hardware thread count. Latency mode always runs one thread."""
    if mode == "latency":
        return [1]
    lo, _, hi = str(spec or f"1:{os.cpu_count() or 1}").partition(":")
    lo, hi = int(lo), int(hi or lo)
    out, t = [], lo
    while t < hi:
        out.append(t)
        t *= 2
    return out + [hi]


def _run(search, Q, k, bs, threads, warmup=WARMUP_SECONDS, min_seconds=MIN_SECONDS, on_run=None):
    """cuVS Bench's search loop (cpp/bench/ann/src/common/benchmark.hpp).

    `threads` threads each search batches of `bs` queries: thread t starts at
    batch t and steps `threads` batches at a time, wrapping around the query
    set (`bs` divides it). The loop runs for `warmup` seconds, then
    is timed; like Google Benchmark, a run shorter than `min_seconds` is redone
    with more iterations. Each run here answers every query at least once, so
    recall covers the whole query set (cuVS Bench scores the rows a run
    reached, which can be fewer when one batch outlasts `min_seconds`).

    search(t, batch) -> (ids, distances) for thread t. Returns neighbors,
    distances, every batch's seconds, each thread's seconds, and the
    iterations per thread of the last run."""
    from concurrent.futures import ThreadPoolExecutor
    qs = len(Q)
    neighbors = np.full((qs, k), -1, np.int64)
    distances = np.full((qs, k), np.inf, np.float32)

    def go(iters):
        barrier = threading.Barrier(threads)
        times = [[] for _ in range(threads)]
        spans = [0.0] * threads

        def work(t):
            off = (t * bs) % qs
            barrier.wait()
            t0 = time.perf_counter()
            for _ in range(iters):
                b0 = time.perf_counter()
                ids, dist = search(t, Q[off:off + bs])
                times[t].append(time.perf_counter() - b0)
                neighbors[off:off + bs, :ids.shape[1]] = ids
                distances[off:off + bs, :dist.shape[1]] = dist
                off = (off + threads * bs) % qs
            spans[t] = time.perf_counter() - t0

        with ThreadPoolExecutor(threads) as ex:
            for f in [ex.submit(work, t) for t in range(threads)]:
                f.result()
        return np.concatenate([np.asarray(x) for x in times]), np.asarray(spans)

    t0 = time.perf_counter()
    while time.perf_counter() - t0 < warmup:
        go(1)
    iters = -(-(qs // bs) // threads)
    while True:
        if on_run:
            on_run()
        times, spans = go(iters)
        seconds = float(spans.mean())
        if seconds >= min_seconds:
            return neighbors, distances, times, spans, iters
        grow = min_seconds * 1.4 / max(seconds, 1e-9) if seconds / min_seconds > 0.1 else 10.0
        iters = max(int(grow * iters), iters + 1)


def _measure(searcher, Q, k, params, bs, threads, cache):
    searcher.prepare(k, params, threads)
    neighbors, distances, times, spans, iters = _run(searcher, Q, k, bs, threads, on_run=searcher.reset)
    info = {"threads": threads, "iterations": iters, **searcher.stats(len(times) * bs)}
    tmp = cache[:-4] + ".tmp.npz"
    np.savez(tmp, neighbors=neighbors, distances=distances, times=times, spans=spans, info=json.dumps(info))
    os.replace(tmp, cache)


class _CpuSearcher:
    """iceberg.vector_search: one query after another within a batch, reading
    object storage. stats() is the bytes and requests per query."""

    def __init__(self, tbl, column):
        self.tbl, self.column = tbl, column

    def prepare(self, k, params, threads):
        self.kw = {"k": k, "selected_fields": ("id",), **params}

    def __call__(self, t, batch):
        from lakehouse_ann.iceberg import vector_search
        k = self.kw["k"]
        ids = np.full((len(batch), k), -1, np.int64)
        dist = np.full((len(batch), k), np.inf, np.float32)
        for i, q in enumerate(batch):
            r = vector_search(self.tbl, self.column, q, **self.kw)
            ids[i, :r.num_rows] = r["id"].to_numpy()
            dist[i, :r.num_rows] = r["_distance"].to_numpy()
        return ids, dist

    def reset(self):
        from lakehouse_ann.search import STATS
        STATS.clear()

    def stats(self, queries):
        from lakehouse_ann.search import STATS
        tot = collections.Counter()
        for s in list(STATS):
            tot.update(index_bytes=s.index_bytes, index_requests=s.index_requests,
                       vector_bytes=s.vector_bytes_read, vector_requests=s.vector_requests,
                       candidates=s.candidates)
        info = {name: round(tot[name] / queries) for name in
                ("index_bytes", "index_requests", "vector_bytes", "vector_requests", "candidates")}
        info["total_bytes"] = info["index_bytes"] + info["vector_bytes"]
        info["total_requests"] = info["index_requests"] + info["vector_requests"]
        return info

    def close(self):
        pass


@functools.cache
def _device_memory():
    """cudaMallocAsync as the device memory resource: stream-ordered, like the
    RMM pool cuVS Bench sets, without the pool's per-stream free lists, which
    slow every later search down once many threads' streams have searched."""
    import rmm
    rmm.mr.set_current_device_resource(rmm.mr.CudaAsyncMemoryResource())


class _GpuSearcher:
    """lakehouse_ann.gpu_search.GpuIndex: the table loaded into GPU memory once
    (timed, reported as load_s and load_GB), then every batch is one
    search_batch on the thread's own CUDA stream, as cuVS Bench gives each
    benchmark thread a stream. With `dynamic_batching`, the threads' batches
    go through one gpu_search.Batcher instead, which runs the queued ones
    together. Queries read no object storage."""

    def __init__(self, tbl, column):
        import cupy as cp

        from lakehouse_ann.gpu_search import GpuIndex
        _device_memory()
        self.cp = cp
        self.streams, self.batcher = [], None
        self.gi = GpuIndex.load(tbl, column, columns=("id",), file_workers=8)
        self.ids = self.gi.columns["id"].to_numpy()
        print(f"[lakehouse] {'.'.join(tbl.name())}: {self.gi.n_rows:,} rows in GPU memory, loaded in "
              f"{self.gi.load_seconds:.1f}s ({self.gi.bytes_read / 1e9:.1f} GB read)", flush=True)

    def prepare(self, k, params, threads):
        from lakehouse_ann.gpu_search import Batcher
        self.k, self.nprobe = k, params.get("nprobe", 8)
        if self.batcher is not None:
            self.batcher.close()
        self.batcher = Batcher(self.gi, k, self.nprobe) if params.get("dynamic_batching") else None
        while len(self.streams) < threads:
            self.streams.append(self.cp.cuda.Stream(non_blocking=True))

    def __call__(self, t, batch):
        if self.batcher is not None:
            dist, pos = self.batcher.search(batch)
        else:
            dist, pos = self.gi.search_batch(batch, self.k, self.nprobe, stream=self.streams[t])
        return np.where(pos >= 0, self.ids[np.maximum(pos, 0)], -1), dist

    def reset(self):
        pass

    def stats(self, queries):
        return {"load_s": round(self.gi.load_seconds, 1), "load_GB": round(self.gi.bytes_read / 1e9, 2)}

    def close(self):
        if self.batcher is not None:
            self.batcher.close()
        self.gi.close()
        self.gi = None
        self.cp.get_default_memory_pool().free_all_blocks()


def register() -> None:
    if not get_registry().is_registered("lakehouse"):
        register_backend("lakehouse", LakehouseBackend)
    if "lakehouse" not in _CONFIG_LOADER_REGISTRY:
        register_config_loader("lakehouse", LakehouseConfigLoader)


def _write_bin(path: str, a: np.ndarray) -> None:
    """cuVS Bench's .fbin / .ibin: uint32 rows, uint32 cols, then the data."""
    with open(path, "wb") as f:
        np.array(a.shape, np.uint32).tofile(f)
        np.ascontiguousarray(a).tofile(f)


def _exact_top_k(Q: np.ndarray, corpus: str, k: int) -> np.ndarray:
    """ids of the exact L2 top-k of each query over the staged files, on the GPU if CuPy is there."""
    import pyarrow.parquet as pq

    from lakehouse_ann.build import embedding_matrix
    try:
        import cupy as xp
        xp.cuda.runtime.getDeviceCount()
    except Exception:
        xp = np
    q = xp.asarray(Q)
    dist = np.full((len(Q), 0), np.inf, np.float32)
    ids = np.zeros((len(Q), 0), np.int64)
    for f in sorted(glob.glob(corpus)):
        t = pq.read_table(f, columns=["id", "embedding"])
        e = xp.asarray(embedding_matrix(t["embedding"]))
        d = (e * e).sum(1)[None, :] - 2 * q @ e.T
        top = xp.argpartition(d, k - 1, axis=1)[:, :k]
        d_top = xp.take_along_axis(d, top, 1)
        top, d_top = (top.get(), d_top.get()) if xp is not np else (top, d_top)
        dist = np.concatenate([dist, d_top], axis=1)
        ids = np.concatenate([ids, t["id"].to_numpy()[top]], axis=1)
        o = np.argsort(dist, axis=1)[:, :k]
        dist, ids = np.take_along_axis(dist, o, 1), np.take_along_axis(ids, o, 1)
    return ids


def cmd_prep(a) -> None:
    """query.fbin and groundtruth.neighbors.ibin: the first --n queries of a
    `laion_prep.py` directory with their exact top-k over its corpus, or of an
    .npz holding queries `Q` and a ground-truth array."""
    if bool(a.data) == bool(a.queries):
        sys.exit("give one of --data (a laion_prep.py directory) or --queries (an .npz file)")
    if a.data:
        import pyarrow.parquet as pq

        from lakehouse_ann.build import embedding_matrix
        t = pq.read_table(os.path.join(a.data, "queries.parquet"), columns=["embedding"])
        Q = embedding_matrix(t["embedding"])[:a.n].astype(np.float32)
        truth = _exact_top_k(Q, os.path.join(a.data, "corpus", "*.parquet"), a.k)
    else:
        z = np.load(a.queries)
        Q, truth = z["Q"][:a.n].astype(np.float32), z[a.truth][:a.n]
    if truth.max() >= 2 ** 31:
        sys.exit("row ids do not fit cuVS Bench's int32 ground truth")
    out = os.path.join(a.dataset_path, a.dataset)
    os.makedirs(out, exist_ok=True)
    _write_bin(os.path.join(out, "query.fbin"), Q)
    _write_bin(os.path.join(out, "groundtruth.neighbors.ibin"), truth.astype(np.int32))
    print(f"{out}: {len(Q)} queries, dim {Q.shape[1]}, top-{truth.shape[1]} ground truth")


def cmd_summary(a) -> None:
    """results.md: the builds, every search point, and the plots' tables: the
    average build time (build plot), QPS (throughput plot) and latency (latency
    plot) of each algorithm's Pareto-frontier points in each recall band."""
    import pandas as pd
    root = os.path.join(a.dataset_path, a.dataset, "result")

    def frame(pattern):
        files = sorted(glob.glob(os.path.join(root, pattern)))
        return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else None

    stem = f"*,k{a.count},bs{a.batch_size}"
    builds, raw = frame("build/*.csv"), frame(f"search/{stem},raw.csv")
    if raw is None:
        sys.exit(f"no search results for k={a.count}, batch size {a.batch_size} in {root}")
    raw["n_clusters"] = raw["index_name"].str.extract(r"n_clusters(\d+)", expand=False).astype(int)
    if "threads" not in raw:
        raw["threads"] = 1
    raw["threads"] = raw["threads"].fillna(1).astype(int)
    lines = [f"# {a.dataset}: lakehouse-ann on cuVS Bench", "",
             f"k={a.count}, batch size {a.batch_size}, {a.queries_note}"]
    if builds is not None:
        builds = builds.sort_values(["algo_name", "n_clusters"])
        lines += ["", "## Builds", "", "| index | build s | files | rows | index MB | data GB |",
                  "|---|---:|---:|---:|---:|---:|"]
        for _, b in builds.iterrows():
            lines.append(f"| {b['index_name']} | {b['time']:.0f} | {b['files']} | {b['rows']:,} | "
                         f"{(b['ivf_bytes'] + b['runs_bytes']) / 1e6:.0f} | {b['data_bytes'] / 1e9:.1f} |")
    params = ["n_clusters", "nprobe", "threads"] + (["dynamic_batching"] if "dynamic_batching" in raw else [])

    def cell(r, col):
        if pd.isna(r[col]):
            return ""
        return ("yes" if r[col] in (True, "True") else "no") if col == "dynamic_batching" else str(int(r[col]))

    def num(r, col, fmt):
        return "-" if col not in r or pd.isna(r[col]) else format(r[col] / (1e6 if col == "total_bytes" else 1), fmt)

    lines += ["", "## Search points", "", "| algorithm | " + " | ".join(params)
              + " | recall@10 | QPS | latency ms | MB/query | requests/query | GPU load s |",
              "|---|" + "---:|" * (len(params) + 6)]
    for _, r in raw.sort_values(["algo_name", *params]).iterrows():
        cells = [cell(r, c) for c in params]
        lines.append(f"| {r['algo_name']} | " + " | ".join(cells)
                     + f" | {r['recall']:.3f} | {r['throughput']:.3f} | {r['latency'] * 1e3:.1f} | "
                     f"{num(r, 'total_bytes', '.0f')} | {num(r, 'total_requests', '.0f')} | {num(r, 'load_s', '.0f')} |")
    # create_plot_build / create_plot_search: recall bands [0.8, 0.9), [0.9, 0.95), [0.95, 0.99), [0.99, 1].
    bands = ((0.8, 0.9, "80–90%"), (0.9, 0.95, "90–95%"), (0.95, 0.99, "95–99%"), (0.99, math.inf, "≥ 99%"))

    def band_table(title, front, col, fmt):
        algos = sorted(front["algo_name"].unique())
        lines.extend(["", f"## {title}", "", "| recall | " + " | ".join(algos) + " |",
                      "|---|" + "---:|" * len(algos)])
        for lo, hi, name in bands:
            in_band = front[(front["recall"] >= lo) & (front["recall"] < hi)].groupby("algo_name")[col].mean()
            lines.append(f"| {name} | " + " | ".join(format(in_band[x], fmt) if x in in_band else "-"
                                                    for x in algos) + " |")

    tput, lat = frame(f"search/{stem},throughput.csv"), frame(f"search/{stem},latency.csv")
    if builds is not None:
        build_s = builds.drop_duplicates(["algo_name", "index_name"]).set_index("index_name")["time"]
        tput["build_s"] = tput["index_name"].map(build_s)
        band_table("Average build time within recall range (s)", tput[tput["build_s"].notna()], "build_s", ".0f")
    band_table("Average QPS within recall range (throughput plot)", tput, "throughput", ".1f")
    lat["latency_ms"] = lat["latency"] * 1e3
    band_table("Average latency within recall range, ms (latency plot)", lat, "latency_ms", ".1f")
    with open(a.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {a.out}")


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] in ("run", "plot"):
        cmd, rest = sys.argv[1], sys.argv[2:]
        if cmd == "run":
            register()
            from cuvs_bench.run.__main__ import main as cli
        else:
            from cuvs_bench.plot.__main__ import main as cli
        cli(args=rest, prog_name=f"lakehouse.py {cmd}")
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep", help="write a dataset's query and ground-truth files")
    p.add_argument("--data", help="directory written by bench/laion_prep.py (queries.parquet, corpus/)")
    p.add_argument("--queries", help="or: an .npz with queries `Q` and a ground-truth array")
    p.add_argument("--truth", default="truth_none", help="ground-truth array in that file")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("-k", type=int, default=10, help="ground-truth depth with --data")
    s = sub.add_parser("summary", help="results.md from the result CSVs")
    s.add_argument("--out", required=True)
    s.add_argument("-k", "--count", type=int, default=10)
    s.add_argument("-bs", "--batch-size", type=int, default=1)
    s.add_argument("--queries-note", default="")
    for x in (p, s):
        x.add_argument("--dataset", required=True)
        x.add_argument("--dataset-path", required=True)
    sub.add_parser("run", help="cuVS Bench's run CLI with this backend (see --help there)")
    sub.add_parser("plot", help="cuVS Bench's plot CLI")
    a = ap.parse_args()
    {"prep": cmd_prep, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()

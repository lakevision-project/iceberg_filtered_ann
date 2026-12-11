"""cuVS Bench backend for lakehouse-ann: build and search Pareto plots made by
cuVS Bench's own sweep, recall, CSV export and plotting code.

cuVS Bench (https://github.com/NVIDIA/cuvs/tree/main/python/cuvs_bench) runs
an algorithm's build x search parameter grid from a YAML file, scores every
point against a ground-truth file, writes <dataset>/result/{build,search}/*.csv
(with the throughput and latency Pareto frontiers) and plots them. This module
registers a `lakehouse` backend with it, the way its OpenSearch and
Elasticsearch backends plug in:

  build   write_indexed_table: an Iceberg table on object storage with a
          Puffin IVF index per data file (and PQ codes with pq_subspaces).
          Build time is the whole write: read, k-means, Parquet + Puffin, upload.
  search  vector_search, one query at a time (batch size 1). QPS is queries
          over the summed per-query wall time; latency is per query. Each
          point also records the bytes and requests a query makes.

Algorithms are algos/lakehouse*.yaml (`gpu:` picks the k-means engine;
`constraints:` names build / search checks as in cuVS Bench, e.g.
lakehouse_ivf_search below), datasets are datasets/datasets.yaml; the
backend's own settings (catalog, object store, staged source files) come from
--backend-config:

    python bench/cuvs_bench/lakehouse.py prep --data /data/laion/10m \\
        --n 50 --dataset-path /data/cuvs_bench --dataset laion-10M-768-image
    python bench/cuvs_bench/lakehouse.py run --backend-config backend.yaml \\
        --dataset laion-10M-768-image --dataset-path /data/cuvs_bench \\
        --algorithms lakehouse_ivf_flat_cuvs --groups base -k 10 -bs 1 -m latency --build --search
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
import glob
import importlib
import json
import math
import os
import sys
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
                                  {"gpu": bool(conf.get("gpu")), "constraints": conf.get("constraints", {})}))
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
                index = IndexConfig(name=name, algo=algo, build_param=build, search_params=points,
                                    file=os.path.join(dataset_path, dataset, "index", name))
                configs.append(BenchmarkConfig(indexes=[index], backend_config={
                    "name": name, "algo": algo, "group": group, "gpu": meta["gpu"],
                    "table": f"{namespace}.{name.replace('.', '_')}", **settings}))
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
        record = index.file + ".json"
        cat = self._catalog()
        if not force and os.path.exists(record) and cat.table_exists(table):
            with open(record) as f:
                done = json.load(f)
            print(f"[lakehouse] {index.name}: built before in {done['build_time_seconds']:.0f}s, "
                  f"reusing {table}", flush=True)
            return BuildResult(index_path=index.name, build_time_seconds=done["build_time_seconds"],
                               index_size_bytes=done["index_size_bytes"], algorithm=self.algo,
                               build_params=params, metadata={**meta, **done["metadata"]})
        from pyiceberg.exceptions import NoSuchTableError

        from lakehouse_ann.puffin import index_refs
        from lakehouse_ann.write import write_indexed_table
        try:
            cat.drop_table(table)
        except NoSuchTableError:
            pass
        layout = params.get("layout", "zstd")
        extra = {"pq_subspaces": params["pq_subspaces"]} if params.get("pq_subspaces") else {}
        t0 = time.perf_counter()
        tbl = write_indexed_table(cat, table, self.config["source"], self.column,
                                  n_clusters=params.get("n_clusters", 256),
                                  row_group_size=self.config.get("row_group_size", 512),
                                  compress_embedding=layout == "zstd",
                                  max_rows_per_file=self.config.get("max_rows_per_file", 200_000),
                                  gpu=self.config["gpu"], max_workers=self.config.get("build_workers", 4),
                                  log=lambda msg: print(f"[lakehouse] {msg}", flush=True), **extra)
        seconds = time.perf_counter() - t0
        refs = list(index_refs(tbl, self.column).values())
        files = list(tbl.scan().plan_files())
        info = {"gpu": self.config["gpu"], "table": table, "files": len(files),
                "rows": sum(f.file.record_count for f in files),
                "data_bytes": sum(f.file.file_size_in_bytes for f in files),
                "ivf_bytes": sum(r.length for r in refs),
                "runs_bytes": sum(r.runs_length or 0 for r in refs),
                "pq_bytes": sum(getattr(r, "pq_length", None) or 0 for r in refs)}
        size = info["ivf_bytes"] + info["runs_bytes"] + info["pq_bytes"]
        os.makedirs(os.path.dirname(record), exist_ok=True)
        with open(record, "w") as f:
            json.dump({"build_time_seconds": seconds, "index_size_bytes": size, "metadata": info}, f, indent=1)
        print(f"[lakehouse] {index.name}: built in {seconds:.1f}s, {info}", flush=True)
        return BuildResult(index_path=index.name, build_time_seconds=seconds, index_size_bytes=size,
                           algorithm=self.algo, build_params=params, metadata={**meta, **info})

    def search(self, dataset, indexes, k, batch_size=1, mode="latency", force=False,
               search_threads=None, dry_run=False) -> list[SearchResult]:
        if batch_size != 1:
            raise ValueError("the lakehouse reader answers one query at a time: run with -bs 1")
        index = indexes[0]
        meta = {"group": self.config["group"], "index_name": index.name}
        params = index.search_params or [{}]
        if dry_run:
            return [SearchResult(neighbors=np.zeros((0, k), np.int64), distances=np.zeros((0, k), np.float32),
                                 search_time_ms=0.0, queries_per_second=0.0, recall=0.0, algorithm=self.algo,
                                 search_params=[p], metadata={**meta, "dry_run": True}) for p in params]
        Q = dataset.query_vectors
        cache_dir = index.file + ".search"
        os.makedirs(cache_dir, exist_ok=True)
        tbl = None
        results = []
        for p in params:
            key = ".".join(f"{name}{value}" for name, value in p.items()) or "default"
            cache = os.path.join(cache_dir, f"k{k}.n{len(Q)}.{key}.npz")
            if force or not os.path.exists(cache):
                if tbl is None:
                    tbl = self._catalog().load_table(self.config["table"])
                self._measure(tbl, Q, k, p, cache)
            z = np.load(cache)
            times, info = z["times"], json.loads(str(z["info"]))
            total = float(times.sum())
            ms = np.percentile(times, [50, 95, 99]) * 1e3
            print(f"[lakehouse] {index.name} {p}: {len(Q) / total:.3f} QPS, p50 {ms[0]:.0f} ms, "
                  f"{info['total_bytes'] / 1e6:.1f} MB and {info['total_requests']} requests per query",
                  flush=True)
            results.append(SearchResult(
                neighbors=z["neighbors"], distances=z["distances"], search_time_ms=total * 1e3,
                queries_per_second=len(Q) / total, recall=0.0, algorithm=self.algo, search_params=[p],
                latency_percentiles={"p50": ms[0], "p95": ms[1], "p99": ms[2]},
                metadata={**meta, "latency_seconds": total / len(Q), "p50_ms": round(ms[0], 1),
                          "p95_ms": round(ms[1], 1), **info}))
        return results

    def _measure(self, tbl, Q, k, params, cache):
        from lakehouse_ann.iceberg import vector_search
        from lakehouse_ann.search import STATS
        kw = {"k": k, "selected_fields": ("id",), **params}
        vector_search(tbl, self.column, Q[0], **kw)                    # warm-up
        neighbors = np.full((len(Q), k), -1, np.int64)
        distances = np.full((len(Q), k), np.inf, np.float32)
        times = np.zeros(len(Q))
        tot = collections.Counter()
        for i, q in enumerate(Q):
            STATS.clear()
            t0 = time.perf_counter()
            r = vector_search(tbl, self.column, q, **kw)
            times[i] = time.perf_counter() - t0
            neighbors[i, :r.num_rows] = r["id"].to_numpy()
            distances[i, :r.num_rows] = r["_distance"].to_numpy()
            for s in STATS:
                tot.update(index_bytes=s.index_bytes, index_requests=s.index_requests,
                           pq_bytes=getattr(s, "pq_bytes", 0), pq_requests=getattr(s, "pq_requests", 0),
                           vector_bytes=s.vector_bytes_read, vector_requests=s.vector_requests,
                           candidates=s.candidates)
        info = {name: round(tot[name] / len(Q)) for name in
                ("index_bytes", "index_requests", "pq_bytes", "pq_requests", "vector_bytes",
                 "vector_requests", "candidates")}
        info["total_bytes"] = info["index_bytes"] + info["pq_bytes"] + info["vector_bytes"]
        info["total_requests"] = info["index_requests"] + info["pq_requests"] + info["vector_requests"]
        tmp = cache[:-4] + ".tmp.npz"
        np.savez(tmp, neighbors=neighbors, distances=distances, times=times, info=json.dumps(info))
        os.replace(tmp, cache)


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
    """results.md: every build and search point, and the best QPS per recall level."""
    import pandas as pd
    root = os.path.join(a.dataset_path, a.dataset, "result")
    builds = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(root, "build", "*.csv")))])
    raw = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(root, "search", "*,raw.csv")))])
    raw["n_clusters"] = raw["index_name"].str.extract(r"n_clusters(\d+)", expand=False).astype(int)
    builds = builds.sort_values(["algo_name", "n_clusters"])
    lines = [f"# {a.dataset}: lakehouse-ann on cuVS Bench", "",
             f"k={a.count}, batch size 1, {a.queries_note}", "", "## Builds", "",
             "| index | build s | files | rows | index MB | PQ MB | data GB |", "|---|---:|---:|---:|---:|---:|---:|"]
    for _, b in builds.iterrows():
        lines.append(f"| {b['index_name']} | {b['time']:.0f} | {b['files']} | {b['rows']:,} | "
                     f"{(b['ivf_bytes'] + b['runs_bytes']) / 1e6:.0f} | {b['pq_bytes'] / 1e6:.0f} | "
                     f"{b['data_bytes'] / 1e9:.1f} |")
    by_k = builds.pivot_table(index="n_clusters", columns="algo_name", values="time")
    lines += ["", "## Build seconds by cluster count", "",
              "| n_clusters | " + " | ".join(by_k.columns) + " |", "|---:|" + "---:|" * len(by_k.columns)]
    for k_, row in by_k.iterrows():
        lines.append(f"| {k_} | " + " | ".join("-" if math.isnan(v) else f"{v:.0f}" for v in row) + " |")
    if {"lakehouse_ivf_flat_numpy", "lakehouse_ivf_flat_cuvs"} <= set(by_k.columns):
        ratio = by_k["lakehouse_ivf_flat_numpy"] / by_k["lakehouse_ivf_flat_cuvs"]
        lines += ["", "NumPy / cuVS build time: " + ", ".join(
            f"{v:.1f}x at {k_}" for k_, v in ratio.items() if not math.isnan(v)) + "."]
    params = ["n_clusters", *[c for c in ("nprobe", "pq_rerank") if c in raw]]
    lines += ["", "## Search points", "", "| algorithm | " + " | ".join(params)
              + " | recall@10 | QPS | p50 ms | MB/query | requests/query |",
              "|---|" + "---:|" * (len(params) + 5)]
    for _, r in raw.sort_values(["algo_name", *params]).iterrows():
        cells = ["" if pd.isna(r[c]) else str(int(r[c])) for c in params]
        lines.append(f"| {r['algo_name']} | " + " | ".join(cells)
                     + f" | {r['recall']:.3f} | {r['throughput']:.3f} | {r['p50_ms']:.0f} | "
                     f"{r['total_bytes'] / 1e6:.0f} | {r['total_requests']:.0f} |")
    levels = (0.8, 0.9, 0.95, 0.99)
    lines += ["", "## Best QPS at a recall of at least", "",
              "| algorithm | " + " | ".join(f"{x:.2f}" for x in levels) + " |", "|---|" + "---:|" * len(levels)]
    for algo, g in raw.groupby("algo_name"):
        cells = []
        for x in levels:
            ok = g[g["recall"] >= x]
            if ok.empty:
                cells.append("-")
                continue
            r = ok.loc[ok["throughput"].idxmax()]
            at = ", ".join(f"{c} {int(r[c])}" for c in params if not pd.isna(r[c]))
            cells.append(f"{r['throughput']:.3f} ({at})")
        lines.append(f"| {algo} | " + " | ".join(cells) + " |")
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

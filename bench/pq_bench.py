"""PQ codes in Puffin vs. exact-vector probing on public LAION CLIP ViT-L/14
embeddings, in Iceberg tables on S3-compatible object storage (e.g. a local MinIO).

    python bench/laion_prep.py laion10m --src /data/laion/l14-10m --out /data/laion/10m   # see that script
    python bench/laion_prep.py laion1m --out /data/laion/1m
    python bench/pq_bench.py queries --set laion10m --data /data/laion/10m --queries text \\
        --captions /data/laion/1m/holdout.parquet
    python bench/pq_bench.py build   --set laion10m --data /data/laion/10m --catalog-db /data/laion/cat.db
    python bench/pq_bench.py search  --set laion10m --data /data/laion/10m --queries text \\
        --catalog-db /data/laion/cat.db --json bench/results/pq_laion10m_text.json

  queries  the exact top-10 over the corpus, computed on the GPU, unfiltered
           and under each of the set's metadata filters, of:
             laion10m text    CLIP ViT-L/14 text embeddings of the laion1m
                              held-out captions (text-to-image search)
             laion10m image   the published held-out image embeddings
             laion1m caption  the held-out rows' own vectors; laion-1m's
                              `img_emb` is the CLIP ViT-L/14 embedding of
                              the caption, not of the image
  build    two tables from the same staged files, split into files of 200k
           rows, both with Puffin indexes (256 clusters, built on the GPU)
           and dim/8-byte PQ codes per row:
             zstd   the default layout: zstd embeddings, 512-row groups
             plain  PLAIN embeddings + IFVR byte runs (ranged vector reads)
  search   per table, filter, nprobe, rerank depth (0 = no PQ), rerank scope
           (per file or per query) and coalesce gap: recall@10 against exact
           search, latency, and every byte and request a query makes for
           index blobs, PQ codes and vectors.

Object storage defaults to MinIO's defaults (http://127.0.0.1:9000,
minioadmin / minioadmin); override with --s3-endpoint and the
AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY environment variables.
"""
from __future__ import annotations

import argparse
import collections
import glob
import itertools
import json
import os
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

TEXT_MODEL = "openai/clip-vit-large-patch14"    # the model behind both sets' vectors
SETS = {   # metadata filters per set: name -> (row_filter, the same test on the staged columns)
    "laion1m": {"none": (None, None),
                "10%": ("similarity >= 0.37", lambda c: c["similarity"] >= 0.37),
                "1%": ("width >= 768", lambda c: c["width"] >= 768),
                "nsfw": ("nsfw = 'NSFW'", lambda c: c["nsfw"] == "NSFW")},
    "laion10m": {"none": (None, None)},
}
FILTER_COLUMNS = {"laion1m": ["similarity", "nsfw", "width"], "laion10m": []}
QUERIES = {   # query kinds per set
    "laion1m": {"caption": "the held-out rows' own vectors (CLIP ViT-L/14 caption embeddings)"},
    "laion10m": {"text": "CLIP ViT-L/14 text embeddings of held-out laion-1m captions (text-to-image)",
                 "image": "the published held-out image embeddings (image-to-image)"},
}
LAYOUTS = {"zstd": True, "plain": False}         # compress_embedding


def _staged(a):
    """(id, filter columns, embeddings) of every staged corpus file, in file order."""
    import pyarrow.parquet as pq
    from lakehouse_ann.build import embedding_matrix
    for f in sorted(glob.glob(os.path.join(a.data, "corpus", "*.parquet"))):
        t = pq.read_table(f, columns=["id", *FILTER_COLUMNS[a.set], "embedding"])
        cols = {c: t[c].to_numpy(zero_copy_only=False) for c in FILTER_COLUMNS[a.set]}
        yield t["id"].to_numpy(), cols, embedding_matrix(t["embedding"])


def _held_out_queries(a):
    import pyarrow.parquet as pq
    from lakehouse_ann.build import embedding_matrix
    t = pq.read_table(os.path.join(a.data, "holdout.parquet"), columns=["id", "embedding"])
    return t["id"].to_numpy()[:a.n], embedding_matrix(t["embedding"])[:a.n], {}


def _text_queries(a):
    import pyarrow.parquet as pq
    import torch
    from transformers import CLIPModel, CLIPTokenizer
    if not a.captions:
        sys.exit("--captions: a holdout.parquet written by `laion_prep.py laion1m`")
    t = pq.read_table(a.captions, columns=["id", "caption"])
    ids = t["id"].to_numpy()[:a.n]
    text = [c or "" for c in t["caption"].to_pylist()[:a.n]]
    tok = CLIPTokenizer.from_pretrained(TEXT_MODEL)
    model = CLIPModel.from_pretrained(TEXT_MODEL, dtype=torch.float32).to("cuda").eval()
    out = []
    with torch.no_grad():
        for lo in range(0, len(text), 256):
            x = tok(text[lo:lo + 256], padding=True, truncation=True, max_length=77, return_tensors="pt")
            e = model.get_text_features(**x.to("cuda"))
            out.append(getattr(e, "pooler_output", e).float().cpu().numpy())
    Q = np.concatenate(out)
    return ids, (Q / np.linalg.norm(Q, axis=1, keepdims=True)).astype(np.float32), {"model": TEXT_MODEL}


def _image_queries(a):
    import pyarrow.parquet as pq
    from lakehouse_ann.build import embedding_matrix
    t = pq.read_table(os.path.join(a.data, "queries.parquet"))
    return (t["query_id"].to_numpy()[:a.n], embedding_matrix(t["embedding"])[:a.n],
            {"published_neighbors": np.stack(t["neighbors"].to_numpy(zero_copy_only=False)[:a.n])})


def _queries_file(a) -> str:
    return os.path.join(a.data, f"queries_{a.queries}.npz")


def cmd_queries(a):
    import cupy as cp
    qids, Q, extra = {"caption": _held_out_queries, "text": _text_queries,
                      "image": _image_queries}[a.queries](a)
    print(f"  {len(Q)} {a.queries} queries, dim {Q.shape[1]}", flush=True)
    k, t0, filters = 10, time.perf_counter(), SETS[a.set]
    qd = cp.asarray(Q)
    best = {name: (np.full((len(Q), 0), np.inf, np.float32), np.zeros((len(Q), 0), np.int64))
            for name in filters}
    n, kept = 0, collections.Counter()
    for ids, cols, E in _staged(a):
        n += len(ids)
        Ed = cp.asarray(E)
        d = ((Ed * Ed).sum(1)[None, :] - 2 * qd @ Ed.T)
        for name, (_, test) in filters.items():
            keep = None if test is None else np.asarray(test(cols), bool)
            kept[name] += len(ids) if keep is None else int(keep.sum())
            dd = d if keep is None else d[:, cp.asarray(np.flatnonzero(keep))]
            fid = ids if keep is None else ids[keep]
            kk = min(k, dd.shape[1])
            if not kk:
                continue
            top = cp.argpartition(dd, kk - 1, axis=1)[:, :kk]
            dist, prev = best[name]
            dist = np.concatenate([dist, cp.take_along_axis(dd, top, 1).get()], axis=1)
            cand = np.concatenate([prev, fid[top.get()]], axis=1)
            o = np.argsort(dist, axis=1)[:, :k]
            best[name] = (np.take_along_axis(dist, o, 1), np.take_along_axis(cand, o, 1))
    top1 = (1 - best["none"][0][:, 0]) / 2       # d = |e|^2 - 2 q.e = 1 - 2 cos for unit vectors
    print(f"  exact top-{k} over {n:,} rows ({time.perf_counter() - t0:.0f}s); mean top-1 cosine "
          f"{top1.mean():.3f}; selectivity "
          + ", ".join(f"{name} {kept[name] / n:.2%}" for name in filters), flush=True)
    if "published_neighbors" in extra:
        pub = extra["published_neighbors"][:, :k]
        agree = np.mean([len(set(a_) & set(b_)) / k for a_, b_ in zip(best["none"][1], pub)])
        print(f"  agreement with the published top-{k}: {agree:.4f}", flush=True)
    np.savez(_queries_file(a), qids=qids, Q=Q, top1_cosine=top1,
             selectivity=np.array([kept[name] / n for name in filters]),
             **{f"truth_{name}": best[name][1] for name in filters},
             **{k_: v for k_, v in extra.items() if isinstance(v, np.ndarray)})


def _catalog(a):
    from pyiceberg.catalog.sql import SqlCatalog
    return SqlCatalog("pq", uri=f"sqlite:///{a.catalog_db}", warehouse=a.warehouse, **{
        "s3.endpoint": a.s3_endpoint, "s3.region": "us-east-1",
        "s3.access-key-id": os.environ.get("AWS_ACCESS_KEY_ID", "minioadmin"),
        "s3.secret-access-key": os.environ.get("AWS_SECRET_ACCESS_KEY", "minioadmin")})


def _dim(a) -> int:
    import pyarrow.parquet as pq
    f = sorted(glob.glob(os.path.join(a.data, "corpus", "*.parquet")))[0]
    return pq.read_schema(f).field("embedding").type.list_size


def _table_name(a, layout: str) -> str:
    """`<set>.<layout>` for the default dim / 8 codes, `<set>.<layout>_pq<M>` otherwise."""
    return f"{a.set}.{layout}" + (f"_pq{a.pq_subspaces}" if a.pq_subspaces else "")


def cmd_build(a):
    from lakehouse_ann.puffin import index_refs
    from lakehouse_ann.write import write_indexed_table
    cat = _catalog(a)
    m = a.pq_subspaces or _dim(a) // 8
    out = {}
    for layout in a.layouts:
        name = _table_name(a, layout)
        try:
            cat.drop_table(name)
        except Exception:
            pass
        t0 = time.perf_counter()
        tbl = write_indexed_table(cat, name, os.path.join(a.data, "corpus", "*.parquet"), "embedding",
                                  n_clusters=256, row_group_size=512,
                                  compress_embedding=LAYOUTS[layout], max_rows_per_file=200_000,
                                  gpu=True, pq_subspaces=m, max_workers=a.workers,
                                  log=lambda msg: print(f"  [{layout}] {msg}", flush=True)
                                  if "built" not in msg else None)
        refs = index_refs(tbl, "embedding").values()
        files = list(tbl.scan().plan_files())
        out[layout] = {"build_s": round(time.perf_counter() - t0, 1), "files": len(files),
                       "rows": sum(f.file.record_count for f in files), "pq_subspaces": m,
                       "data_bytes": sum(f.file.file_size_in_bytes for f in files),
                       "ivf_bytes": sum(r.length for r in refs),
                       "runs_bytes": sum(r.runs_length or 0 for r in refs),
                       "pq_bytes": sum(r.pq_length or 0 for r in refs)}
        print(f"{layout}: {json.dumps(out[layout])}", flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)


def _run(tbl, Q, truth, filt, nprobe, rerank, scope, gap):
    from lakehouse_ann.iceberg import vector_search
    from lakehouse_ann.search import STATS
    kw = dict(k=10, nprobe=nprobe, use_pq=rerank > 0, pq_rerank=rerank or 100,
              pq_rerank_scope=scope, selected_fields=("id",))
    if gap is not None:
        kw["coalesce_gap"] = gap
    if filt:
        kw["row_filter"] = filt
    vector_search(tbl, "embedding", Q[0], **kw)                    # warm-up
    hits, times = [], []
    tot = collections.Counter()
    plans = collections.Counter()
    for q, want in zip(Q, truth):
        STATS.clear()
        t0 = time.perf_counter()
        got = vector_search(tbl, "embedding", q, **kw)["id"].to_pylist()
        times.append(time.perf_counter() - t0)
        hits.append(len(set(got) & set(want.tolist())) / len(want))
        for s in STATS:
            plans[s.plan] += 1
            tot.update(index_bytes=s.index_bytes, index_requests=s.index_requests,
                       pq_bytes=s.pq_bytes, pq_requests=s.pq_requests,
                       vector_bytes=s.vector_bytes_read, vector_requests=s.vector_requests,
                       candidates=s.candidates, pq_scored=s.pq_scored)
    n = len(Q)
    per_q = {key: round(v / n) for key, v in tot.items()}
    per_q["total_bytes"] = per_q["index_bytes"] + per_q["pq_bytes"] + per_q["vector_bytes"]
    per_q["total_requests"] = per_q["index_requests"] + per_q["pq_requests"] + per_q["vector_requests"]
    times.sort()
    return {"recall_at_10": round(float(np.mean(hits)), 4),
            "latency_s_p50": round(statistics.median(times), 3),
            "latency_s_p95": round(times[int(0.95 * (n - 1))], 3),
            "per_query": per_q, "plans": dict(plans)}


def cmd_search(a):
    cat = _catalog(a)
    z = np.load(_queries_file(a))
    Q = z["Q"][:a.n]
    filters = SETS[a.set]
    out = {"setup": {"set": a.set, "queries": len(Q), "dim": int(Q.shape[1]),
                     "pq_subspaces": a.pq_subspaces or int(Q.shape[1]) // 8,
                     "query_kind": QUERIES[a.set][a.queries],
                     "mean_top1_cosine": round(float(z["top1_cosine"][:a.n].mean()), 4),
                     "selectivity": dict(zip(filters, np.round(z["selectivity"], 4).tolist())),
                     "s3_endpoint": a.s3_endpoint}, "runs": []}
    if a.append and a.json and os.path.exists(a.json):
        with open(a.json) as f:
            out["runs"] = json.load(f)["runs"]
    for layout in a.layouts:
        tbl = cat.load_table(_table_name(a, layout))
        for fname in a.filters or list(filters):
            truth = z[f"truth_{fname}"][:a.n]
            for nprobe, rerank, scope, gap in itertools.product(a.nprobe, a.rerank, a.scope, a.gap):
                if not rerank and scope != a.scope[0]:
                    continue                 # no PQ: the scope does not apply
                r = _run(tbl, Q, truth, filters[fname][0], nprobe, rerank, scope, gap)
                r = {"layout": layout, "filter": fname, "nprobe": nprobe, "rerank": rerank,
                     "scope": scope if rerank else None, "coalesce_gap": gap, **r}
                out["runs"].append(r)
                p = r["per_query"]
                print(f"{layout:5s} filter {fname:4s} nprobe {nprobe:3d} rerank {rerank:4d} "
                      f"{(scope if rerank else '-'):5s} gap {'default' if gap is None else f'{gap >> 10}K':>7}: "
                      f"recall {r['recall_at_10']:.3f} p50 {r['latency_s_p50']:.3f}s  "
                      f"MB/q idx {p['index_bytes'] / 1e6:.1f} pq {p['pq_bytes'] / 1e6:.1f} "
                      f"vec {p['vector_bytes'] / 1e6:.1f}  req/q {p['total_requests']}", flush=True)
                if a.json:
                    with open(a.json, "w") as f:
                        json.dump(out, f, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for s in (sub.add_parser("queries"), sub.add_parser("build"), sub.add_parser("search")):
        s.add_argument("--set", required=True, choices=list(SETS))
        s.add_argument("--data", required=True, help="directory written by laion_prep.py")
        if not s.prog.endswith("build"):
            s.add_argument("--queries", required=True, choices=sorted({k for q in QUERIES.values() for k in q}),
                           help="caption (laion1m); text or image (laion10m)")
        if s.prog.endswith("queries"):
            s.add_argument("--n", type=int, default=1000)
            s.add_argument("--captions", help="text queries: holdout.parquet of laion1m")
            continue
        s.add_argument("--catalog-db", required=True, help="SQLite file of the Iceberg catalog")
        s.add_argument("--warehouse", default="s3://lakehouse/laion")
        s.add_argument("--s3-endpoint", default="http://127.0.0.1:9000")
        s.add_argument("--layouts", nargs="+", default=list(LAYOUTS), choices=list(LAYOUTS))
        s.add_argument("--json")
        s.add_argument("--pq-subspaces", type=int, default=0,
                       help="default: dim / 8; other values get their own tables")
        if s.prog.endswith("build"):
            s.add_argument("--workers", type=int, default=4)
        else:
            s.add_argument("--n", type=int, default=200)
            s.add_argument("--filters", nargs="+", help="default: all of the set's filters")
            s.add_argument("--nprobe", nargs="+", type=int, default=[8, 16, 32])
            s.add_argument("--rerank", nargs="+", type=int, default=[0, 50, 100, 200, 400],
                           help="PQ rerank depths; 0 = no PQ")
            s.add_argument("--scope", nargs="+", default=["query"], choices=["file", "query"],
                           help="pq_rerank_scope values: rerank depth per file or per query")
            s.add_argument("--gap", nargs="+", type=lambda v: None if v == "default" else int(v),
                           default=[None], help="coalesce_gap values in bytes ('default' = the "
                           "reader's choice, 1 MiB on object storage)")
            s.add_argument("--append", action="store_true", help="add to the runs already in --json")
    a = ap.parse_args()
    if getattr(a, "queries", None) and a.queries not in QUERIES[a.set]:
        ap.error(f"--queries for {a.set}: one of {', '.join(QUERIES[a.set])}")
    {"queries": cmd_queries, "build": cmd_build, "search": cmd_search}[a.cmd](a)


if __name__ == "__main__":
    main()

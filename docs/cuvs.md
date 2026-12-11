# GPU acceleration with cuVS

[cuVS](https://github.com/rapidsai/cuvs) is NVIDIA's GPU library for vector
search and clustering (k-means, IVF-Flat, IVF-PQ, CAGRA, brute force). This
page describes where it plugs into lakehouse-ann. **§1 (GPU index build) and
§2 (PQ codes in Puffin) are implemented and measured** on one 4 × H100 NVL
machine with cuVS 26.10 ([benchmarks §8–§9](benchmarks.md#8-gpu-index-build-cuvs-50m-rows-on-one-machine)),
including [cuVS Bench](https://github.com/NVIDIA/cuvs/tree/main/python/cuvs_bench)
build and search Pareto sweeps on 10M public LAION embeddings
([§8.1](benchmarks.md#81-build-and-search-pareto-with-cuvs-bench-10m-laion-image-embeddings), [§9](benchmarks.md#9-pq-codes-in-puffin-laion-clip-embeddings-on-minio));
§3 and §4 are still proposals.

The short version: the index *format* stays engine- and hardware-neutral
([other engines](other-engines.md)). A GPU-built index is the same IFVI blob a
CPU build writes, and the PQ codes are our own documented Puffin blob that any
reader scores with a few lines of NumPy. cuVS is how they are **built** fast;
nothing on the read path needs a GPU.

```bash
pip install -e '.[gpu]'            # cuvs-cu13 26.10 + cupy-cuda13x (CUDA 13; see requirements-gpu.txt)
python -m lakehouse_ann.write index  ... --gpu [--pq-subspaces 96]
python -m lakehouse_ann.write attach ... --gpu [--pq-subspaces 96]
```

## Where the time goes

| stage | what happens | where the cost is |
|---|---|---|
| write: embed | text → vectors in a Daft class UDF | already on GPU when available (`embed --gpus`) |
| write: build index | k-means per data file, assign rows, sort rows by cluster | CPU: 32 s of a file's index stage, 485 s for a 250-file, 50M-row rebuild on 40 CPUs. **GPU: 8 s and 180 s**, of which k-means and assignment are 0.2–0.3 s ([benchmarks §8](benchmarks.md#8-gpu-index-build-cuvs-50m-rows-on-one-machine)) |
| query: plan and prune | Iceberg metadata drops files by predicate | small |
| query: probe and fetch | masked posting lists, then candidate vectors from object storage | most of the bytes without PQ codes; with them, the per-file index and codebook reads ([§2](#2-pq-codes-as-a-puffin-blob)) |
| query: score | L2 over candidates, per-file top-k, merge | small for one query |

Queries are bandwidth-bound on object storage, and index builds are
compute-bound. §1 targets the second cost, §2 the first.

## 1. Build indexes on GPU

*Implemented: `--gpu` on `write index` and `write attach`
(`gpu=True` in `write_indexed_table`, `attach_indexes`, `build.build_blob`).
No format change.*

The per-file index is IVF-Flat in all but name: k-means centroids plus posting
lists of row positions ([design §1](design.md#1-an-indexed-parquet-file)).
`lakehouse_ann/gpu.py` replaces `build.kmeans` and `build.assign`:

* **k-means**: `cuvs.cluster.kmeans.fit` (k-means++ seeding, 20 iterations),
  trained on up to 2²⁰ rows, which is every row of a file at the recommended
  sizes. CPU k-means trains on a 65,536-row sample.
* **assignment**: a CuPy float32 GEMM + argmin over all rows, not
  `kmeans.predict` (below).
* Everything after (cluster sort, IFVI serialization, Parquet, Puffin) is the
  CPU code path, so readers can't tell the difference.
* **On Ray**, each index task requests `--gpus-per-task` GPUs (default 0.1). A
  task holds its share for its whole read/index/upload, so the share should be
  small enough that GPUs never limit concurrency. This is coded and tested on a
  single-node Ray cluster; a multi-node GPU cluster has not been tried.

Measured on the 50M-row rebuild ([benchmarks §8](benchmarks.md#8-gpu-index-build-cuvs-50m-rows-on-one-machine)):
485 s → **180 s** wall time (2.7×), k-means 20 s → 0.2 s per file. Trained on the
same sample, cuVS and NumPy give the same recall; training on all rows gives
tighter clusters (GPU nprobe 16 ≈ CPU nprobe 32). What is left of the 8-second
index stage is the CPU-side sort, Parquet encode and zstd.

On 10M LAION CLIP ViT-L/14 image embeddings (768 dims) with cuVS Bench
([§8.1](benchmarks.md#81-build-and-search-pareto-with-cuvs-bench-10m-laion-image-embeddings)),
the GPU build is 5.1–7.0× faster in each recall band of cuVS Bench's build
plot (80% to 99%), and the two builds have the same search Pareto frontier.

What we learned about cuVS 26.10 along the way:

* `kmeans.fit` takes no seed, so two GPU builds of the same file differ
  slightly. Results are correct either way; tests compare quality, not bits.
* `KMeansParams(tol=0)` is rejected; a tiny `tol` keeps the iteration cap as
  the stopping rule.
* `kmeans.predict` can put a row in a slightly farther cluster depending on
  which other rows share the call, so assignment is a plain GEMM.
* Many independent builds of 200k rows each are fine as one `fit` per file:
  0.2 s for 200k × 384 on an H100, small next to the file's I/O.

## 2. PQ codes as a Puffin blob

*Implemented: `--pq-subspaces M` on `write index` and `write attach`, the
`lakehouse-ann-ivf-pq-v1` Puffin blob (`lakehouse_ann/pq.py`), and
`use_pq` / `pq_rerank` / `pq_rerank_scope` at query time
([querying](querying.md#knobs-searchconfig-passed-as-keyword-arguments)).*

Without codes, candidates are ranked on full float32 vectors fetched from the
data files: 1,536 bytes per vector at 384 dimensions, 3,072 at 768. A PQ code
is `M` bytes per row (`M = dim / 8`: 48 or 96 bytes, 1/32 of the vector).

**Format (IFPQ v1).** We defined our own layout rather than serializing a
cuVS IVF-PQ index, because a community standard needs a stable, documented
layout that CPU-only readers can implement, and because the codes must be
bound to the file's existing IVF clusters. The full byte layout is in the
`lakehouse_ann/pq.py` docstring. In short:

* residual PQ: a row in IFVI cluster `c` is encoded as `x − centroid[c]`, cut
  into `M` subspaces of `dim / M` dimensions, one byte (one of 256 codewords)
  per subspace, one codebook per file shared by all clusters;
* codes are stored in IFVI posting order, so the codes of one cluster are one
  contiguous range;
* the head (32-byte header, codebooks, a CRC per cluster, a head CRC) has a
  size computable from `dim`, `M` and the cluster count, so a reader fetches
  the head and the probed clusters' codes in **one coalesced batch of ranged
  reads**;
* the header carries the IFVI blob's CRC32. Codes that don't match the file's
  current IVF blob are ignored and the search falls back to exact vectors.

The codebooks are trained with cuVS k-means (one per subspace) when `--gpu`
is set, and with NumPy otherwise. Scoring is asymmetric distance computation in
NumPy: one (M, 256) table per probed cluster, then a gather-and-sum per row.

**Search.** A file with codes ranks its probed (and filter-masked) rows on
the codes, then re-scores the best `pq_rerank` rows with exact vectors from the
data file. With `pq_rerank_scope="query"` (`vector_search`), each file returns
its PQ shortlist instead; the driver keeps the best `pq_rerank` rows over **all**
files, and exact vectors are read only for those. Filtered plans use the codes
only when there are more matching candidates than `pq_rerank` and reading their
vectors would cost more than the re-rank.

**Fixed per-file costs.** A query reads each searched file's IVF blob
(centroids + postings: 1.6 MB at 768 dims and 256 clusters) and, with PQ, the
codebooks (256 × dim × 4 bytes: 786 KB at 768 dims). The reader keeps no cache
between queries, so on wide tables these reads are a large share of a PQ
query's bytes.

**Measured** ([benchmarks §9](benchmarks.md#9-pq-codes-in-puffin-laion-clip-embeddings-on-minio)) on 10M LAION image embeddings with
96-byte codes: the codes add 1 GB to a 30.8 GB table, and a query reads
1.1–11× fewer bytes than without them at the same clusters and nprobe.
The re-rank depth caps recall (about 0.69 at 10 rows, 0.98 at 50, 1.0 at
200). On a local MinIO, where the per-file index reads set a floor, that
pays off only at recall ≥ 0.99. Text-to-image queries (CLIP text
embeddings of captions) lose more: at nprobe 16, recall@10 is 0.10–0.23 at
re-rank 100–1,600 against 0.31 without codes
([`pq_laion10m_text.json`](../bench/results/pq_laion10m_text.json)), so
cross-modal search needs wider codes or deeper re-ranks. The PQ build
takes 3–4× as long as the flat GPU build, because each file's 96 codebooks are
trained one k-means at a time.

## 3. Filtered and batched scoring on GPU

*Not implemented; pays for batches of queries.*

The per-file row mask we already build from the predicate and the deleted
positions is a bitset, so filter-during-ranking
([design §3](design.md#3-why-filter-during-ranking)) maps onto cuVS filtered
search. In the cuVS 26.10 Python API, `ivf_flat.search` and `cagra.search`
take `filter=` (a bitset), `brute_force.search` takes `prefilter=`, and
`ivf_pq.search` takes no filter.

Where a GPU helps:

* **batches of queries** against the same files (recommendations, deduplication,
  evaluation runs): read a file's candidates once, score many queries;
* **exact scans of the files left after pruning**, with the Parquet decode
  also on GPU.

For a single interactive query, transfer and kernel-launch overhead likely
outweigh the gain, because object-storage reads dominate. Ground truth for the
benchmarks (exact top-10 of 1,000 queries over 10M × 768 vectors, 35 s on one
GPU) is this workload in miniature.

## 4. CAGRA as an alternative per-file index

*Exploratory.*

A CAGRA graph per data file could be stored as another Puffin blob type. A
file can carry several typed index blobs; an engine uses the ones it
understands and otherwise searches exactly
([other engines](other-engines.md#four-rules-for-correct-results), rule 3).

Concerns:

* graph search touches scattered rows, which works against contiguous reads from
  object storage (the reason rows are cluster-sorted);
* graph indexes degrade under very selective filters;
* a library-specific serialized format is harder to standardize across engines;
* CPU engines would need a conversion path, for example CAGRA to HNSW.

## What stays neutral

The proposal to the Iceberg community covers only the IVF blob layout, Puffin
blob types, how a reader finds a data file's index, and the distance metric.
Nothing in it requires a GPU or a particular library. GPU-built indexes are
ordinary blobs that any engine can search on CPU, the PQ blob is specified
byte for byte and scored with NumPy, and GPU search would be one more
implementation of the same per-file kernel.

## Open questions for the cuVS project

1. A `seed` for `kmeans.fit`, for reproducible index builds.
2. `kmeans.predict` results that don't depend on which rows share the call.
3. A stable, documented serialization for IVF-PQ codebooks and codes, or a way
   to train IVF-PQ on given coarse centroids and export the codebooks, so that
   formats like IFPQ can be built by `ivf_pq.build` directly.
4. A filter argument for `ivf_pq.search` in Python, like `ivf_flat` and `cagra`.
5. Searching a batch of queries across many small indexes in one launch, each
   with its own filter bitset.

## Status and next steps

1. GPU index build (§1): done, measured on the 50M-row rebuild and a cuVS
   Bench sweep on 10M LAION embeddings.
2. PQ codes in Puffin (§2): done, measured in the same cuVS Bench sweep.
   Next: one batched codebook training per file, GPU scoring for batches of
   queries, and an index and codebook cache in the reader.
3. Batched filtered scoring (§3), if batch workloads matter.
4. CAGRA (§4) only after the above, as a comparison point.

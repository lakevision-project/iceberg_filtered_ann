# GPU acceleration with cuVS

[cuVS](https://github.com/rapidsai/cuvs) is NVIDIA's GPU library for vector
search and clustering (k-means, IVF-Flat, IVF-PQ, CAGRA, brute force). This
page describes where it plugs into lakehouse-ann. **§1 (GPU index build) is
implemented and measured** on one 4 × H100 NVL machine with cuVS 26.10
([benchmarks §8](benchmarks.md#8-gpu-index-build-cuvs-50m-rows-on-one-machine)),
including a [cuVS Bench](https://github.com/NVIDIA/cuvs/tree/main/python/cuvs_bench)
build and search Pareto sweep on 10M public LAION embeddings
([§8.1](benchmarks.md#81-build-and-search-pareto-with-cuvs-bench-10m-laion-image-embeddings));
§2–§4 are still proposals.

The short version: the index *format* stays engine- and hardware-neutral
([other engines](other-engines.md)). A GPU-built index is the same IFVI blob a
CPU build writes, so nothing on the read path needs a GPU. cuVS is a fast way
to **build** those indexes, and could **search** them where GPUs are available.

```bash
pip install -e '.[gpu]'            # cuvs-cu13 26.10 + cupy-cuda13x (CUDA 13; see requirements-gpu.txt)
python -m lakehouse_ann.write index  ... --gpu
python -m lakehouse_ann.write attach ... --gpu
```

## Where the time goes

| stage | what happens | where the cost is |
|---|---|---|
| write: embed | text → vectors in a Daft class UDF | already on GPU when available (`embed --gpus`) |
| write: build index | k-means per data file, assign rows, sort rows by cluster | CPU: 32 s of a file's index stage, 485 s for a 250-file, 50M-row rebuild on 40 CPUs. **GPU: 8 s and 180 s**, of which k-means and assignment are 0.2–0.3 s ([benchmarks §8](benchmarks.md#8-gpu-index-build-cuvs-50m-rows-on-one-machine)) |
| query: plan and prune | Iceberg metadata drops files by predicate | small |
| query: probe and fetch | masked posting lists, then candidate vectors from object storage | most of the bytes: ~85% of the 52 MB read for an unfiltered 1M query are candidate vectors |
| query: score | L2 over candidates, per-file top-k, merge | small for one query |

Queries are bandwidth-bound on object storage, and index builds are
compute-bound. §1 targets the second cost; §2–§4 the first.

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

## 2. Compressed codes as a Puffin blob

*Largest query-side win; needs a new blob type.*

Candidates are ranked on full float32 vectors fetched from the data files:
1,536 bytes per vector at 384 dimensions. cuVS IVF-PQ compresses each vector to a
short code (for example 48 bytes). The idea:

1. build PQ codes per data file and store them as an additional Puffin blob
   next to the IVF blob (for example `lakehouse-ann-ivf-pq-v1`);
2. probe and rank candidates on the codes, read from the small Puffin blob;
3. re-rank the best few hundred with exact vectors from Parquet.

Ranking reads would shrink roughly by the compression ratio (up to ~30× for
48-byte codes at 384 dims), on top of pruning and cluster sorting. Because
queries are bandwidth-bound, that is a direct latency win. This is an estimate,
not a measurement.

Puffin makes this clean: a new blob type, no data rewrite, and engines that
don't understand the codes fall back to the IVF blob or an exact scan. For a
community standard, the codebook and code layout would need to be stable and
documented, so that CPU-only readers can score them too.

## 3. Filtered and batched scoring on GPU

*Medium effort; pays for batches of queries.*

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
outweigh the gain, because object-storage reads dominate. Open question: how
to search many small per-file indexes, each with its own bitset, in one call.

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
ordinary blobs that any engine can search on CPU, and GPU search is one more
implementation of the same per-file kernel.

## Open questions for the cuVS project

1. A `seed` for `kmeans.fit`, for reproducible index builds.
2. `kmeans.predict` results that don't depend on which rows share the call.
3. Is there, or could there be, a stable, documented serialization for IVF-PQ
   codebooks and codes that CPU readers could implement?
4. A filter argument for `ivf_pq.search` in Python, like `ivf_flat` and `cagra`;
   and how filtered search holds up at 0.1–1% selectivity.
5. Searching a batch of queries across many small indexes in one launch, each
   with its own filter bitset.

## Status and next steps

1. GPU index build (§1): done, measured on the 50M-row rebuild and a cuVS
   Bench sweep on 10M LAION embeddings.
2. IVF-PQ codes in Puffin (§2): prototyped and dropped for now
   ([#2](https://github.com/lakevision-project/iceberg_filtered_ann/pull/2),
   closed). In the same cuVS Bench sweep with 96-byte codes, the build was
   3–4× slower than the flat GPU build and the search Pareto frontier did not
   improve on local object storage.
3. Batched filtered scoring (§3), if batch workloads matter.
4. CAGRA (§4) only after the above, as a comparison point.

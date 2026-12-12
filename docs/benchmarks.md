# Benchmarks

Nine experiments, from a laptop to a 50M-row table on a Ray cluster, GPU
index builds on one machine (a 50M-row rebuild, and a cuVS Bench sweep on 10M
public LAION embeddings), and the GPU pipeline against the CPU pipeline in
cuVS Bench's latency and throughput modes on the same embeddings. Unless noted:
k = 10, L2 distance, and recall@10 against **exact** search over the same rows and
the same filter. Raw results are in `bench/results/`.

How to read the "baseline" columns:

* §1–§3 compare against **brute force** (exact, reads every vector) and
  **post-filtering** (top-k first, then the filter, which is what an index blind
  to filters gives you).
* §4 and §6 compare the **same table indexed two ways**. The baseline copy was
  written by a separate writer that keeps the original row order and large row
  groups, with its own per-file IVF index in the same footer format. The other
  copy was written by `lakehouse_ann.write` (rows sorted by cluster, small row
  groups, partitioned). Both are searched by the same kernel.
* §5 compares Daft's native and Ray runners on one table.

Datasets in §4–§6 (5M and 50M text rows embedded with
`ibm-granite/granite-embedding-97m-multilingual-r2`, 384 dims) are not public.
§1–§3 are fully reproducible with the scripts in `bench/`. To run §4–§6 on
your own data, see [reproducing](#reproducing-on-your-own-data).

---

## 1. 1M synthetic vectors, local

```bash
python bench/make_data.py --out data --also-scattered
python bench/bench.py                                   # -> bench/results/local_1m.json
python bench/bench.py --data data/indexed_scattered \
    --json bench/results/local_1m_scattered.json        # same index, rows NOT cluster-sorted
```

1M rows × 128 dims, 16 files of 62.5k rows, 250 clusters per file, nprobe = 8,
20 queries. The vectors are a 2000-topic Gaussian mixture. Rows are spread
across files at random, so **no file can be pruned**: the worst case for a
per-file index.

| filter | selectivity | brute recall | **index recall** | post-filter recall (rows returned) | I/O brute | **I/O index** | object-store *model* brute → index |
|---|---|---|---|---|---|---|---|
| none | 100% | 1.00 | **1.00** | 1.00 (10) | 522 MB / 272 req | **52 MB / 187** | 672 → 142 ms |
| tier = p50 | 50% | 1.00 | **1.00** | 0.47 (4.8) | 522 MB / 400 | **52 MB / 319** | 732 → 202 ms |
| tier = p10 | 10% | 1.00 | **1.00** | 0.11 (1.1) | 522 MB / 400 | **51 MB / 359** | 732 → 231 ms |
| tier = p1 | 1% | 1.00 | **0.83** | 0.02 (0.1) | 522 MB / 400 | **93 MB / 730** | 732 → 453 ms |
| tier = p01 | 0.1% | 1.00 | **1.00** (exact plan) | 0.00 (0) | 522 MB / 400 | **26 MB / 1066** | 732 → 536 ms |
| region = r3, correlated with the vector | 5% | 1.00 | **0.40** | 0.00 (0) | 522 MB / 400 | **52 MB / 342** | 732 → 232 ms |
| price < 5 & tier = p10 | 0.5% | 1.00 | **0.91** | 0.02 (0.1) | 531 MB / 528 | **108 MB / 1233** | 801 → 708 ms |

* "I/O index" is **measured**: every read the task made, including footer,
  filter column, index blobs, vectors and projection. "I/O brute" is a lower
  bound from the column-chunk sizes brute force must read.
* The object-store column is a **model, not a measurement**: 30 ms per GET, 64
  concurrent GETs, 1 GB/s per node. On a laptop everything sits in the page
  cache and Daft's Rust brute force takes 50–180 ms, so local wall-clock is not
  where an index wins. Bytes and requests are; §4–§6 measure the real thing.

**Findings**

1. **Filtering during ranking is essential.** Used the usual way (top-k, then
   filter), the same index returns 0.1 rows instead of 10 at 1% selectivity,
   with no error.
2. **10× less I/O** for unfiltered and moderately selective (≥ 10%) filters, at
   recall 1.00.
3. **Sorting rows by cluster is optional, but it drives the I/O saving.** Results
   are correct either way. In the original row order
   (`bench/results/local_1m_scattered.json`), candidates are spread through the
   file and the coalesced reads cover almost the whole column: 534 MB against
   52 MB unfiltered, close to brute force. Pruning doesn't replace it: in §4 both
   copies prune to the same 2 files, and the sorted copy with small row groups
   is still 6.1× faster, because pruning picks the files and the in-file layout
   sets the bytes read inside each one.
4. **Very selective filters (≤ 1%) trade cost against recall.** The planner
   switches to exact scoring when that is cheap (0.1% → recall 1.00), but
   scattered matching rows are expensive to fetch one by one. `filtered_overfetch`
   at 1%: 1× → 0.73, 16× → 0.87, 32× → 0.93 recall for 37 → 92 → 180 MB.
5. **Correlated filters are the hard case (0.40)**, because a mixed file's centroids rank
   clusters poorly for the matching subset. The answer is layout (§2).

## 2. pyiceberg front end: layout, deletes, time travel

`python bench/iceberg_demo.py` (local SQLite catalog, same 1M rows, 10 queries)

`vec.docs` has 16 files in a random layout. `vec.docs_by_region` has 20 files,
one per region, partitioned `identity(region)`.

| filter | table | recall | files searched | read | time |
|---|---|---|---|---|---|
| none | docs | 1.00 | 16 | 52 MB | 62 ms |
| tier = 'p10' | docs | 1.00 | 16 | 52 MB | 58 ms |
| tier = 'p1' | docs | 0.87 | 16 | 92 MB | 82 ms |
| region = 'r3' (correlated) | docs | **0.50** | 16 | 52 MB | 54 ms |
| region = 'r3' (correlated) | docs_by_region | **0.97** | **1** | **1.5 MB** | **6 ms** |
| region = 'r3' and tier = 'p10' | docs | 0.91 | 16 | 87 MB | 97 ms |
| region = 'r3' and tier = 'p10' | docs_by_region | 0.97 | 1 | 1.6 MB | 7 ms |

Partitioning by the filter column fixes the correlated case. Iceberg prunes 19 of 20
files, and in the remaining file the residual is `AlwaysTrue`, so the search is a
plain unfiltered IVF. The demo then deletes rows copy-on-write. The rewritten
file has no index and is scanned exactly, with correct results and the deleted
rows absent. Time travel to the earlier snapshot finds the indexed file again.

## 3. SQL front end

`python bench/sql_demo.py` (same catalog, one query)

| query | table | rows | recall | files searched | plan |
|---|---|---|---|---|---|
| `tier = 'p10'` | docs | 10 | 1.00 | 16 | ivf:filtered |
| `region = 'r3'` (correlated) | docs | 10 | 0.30* | 16 | ivf:filtered |
| `region = 'r3' and tier = 'p10'` | docs | 10 | 0.90 | 16 | ivf:filtered |
| `region = 'r3'` | docs_by_region | 10 | 1.00 | **1** | exact:no-index |
| `region = 'r3'`, first snapshot | docs_by_region | 10 | 1.00 | **1** | ivf |

\* single-query variance; §2's 0.50 is a 10-query mean. A test pins SQL results
to `vector_search()` exactly, so the SQL path adds no recall loss of its own.
Partition pruning works through SQL (19 of 20 files pruned), joins and
aggregations over the ANN result work in the same statement, and `LIMIT 15`
with `k=10` returns a correct 15 because `k` is raised automatically.

## 4. 5M rows on object storage, from a laptop

5,020,000 rows × 384 dims (Granite embeddings), 10 files, partitioned
`identity(category)` over 5 categories, on IBM Cloud Object Storage, behind
an Iceberg REST catalog. The client is a laptop over the internet (about 25–35
MB/s aggregate), with the SQL front end.

* **baseline copy**: original row order, uncompressed embedding,
  122,880-row groups, a 4096-cluster index per file, nprobe = 8;
* **lakehouse-ann copy**: 512 clusters per file, rows sorted by cluster, zstd
  embedding, 512-row groups, nprobe = 32. Same rows and partitions.

| query | baseline | lakehouse-ann | faster | less vector I/O |
|---|---|---|---|---|
| no filter (10 files) | 273 s, 7.7 GB | **44 s, 0.76 GB** | 6.2× | 10.1× |
| `category = 'tech'` (2 files) | 77 s, 1.5 GB | **12.6 s, 190 MB** | 6.1× | 8.1× |
| `+ customer_id < 200` | 79 s, 1.5 GB (exact:filtered) | **32 s, 186 MB** (ivf:filtered) | 2.5× | 8.3× |
| recall@10 (tech, vs exact) | 10/10 | 9/10 | | |

Both sides are bandwidth-bound, so the speedups track the byte reductions. The
one recall miss (exact rank 3) sits in a cluster outside the 32 nearest
centroids. Raising nprobe to 64 (333 MB) doesn't find it either. The
knobs are fewer clusters or a higher nprobe, traded against bytes.

## 5. Native vs Ray runner, 5M rows

The lakehouse-ann copy from §4, queried **inside the cloud region** (in-cluster
access to object storage), nprobe = 32, 3 query vectors × 2 runs, median.
Native means Daft's native runner in one 4-vCPU pod. Ray means 5 workers
× 8 vCPU / 32 GiB on separate Kubernetes nodes, with the head hosting only the
driver.

| query | files | native | Ray | same top-k |
|---|---|---|---|---|
| no filter | 10 | 4.4 s | **2.5 s** (1.8×) | 3/3 |
| `category = 'tech'` | 2 | **1.1 s** | 1.4 s | 3/3 |
| `category = 'tech' AND customer_id < 200` | 2 | 5.2 s | 5.1 s | 3/3 |
| `customer_id < 200` (all files) | 10 | 35.4 s | **8.4 s** (4.2×) | 3/3 |

* Ray helps when a query touches many files. After pruning to 2 files there is
  little to distribute, and scheduling overhead makes it about even.
* Work was spread evenly (33–37 tasks per worker). Each worker returns only its
  file's top-k (`PhysicalScan → TopN` runs on the worker).
* Running next to the data matters as much as the runner: the same unfiltered
  query took 44 s from the laptop (§4) and 4.4 s in-region.
* The scalar rows predate the batched filter read (§6), which would make them faster.

## 6. 50M rows on Ray

50,016,000 rows × 384 dims (Granite), on IBM Cloud Object Storage, in-region,
on the same 5-worker Ray cluster. `bench/ray_bench.py`, nprobe = 32, 3 query
vectors, median. Recall@10 is against exact ground truth over all 50M rows,
computed on the cluster in 223 s.

* **baseline copy**: 250 files of 150–250k rows, **one row group per file**,
  zstd embedding, original row order, 256-cluster index per file,
  unpartitioned (and without column statistics in its manifests, so nothing prunes);
* **lakehouse-ann copy**: re-indexed with `lakehouse_ann.write`: 250 files, 256
  clusters per file, rows sorted by cluster, 512-row groups, zstd,
  partitioned `truncate(200, customer_id)` into 5 bands of 10M rows. The build took
  10.7 minutes on the cluster ([writing](writing.md#scale-reference)).

| query | baseline | lakehouse-ann | faster | recall (both) |
|---|---|---|---|---|
| no filter | 83.1 s (250 files) | **24.9 s** (250 files) | 3.3× | 10/10 |
| band `customer_id ∈ [400, 600)` | 23.6 s (250 files) | **6.0 s** (50 files) | 3.9× | 10/10 |
| band + `customer_id < 450` | 29.4 s (250 files) | **8.2 s** (50 files) | 3.6× | 10/10 |
| `customer_id IN (5 ids)`, 0.5% of rows, all files | 78.1 s | **34.0 s** | 2.3× | 10/10 |

**The filter-column read** (`bench/results/ray_50m_filter_ab.json`). Small row
groups make vector reads cheap but split each filter column into hundreds of
tiny chunks per file. Reading them one row group at a time made filtered
queries slow. That configuration was slower than the baseline for the 0.5%
`IN` query, where the baseline's one-row-group files need a single filter read.
Batching the reads fixed it:

| query | `filter_read="per_rg"` | `"batched"` (default) | faster |
|---|---|---|---|
| band + `customer_id < 450` (50 files) | 19.1 s | **8.2 s** | 2.3× |
| `IN` 5 ids (250 files) | 87.7 s | **34.0 s** | 2.6× |

Recall was 10/10 in every run. The first query after a restart is slower (cold
start), so medians are reported.

**Caveats.** Three query vectors per case is a small sample, and object-storage
latency varies from run to run. Under Ray, per-file I/O counters stay on the
workers, so §5–§6 report time and recall rather than bytes.

## 7. Where the index lives: footer vs Puffin

`python bench/puffin_bench.py` (same 1M rows as §1, 16 files, 250 clusters per
file, nprobe 8, 20 queries). Bytes and requests include every read of the
data file plus, for Puffin, the index-blob reads.

| index | rows rewritten? | `none`: recall / MB / reqs | `tier = 'p10'`: recall / MB / reqs | `tier = 'p1'`: recall / MB / reqs |
|---|---|---|---|---|
| footer, rows sorted | yes | 1.00 / 52 / 187 | 1.00 / 51 / 357 | 0.88 / 93 / 730 |
| **Puffin, rows sorted** | yes | 1.00 / 52 / 187 | 1.00 / 51 / 357 | 0.88 / 93 / 730 |
| footer, original order | yes | 1.00 / 534 / 179 | 1.00 / 535 / 299 | 0.88 / 83 / 1634 |
| Puffin attached, original order, uncompressed | no | 1.00 / 534 / 179 | 1.00 / 535 / 299 | 0.88 / 83 / 1634 |
| Puffin attached, original order, snappy (typical existing table) | no | 1.00 / 603 / 253 | 1.00 / 604 / 380 | 1.00 / 604 / 382 |

* **The index location costs nothing.** Puffin with sorted rows reads exactly
  what the footer layout reads (52 MB, 187 requests unfiltered), and the same
  holds for unsorted files (534 MB either way). The Puffin footers are read once
  per query and cached: 0.2–2 ms for 16 files.
* **Attaching needs no rewrite.** Indexing the 16 existing files in place took
  13 s on a laptop and touched no data file. Results are correct (recall 1.00
  unfiltered).
* **Sorting is still what saves I/O.** Unsorted files read about as much as
  brute force, whichever place holds the index. On the typical existing
  table (snappy-compressed embeddings), vectors come in whole compressed row
  groups, so the planner picks exact scans for filtered queries. That is why
  recall there is 1.00 at 1%.
  Attaching makes a table searchable today; a sorted rewrite
  (`index --from-table`) can follow where I/O matters.

**On object storage, 50M rows.** The local numbers say nothing about latency,
which is where a separate index object could cost. So the 50M lakehouse-ann
table from §6 had its 250 footer indexes copied byte for byte into Puffin
(`attach --copy-footer`: 250 files, 2 Puffin files, **8 s** on the Ray cluster,
with no data rewritten). It was then queried with the index read from the
footer, from Puffin, and from the footer again, to show run-to-run drift.
Same data files, same index bytes. Ray runner, 5 workers, nprobe = 32, 3 query
vectors, median (`bench/results/ray_50m_puffin_ab.json`):

| query | files | footer | **Puffin** | footer (again) |
|---|---|---|---|---|
| no filter | 250 | 23.8 s | **20.2 s** | 21.0 s |
| band `customer_id ∈ [400, 600)` | 50 | 5.3 s | **5.1 s** | 5.6 s |
| band + `customer_id < 450` | 50 | 7.6 s | **7.1 s** | 6.9 s |
| `customer_id IN (5 ids)`, 0.5% | 250 | 31.8 s | **32.6 s** | 32.1 s |

Every Puffin result is within the spread of the two footer runs, so the extra
object read isn't measurable at this scale. The index blob is one ranged read
per file either way, and the two Puffin footers are read once per query on the
driver. Recall@10 was 1.00 in all 36 queries, and footer and Puffin returned
  identical top-k in 12 of 12. The workers had no storage credentials of their own:
the table's FileIO travelled inside each task.

## 8. GPU index build (cuVS), 50M rows on one machine

```bash
python bench/gpu_build_bench.py make    --out /data/staging --files 250
NUMPY_MADVISE_HUGEPAGE=0 numactl -N 0 --preferred=0 \
python bench/gpu_build_bench.py build   --staging '/data/staging/*.parquet' --warehouse /data/wh \
    --cpus 40 --gpus 1 --json bench/results/gpu_build_50m.json
python bench/gpu_build_bench.py quality --file /data/staging/part-0003.parquet \
    --json bench/results/gpu_build_quality.json
```

Synthetic rows shaped like §6: 250 files × 200k rows × 384-dim unit vectors (a
mixture of 20k topics), an 800-byte text column, and `customer_id` in 5 bands.
One machine, local NVMe, a local Ray cluster of 40 CPUs (+ 1 H100 NVL for the
GPU run), one task per file with 2 CPUs, so 20 files at a time. The writer
settings are §6's: 256 clusters, cluster sort, 512-row groups, zstd, Puffin.
The only difference between the two runs is `gpu=True` (`--gpu`).

| | CPU k-means (NumPy) | GPU k-means (cuVS) |
|---|---|---|
| 250-file rebuild, wall time | 485 s | **180 s** (2.7× faster) |
| index stage per file, median | 32 s | 8 s |
| read / upload per file, median | 1 s / 0 s | 1 s / 0 s |
| recall@10 over 50M rows, nprobe 32, 20 queries | 0.965 | 0.98 |

Index quality on one 200k-row file (`quality`: recall@10 inside the file, 200
queries, no I/O):

| k-means | build | nprobe 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|
| CPU, 65,536-row sample (CPU default) | 20.0 s | 0.663 | 0.756 | 0.835 | 0.898 |
| GPU, same 65,536-row sample | 0.20 s | 0.668 | 0.758 | 0.838 | 0.906 |
| GPU, all rows (GPU default) | 0.21 s | 0.759 | 0.817 | 0.884 | 0.919 |

* **cuVS is a drop-in.** On the same training sample it gives the same recall,
  about 100× faster. Training on every row costs the GPU nothing extra and gives
  tighter clusters: GPU nprobe 16 matches CPU nprobe 32, so probes read about
  half the vector bytes for the same recall. That is the GPU default.
* **The GPU part is now small.** k-means plus the assignment takes 0.2–0.3 s per
  file. Most of the remaining 8 s is CPU work the GPU doesn't touch: the cluster
  sort, Parquet encoding and zstd. That's about 2 s for one file alone, and more
  with 20 tasks sharing 40 CPUs and one GPU. Those stages are the next thing to
  speed up.
* **CPU baseline.** On this host one NUMA node's memory was nearly full of page
  cache, and NumPy's default hugepage `madvise` then stalled CPU k-means 10–20×
  in memory compaction. Both runs therefore used `NUMPY_MADVISE_HUGEPAGE=0` and
  NUMA pinning.
* The JSON also records each table's query latency (35 s and 37 s median). Those
  numbers aren't comparable: other GPU jobs ran during the GPU table's queries.
  The two tables share a layout, so they read the same bytes at the same nprobe.

### 8.1 Build and search Pareto with cuVS Bench, 10M LAION image embeddings

```bash
python bench/laion_prep.py laion10m --src /data/laion/l14-10m --out /data/laion/10m
export PYTHONPATH=.:/path/to/cuvs/python/cuvs_bench    # NVIDIA/cuvs @ 8e47c3f, + click matplotlib pandas pyyaml
python bench/cuvs_bench/lakehouse.py prep --data /data/laion/10m --n 50 \
    --dataset-path /data/cuvs_bench --dataset laion-10M-768-image
NUMPY_MADVISE_HUGEPAGE=0 numactl -N 0 --preferred=0 \
python bench/cuvs_bench/lakehouse.py run --backend-config bench/cuvs_bench/backend.example.yaml \
    --dataset laion-10M-768-image --dataset-path /data/cuvs_bench \
    --algorithms lakehouse_ivf_flat_numpy,lakehouse_ivf_flat_cuvs --groups base -k 10 -bs 1 -m latency
python bench/cuvs_bench/lakehouse.py plot --dataset laion-10M-768-image --dataset-path /data/cuvs_bench \
    --output-filepath plots --algorithms lakehouse_ivf_flat_numpy,lakehouse_ivf_flat_cuvs \
    -k 10 -bs 1 --mode throughput --y-scale log --x-start 0.5 --build --search
```

[cuVS Bench](https://github.com/NVIDIA/cuvs/tree/main/python/cuvs_bench) runs
an algorithm's build × search parameter grid from a YAML file, scores each
point against ground truth, keeps the Pareto frontier and draws the plots below.
`bench/cuvs_bench/lakehouse.py` plugs lakehouse-ann into it as a backend, the way
its OpenSearch and Elasticsearch backends plug in, so the sweep, recall, CSV
export and plots are cuVS Bench's own code. The two algorithms
(`bench/cuvs_bench/algos/`) differ only in the k-means engine: the upstream
NumPy build, unchanged, and `--gpu`.

* **Data**: the first 10M LAION-2B-en CLIP ViT-L/14 image embeddings
  ([lance-format/laion2b-en-clip-vit-l14-10m](https://huggingface.co/datasets/lance-format/laion2b-en-clip-vit-l14-10m)),
  768 dims, unit-normalized, 50 files of 200k rows. PLAIN embeddings with IFVR
  byte runs, 512-row groups, Puffin, on a MinIO container on the same machine.
* **Queries**: 50 of the set's published held-out image embeddings
  (image-to-image), exact top-10 computed on the GPU. It agrees with the
  set's published neighbours on 99.9% of them.
* **Sweep**: 128, 256, 512 and 1024 clusters per file; nprobe 1 to 256, but at
  most a quarter of a file's clusters (a search constraint, like cuVS Bench's
  `nprobe <= nlist` for its own IVF indexes), so each point reads about the
  same share of the table across cluster counts.
* **Timing**: one query at a time (batch size 1), so QPS is 1 / mean latency.
  Build time is the whole `write_indexed_table`: read the staged Parquet,
  k-means, cluster sort, Parquet + Puffin, upload; 4 files at a time, one H100,
  NUMA-pinned with `NUMPY_MADVISE_HUGEPAGE=0`. Another tenant's Milvus
  processes were using CPU on the host during the run.

![search Pareto, CPU vs GPU build](../bench/results/cuvs_bench/plots/cpu_vs_gpu/throughput/search-laion-10M-768-image-k10-batch_size1.png)

![build time per recall band, CPU vs GPU build](../bench/results/cuvs_bench/plots/cpu_vs_gpu/throughput/build-laion-10M-768-image-k10-batch_size1.png)

| recall band | CPU build (s) | GPU build (s) | speed-up |
|---|---:|---:|---:|
| 80–90% | 955 | 170 | 5.6× |
| 90–95% | 955 | 136 | 7.0× |
| 95–99% | 1,033 | 205 | 5.1× |
| ≥ 99% | 1,096 | 198 | 5.5× |

The bars of the build plot; raw CSVs and the latency plot are in `bench/results/cuvs_bench/`.

## 9. CPU vs GPU pipeline (cuVS), 10M LAION image embeddings

```bash
# after §8.1 (prep, and both of its builds); same environment
export NUMPY_MADVISE_HUGEPAGE=0
LAKE="numactl -N 0 --preferred=0 python bench/cuvs_bench/lakehouse.py"
PIPELINES=lakehouse_ivf_flat_numpy,lakehouse_ivf_flat_cuvs_gpu_search
RUN="$LAKE run --backend-config bench/cuvs_bench/backend.example.yaml --dataset-path /data/cuvs_bench \
    --algorithms $PIPELINES --groups base -k 10 -bs 1 --build --search"
$RUN --dataset laion-10M-768-image -m latency
$RUN --dataset laion-10M-768-image-throughput -m throughput -t 1:16
PLOT="$LAKE plot --dataset-path /data/cuvs_bench --algorithms $PIPELINES --groups base -k 10 -bs 1 \
    --y-scale log --x-start 0.5 --build --search"
$PLOT --dataset laion-10M-768-image --output-filepath plots/latency_mode/latency --mode latency --time-unit ms
$PLOT --dataset laion-10M-768-image --output-filepath plots/latency_mode/throughput --mode throughput
$PLOT --dataset laion-10M-768-image-throughput --output-filepath plots/throughput_mode/latency --mode latency --time-unit ms
$PLOT --dataset laion-10M-768-image-throughput --output-filepath plots/throughput_mode/throughput --mode throughput
```

Two pipelines, each built and searched end to end over the same build ×
search grid, one query per batch:

* **CPU pipeline** (`lakehouse_ivf_flat_numpy`): §8.1's NumPy k-means build,
  then every query searched by `vector_search`, which reads object storage.
* **GPU pipeline** (`lakehouse_ivf_flat_cuvs_gpu_search`): §8.1's cuVS
  k-means build (it searches the `lakehouse_ivf_flat_cuvs` tables), then the
  table loaded into GPU memory and searched there with
  `lakehouse_ann.gpu_search.GpuIndex` ([cuvs.md §3](cuvs.md#3-search-on-the-gpu)).
  Each data file's stored centroids and clusters become a cuVS IVF-Flat index,
  so on the same table it returns the CPU reader's rows at the same nprobe.
* **Sweep**: §8.1's grid, 128–1024 clusters per file × nprobe 1–256 (at most a
  quarter of the clusters), 30 points per pipeline. The GPU pipeline also
  sweeps `dynamic_batching` (off, on). A GPU search holds the GIL, so threads
  that search at once take turns; with `dynamic_batching`,
  `lakehouse_ann.gpu_search.Batcher` puts the queries that are waiting into one
  batched search instead, as cuVS's C++ dynamic batching does. Each query still
  arrives on its own.
* **Build**: the whole `write_indexed_table` (§8.1); for the GPU pipeline also
  the load into GPU memory, which reads the table's 31 GB from MinIO and builds
  the cuVS indexes: 23–26 s per table (`load_s` in the CSVs).
* **Latency mode** (`-m latency`): one thread, one query at a time; latency is
  the time per query. The CPU pipeline's points are §8.1's run.
* **Throughput mode** (`-m throughput -t 1:16`): 1, 2, 4, 8 and 16 threads each
  send one query at a time; each thread starts at its own query and steps by
  the thread count, and QPS is all queries over the end-to-end time. Every
  thread count is a point, so the frontiers keep the best one. The loop is
  that of cuVS Bench's C++ benchmark (`_run` in `bench/cuvs_bench/lakehouse.py`).
  The results go to a second cuVS Bench dataset name because result files
  aren't named by mode.
* **Queries and timing**: §8.1's 50 queries. As in cuVS Bench, a 1 s warm-up,
  then a run of at least 0.5 s; here every run also answers each query at least
  once, so recall covers all 50. One H100 NVL with cudaMallocAsync as the device
  memory resource ([cuvs.md §3](cuvs.md#3-search-on-the-gpu)), NUMA-pinned with
  `NUMPY_MADVISE_HUGEPAGE=0`.

### 9.1 Latency mode

![latency mode: build time per recall band, CPU vs GPU pipeline](../bench/results/cuvs_bench/plots/pipelines/latency_mode/latency/build-laion-10M-768-image-k10-batch_size1.png)

| recall band | CPU build (s) | GPU build + load (s) | speed-up |
|---|---:|---:|---:|
| 80–90% | 955 | - | - |
| 90–95% | 955 | 160 | 6.0× |
| 95–99% | 1,033 | 160 | 6.5× |
| ≥ 99% | 1,096 | 254 | 4.3× |

![latency mode: latency, CPU vs GPU pipeline](../bench/results/cuvs_bench/plots/pipelines/latency_mode/latency/search-laion-10M-768-image-k10-batch_size1.png)

| recall band | CPU pipeline (ms) | GPU pipeline (ms) | speed-up |
|---|---:|---:|---:|
| 80–90% | 701 | - | - |
| 90–95% | 783 | 5.4 | 146× |
| 95–99% | 1,034 | 5.4 | 192× |
| ≥ 99% | 3,741 | 5.6 | 662× |

![latency mode: throughput, CPU vs GPU pipeline](../bench/results/cuvs_bench/plots/pipelines/latency_mode/throughput/search-laion-10M-768-image-k10-batch_size1.png)

| recall band | CPU pipeline (QPS) | GPU pipeline (QPS) | speed-up |
|---|---:|---:|---:|
| 80–90% | 1.43 | - | - |
| 90–95% | 1.28 | 186 | 146× |
| 95–99% | 0.99 | 185 | 188× |
| ≥ 99% | 0.36 | 177 | 492× |

### 9.2 Throughput mode

![throughput mode: build time per recall band, CPU vs GPU pipeline](../bench/results/cuvs_bench/plots/pipelines/throughput_mode/throughput/build-laion-10M-768-image-throughput-k10-batch_size1.png)

| recall band | CPU build (s) | GPU build + load (s) | speed-up |
|---|---:|---:|---:|
| 80–90% | 955 | 229 | 4.2× |
| 90–95% | 718 | - | - |
| 95–99% | 955 | 247 | 3.9× |
| ≥ 99% | 837 | 223 | 3.7× |

![throughput mode: latency, CPU vs GPU pipeline](../bench/results/cuvs_bench/plots/pipelines/throughput_mode/latency/search-laion-10M-768-image-throughput-k10-batch_size1.png)

| recall band | CPU pipeline (ms) | GPU pipeline (ms) | speed-up |
|---|---:|---:|---:|
| 80–90% | 687 | - | - |
| 90–95% | 773 | - | - |
| 95–99% | 996 | 5.5 | 181× |
| ≥ 99% | 3,579 | 5.7 | 623× |

![throughput mode: throughput, CPU vs GPU pipeline](../bench/results/cuvs_bench/plots/pipelines/throughput_mode/throughput/search-laion-10M-768-image-throughput-k10-batch_size1.png)

| recall band | CPU pipeline (QPS) | GPU pipeline (QPS) | speed-up |
|---|---:|---:|---:|
| 80–90% | 1.75 | 754 | 432× |
| 90–95% | 1.49 | - | - |
| 95–99% | 1.07 | 738 | 687× |
| ≥ 99% | 0.36 | 613 | 1,693× |

The tables and the build plots' bars average each plot's Pareto-frontier
points in each recall band; a dash or a missing bar is a band with no frontier
point. In throughput mode, the GPU pipeline's QPS frontier is all 16 threads
with `dynamic_batching`: without it, threads take turns and QPS falls from
about 170 at one thread to 33–77 at 2–16 threads. Raw CSVs and `results.md`
are in `bench/results/cuvs_bench/`.

---

## Reproducing on your own data

1. Build an indexed table: `python -m lakehouse_ann.write embed …` then `… index …`
   ([writing](writing.md)). To compare layouts, write the same rows twice, once
   with your current writer and once with `lakehouse_ann.write`.
2. Embed a few query vectors with the same model and save them as `.npy`.
3. Run the benchmark against any pyiceberg catalog, with exact ground truth:

```bash
python bench/ray_bench.py --catalog prod --table vec.docs_new --table vec.docs_old \
    --queries queries.npy --gt --gt-cache gt.json \
    --where "band=customer_id >= 400 AND customer_id < 600" \
    --where "rare=customer_id IN (7, 207, 407, 607, 807)" \
    --runner ray                      # or native, or both (compares top-k across runners)
python bench/ray_bench.py ... --filter-reads per_rg batched     # the §6 A/B
```

A Ray cluster on Kubernetes: [deploy/kubernetes](../deploy/kubernetes/README.md).

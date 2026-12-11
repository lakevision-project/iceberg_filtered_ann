# laion-10M-768-image: lakehouse-ann on cuVS Bench

k=10, batch size 1, 50 published held-out LAION image queries (image-to-image), PLAIN + IFVR tables on MinIO at 127.0.0.1:9000, NVIDIA/cuvs cuvs_bench @ 8e47c3f

## Builds

| index | build s | files | rows | index MB | PQ MB | data GB |
|---|---:|---:|---:|---:|---:|---:|
| lakehouse_ivf_flat_cuvs.n_clusters128.layoutplain | 204 | 50 | 10,000,000 | 60 | 0 | 30.8 |
| lakehouse_ivf_flat_cuvs.n_clusters256.layoutplain | 205 | 50 | 10,000,000 | 80 | 0 | 30.8 |
| lakehouse_ivf_flat_cuvs.n_clusters512.layoutplain | 136 | 50 | 10,000,000 | 120 | 0 | 30.8 |
| lakehouse_ivf_flat_cuvs.n_clusters1024.layoutplain | 240 | 50 | 10,000,000 | 198 | 0 | 30.8 |
| lakehouse_ivf_flat_numpy.n_clusters128.layoutplain | 481 | 50 | 10,000,000 | 60 | 0 | 30.8 |
| lakehouse_ivf_flat_numpy.n_clusters256.layoutplain | 718 | 50 | 10,000,000 | 80 | 0 | 30.8 |
| lakehouse_ivf_flat_numpy.n_clusters512.layoutplain | 1191 | 50 | 10,000,000 | 120 | 0 | 30.8 |
| lakehouse_ivf_flat_numpy.n_clusters1024.layoutplain | 2135 | 50 | 10,000,000 | 198 | 0 | 30.8 |

## Build seconds by cluster count

| n_clusters | lakehouse_ivf_flat_cuvs | lakehouse_ivf_flat_numpy |
|---:|---:|---:|
| 128 | 204 | 481 |
| 256 | 205 | 718 |
| 512 | 136 | 1191 |
| 1024 | 240 | 2135 |

NumPy / cuVS build time: 2.4x at 128, 3.5x at 256, 8.8x at 512, 8.9x at 1024.

## Search points

| algorithm | n_clusters | nprobe | recall@10 | QPS | p50 ms | MB/query | requests/query |
|---|---:|---:|---:|---:|---:|---:|---:|
| lakehouse_ivf_flat_cuvs | 128 | 1 | 0.768 | 1.186 | 778 | 357 | 150 |
| lakehouse_ivf_flat_cuvs | 128 | 2 | 0.906 | 0.873 | 1125 | 650 | 199 |
| lakehouse_ivf_flat_cuvs | 128 | 4 | 0.970 | 0.696 | 1415 | 1238 | 296 |
| lakehouse_ivf_flat_cuvs | 128 | 8 | 0.990 | 0.397 | 2513 | 2409 | 479 |
| lakehouse_ivf_flat_cuvs | 128 | 16 | 0.996 | 0.197 | 5164 | 4683 | 806 |
| lakehouse_ivf_flat_cuvs | 128 | 32 | 1.000 | 0.105 | 9699 | 9096 | 1304 |
| lakehouse_ivf_flat_cuvs | 256 | 1 | 0.728 | 1.679 | 578 | 235 | 150 |
| lakehouse_ivf_flat_cuvs | 256 | 2 | 0.876 | 1.414 | 680 | 389 | 200 |
| lakehouse_ivf_flat_cuvs | 256 | 4 | 0.956 | 1.303 | 772 | 694 | 298 |
| lakehouse_ivf_flat_cuvs | 256 | 8 | 0.984 | 1.125 | 880 | 1287 | 489 |
| lakehouse_ivf_flat_cuvs | 256 | 16 | 0.992 | 0.551 | 1804 | 2477 | 850 |
| lakehouse_ivf_flat_cuvs | 256 | 32 | 0.996 | 0.233 | 4353 | 4798 | 1491 |
| lakehouse_ivf_flat_cuvs | 256 | 64 | 1.000 | 0.125 | 7968 | 9236 | 2450 |
| lakehouse_ivf_flat_cuvs | 512 | 1 | 0.692 | 1.758 | 568 | 200 | 150 |
| lakehouse_ivf_flat_cuvs | 512 | 2 | 0.852 | 1.495 | 673 | 280 | 200 |
| lakehouse_ivf_flat_cuvs | 512 | 4 | 0.926 | 1.307 | 769 | 437 | 299 |
| lakehouse_ivf_flat_cuvs | 512 | 8 | 0.964 | 1.115 | 910 | 748 | 493 |
| lakehouse_ivf_flat_cuvs | 512 | 16 | 0.984 | 0.832 | 1199 | 1362 | 868 |
| lakehouse_ivf_flat_cuvs | 512 | 32 | 0.994 | 0.447 | 2225 | 2590 | 1563 |
| lakehouse_ivf_flat_cuvs | 512 | 64 | 0.996 | 0.201 | 5029 | 5031 | 2726 |
| lakehouse_ivf_flat_cuvs | 512 | 128 | 0.998 | 0.121 | 8333 | 9790 | 4266 |
| lakehouse_ivf_flat_cuvs | 1024 | 1 | 0.590 | 1.762 | 568 | 240 | 150 |
| lakehouse_ivf_flat_cuvs | 1024 | 2 | 0.756 | 1.385 | 679 | 281 | 200 |
| lakehouse_ivf_flat_cuvs | 1024 | 4 | 0.888 | 1.222 | 779 | 362 | 299 |
| lakehouse_ivf_flat_cuvs | 1024 | 8 | 0.942 | 0.992 | 941 | 524 | 493 |
| lakehouse_ivf_flat_cuvs | 1024 | 16 | 0.970 | 0.797 | 1227 | 846 | 872 |
| lakehouse_ivf_flat_cuvs | 1024 | 32 | 0.982 | 0.519 | 1822 | 1503 | 1588 |
| lakehouse_ivf_flat_cuvs | 1024 | 64 | 0.994 | 0.293 | 3193 | 2857 | 2853 |
| lakehouse_ivf_flat_cuvs | 1024 | 128 | 0.998 | 0.152 | 6365 | 5663 | 4757 |
| lakehouse_ivf_flat_cuvs | 1024 | 256 | 1.000 | 0.101 | 9929 | 11533 | 6462 |
| lakehouse_ivf_flat_numpy | 128 | 1 | 0.734 | 1.251 | 739 | 350 | 150 |
| lakehouse_ivf_flat_numpy | 128 | 2 | 0.872 | 0.902 | 1039 | 640 | 199 |
| lakehouse_ivf_flat_numpy | 128 | 4 | 0.948 | 0.723 | 1350 | 1212 | 296 |
| lakehouse_ivf_flat_numpy | 128 | 8 | 0.986 | 0.414 | 2415 | 2347 | 478 |
| lakehouse_ivf_flat_numpy | 128 | 16 | 0.998 | 0.193 | 5242 | 4568 | 806 |
| lakehouse_ivf_flat_numpy | 128 | 32 | 1.000 | 0.103 | 9877 | 8848 | 1309 |
| lakehouse_ivf_flat_numpy | 256 | 1 | 0.730 | 1.655 | 598 | 232 | 150 |
| lakehouse_ivf_flat_numpy | 256 | 2 | 0.876 | 1.386 | 713 | 381 | 200 |
| lakehouse_ivf_flat_numpy | 256 | 4 | 0.942 | 1.252 | 800 | 672 | 297 |
| lakehouse_ivf_flat_numpy | 256 | 8 | 0.980 | 1.046 | 930 | 1241 | 488 |
| lakehouse_ivf_flat_numpy | 256 | 16 | 0.994 | 0.507 | 1977 | 2380 | 850 |
| lakehouse_ivf_flat_numpy | 256 | 32 | 0.998 | 0.228 | 4454 | 4603 | 1495 |
| lakehouse_ivf_flat_numpy | 256 | 64 | 1.000 | 0.125 | 8071 | 8886 | 2455 |
| lakehouse_ivf_flat_numpy | 512 | 1 | 0.632 | 1.745 | 572 | 201 | 150 |
| lakehouse_ivf_flat_numpy | 512 | 2 | 0.808 | 1.469 | 680 | 280 | 200 |
| lakehouse_ivf_flat_numpy | 512 | 4 | 0.910 | 1.303 | 769 | 434 | 298 |
| lakehouse_ivf_flat_numpy | 512 | 8 | 0.962 | 1.110 | 903 | 739 | 492 |
| lakehouse_ivf_flat_numpy | 512 | 16 | 0.986 | 0.803 | 1247 | 1339 | 866 |
| lakehouse_ivf_flat_numpy | 512 | 32 | 0.996 | 0.395 | 2534 | 2543 | 1558 |
| lakehouse_ivf_flat_numpy | 512 | 64 | 0.998 | 0.204 | 4950 | 4936 | 2731 |
| lakehouse_ivf_flat_numpy | 512 | 128 | 1.000 | 0.122 | 8321 | 9657 | 4255 |
| lakehouse_ivf_flat_numpy | 1024 | 1 | 0.600 | 1.737 | 574 | 244 | 150 |
| lakehouse_ivf_flat_numpy | 1024 | 2 | 0.768 | 1.479 | 676 | 288 | 200 |
| lakehouse_ivf_flat_numpy | 1024 | 4 | 0.862 | 1.275 | 784 | 373 | 298 |
| lakehouse_ivf_flat_numpy | 1024 | 8 | 0.950 | 1.088 | 924 | 539 | 492 |
| lakehouse_ivf_flat_numpy | 1024 | 16 | 0.980 | 0.830 | 1217 | 873 | 871 |
| lakehouse_ivf_flat_numpy | 1024 | 32 | 0.990 | 0.547 | 1827 | 1555 | 1577 |
| lakehouse_ivf_flat_numpy | 1024 | 64 | 0.996 | 0.279 | 3590 | 2950 | 2826 |
| lakehouse_ivf_flat_numpy | 1024 | 128 | 0.998 | 0.162 | 6205 | 5865 | 4687 |
| lakehouse_ivf_flat_numpy | 1024 | 256 | 1.000 | 0.103 | 9764 | 11911 | 6286 |

## Best QPS at a recall of at least

| algorithm | 0.80 | 0.90 | 0.95 | 0.99 |
|---|---:|---:|---:|---:|
| lakehouse_ivf_flat_cuvs | 1.495 (n_clusters 512, nprobe 2) | 1.307 (n_clusters 512, nprobe 4) | 1.303 (n_clusters 256, nprobe 4) | 0.551 (n_clusters 256, nprobe 16) |
| lakehouse_ivf_flat_numpy | 1.469 (n_clusters 512, nprobe 2) | 1.303 (n_clusters 512, nprobe 4) | 1.110 (n_clusters 512, nprobe 8) | 0.547 (n_clusters 1024, nprobe 32) |

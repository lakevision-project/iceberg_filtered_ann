# laion-10M-768-image: lakehouse-ann on cuVS Bench

k=10, batch size 1, 50 published held-out LAION image queries (image-to-image), PLAIN + IFVR tables on MinIO at 127.0.0.1:9000, NVIDIA/cuvs cuvs_bench @ 8e47c3f

## Builds

| index | build s | files | rows | index MB | data GB |
|---|---:|---:|---:|---:|---:|
| lakehouse_ivf_flat_cuvs.n_clusters128.layoutplain | 204 | 50 | 10,000,000 | 60 | 30.8 |
| lakehouse_ivf_flat_cuvs.n_clusters256.layoutplain | 205 | 50 | 10,000,000 | 80 | 30.8 |
| lakehouse_ivf_flat_cuvs.n_clusters512.layoutplain | 136 | 50 | 10,000,000 | 120 | 30.8 |
| lakehouse_ivf_flat_cuvs.n_clusters1024.layoutplain | 240 | 50 | 10,000,000 | 198 | 30.8 |
| lakehouse_ivf_flat_cuvs_gpu_search.n_clusters128.layoutplain | 229 | 50 | 10,000,000 | 60 | 30.8 |
| lakehouse_ivf_flat_cuvs_gpu_search.n_clusters256.layoutplain | 229 | 50 | 10,000,000 | 80 | 30.8 |
| lakehouse_ivf_flat_cuvs_gpu_search.n_clusters512.layoutplain | 160 | 50 | 10,000,000 | 120 | 30.8 |
| lakehouse_ivf_flat_cuvs_gpu_search.n_clusters1024.layoutplain | 266 | 50 | 10,000,000 | 198 | 30.8 |
| lakehouse_ivf_flat_numpy.n_clusters128.layoutplain | 481 | 50 | 10,000,000 | 60 | 30.8 |
| lakehouse_ivf_flat_numpy.n_clusters256.layoutplain | 718 | 50 | 10,000,000 | 80 | 30.8 |
| lakehouse_ivf_flat_numpy.n_clusters512.layoutplain | 1191 | 50 | 10,000,000 | 120 | 30.8 |
| lakehouse_ivf_flat_numpy.n_clusters1024.layoutplain | 2135 | 50 | 10,000,000 | 198 | 30.8 |

## Search points

| algorithm | n_clusters | nprobe | threads | dynamic_batching | recall@10 | QPS | latency ms | MB/query | requests/query | GPU load s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| lakehouse_ivf_flat_cuvs | 128 | 1 | 1 |  | 0.768 | 1.186 | 843.3 | 357 | 150 | - |
| lakehouse_ivf_flat_cuvs | 128 | 2 | 1 |  | 0.906 | 0.873 | 1145.2 | 650 | 199 | - |
| lakehouse_ivf_flat_cuvs | 128 | 4 | 1 |  | 0.970 | 0.696 | 1437.3 | 1238 | 296 | - |
| lakehouse_ivf_flat_cuvs | 128 | 8 | 1 |  | 0.990 | 0.397 | 2522.0 | 2409 | 479 | - |
| lakehouse_ivf_flat_cuvs | 128 | 16 | 1 |  | 0.996 | 0.197 | 5071.4 | 4683 | 806 | - |
| lakehouse_ivf_flat_cuvs | 128 | 32 | 1 |  | 1.000 | 0.105 | 9534.9 | 9096 | 1304 | - |
| lakehouse_ivf_flat_cuvs | 256 | 1 | 1 |  | 0.728 | 1.679 | 595.5 | 235 | 150 | - |
| lakehouse_ivf_flat_cuvs | 256 | 2 | 1 |  | 0.876 | 1.414 | 707.0 | 389 | 200 | - |
| lakehouse_ivf_flat_cuvs | 256 | 4 | 1 |  | 0.956 | 1.303 | 767.4 | 694 | 298 | - |
| lakehouse_ivf_flat_cuvs | 256 | 8 | 1 |  | 0.984 | 1.125 | 888.9 | 1287 | 489 | - |
| lakehouse_ivf_flat_cuvs | 256 | 16 | 1 |  | 0.992 | 0.551 | 1814.8 | 2477 | 850 | - |
| lakehouse_ivf_flat_cuvs | 256 | 32 | 1 |  | 0.996 | 0.233 | 4287.3 | 4798 | 1491 | - |
| lakehouse_ivf_flat_cuvs | 256 | 64 | 1 |  | 1.000 | 0.125 | 7991.9 | 9236 | 2450 | - |
| lakehouse_ivf_flat_cuvs | 512 | 1 | 1 |  | 0.692 | 1.758 | 568.9 | 200 | 150 | - |
| lakehouse_ivf_flat_cuvs | 512 | 2 | 1 |  | 0.852 | 1.495 | 668.8 | 280 | 200 | - |
| lakehouse_ivf_flat_cuvs | 512 | 4 | 1 |  | 0.926 | 1.307 | 765.1 | 437 | 299 | - |
| lakehouse_ivf_flat_cuvs | 512 | 8 | 1 |  | 0.964 | 1.115 | 896.5 | 748 | 493 | - |
| lakehouse_ivf_flat_cuvs | 512 | 16 | 1 |  | 0.984 | 0.832 | 1201.4 | 1362 | 868 | - |
| lakehouse_ivf_flat_cuvs | 512 | 32 | 1 |  | 0.994 | 0.447 | 2236.8 | 2590 | 1563 | - |
| lakehouse_ivf_flat_cuvs | 512 | 64 | 1 |  | 0.996 | 0.201 | 4978.4 | 5031 | 2726 | - |
| lakehouse_ivf_flat_cuvs | 512 | 128 | 1 |  | 0.998 | 0.121 | 8292.2 | 9790 | 4266 | - |
| lakehouse_ivf_flat_cuvs | 1024 | 1 | 1 |  | 0.590 | 1.762 | 567.6 | 240 | 150 | - |
| lakehouse_ivf_flat_cuvs | 1024 | 2 | 1 |  | 0.756 | 1.385 | 722.1 | 281 | 200 | - |
| lakehouse_ivf_flat_cuvs | 1024 | 4 | 1 |  | 0.888 | 1.222 | 818.0 | 362 | 299 | - |
| lakehouse_ivf_flat_cuvs | 1024 | 8 | 1 |  | 0.942 | 0.992 | 1008.0 | 524 | 493 | - |
| lakehouse_ivf_flat_cuvs | 1024 | 16 | 1 |  | 0.970 | 0.797 | 1255.3 | 846 | 872 | - |
| lakehouse_ivf_flat_cuvs | 1024 | 32 | 1 |  | 0.982 | 0.519 | 1926.8 | 1503 | 1588 | - |
| lakehouse_ivf_flat_cuvs | 1024 | 64 | 1 |  | 0.994 | 0.293 | 3407.7 | 2857 | 2853 | - |
| lakehouse_ivf_flat_cuvs | 1024 | 128 | 1 |  | 0.998 | 0.152 | 6569.8 | 5663 | 4757 | - |
| lakehouse_ivf_flat_cuvs | 1024 | 256 | 1 |  | 1.000 | 0.101 | 9945.3 | 11533 | 6462 | - |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 1 | 1 | no | 0.768 | 185.793 | 5.4 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 1 | 1 | yes | 0.768 | 166.559 | 6.0 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 2 | 1 | no | 0.906 | 165.717 | 6.0 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 2 | 1 | yes | 0.906 | 150.786 | 6.6 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 4 | 1 | no | 0.970 | 155.891 | 6.4 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 4 | 1 | yes | 0.970 | 143.230 | 7.0 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 8 | 1 | no | 0.990 | 146.473 | 6.8 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 8 | 1 | yes | 0.990 | 115.056 | 8.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 16 | 1 | no | 0.996 | 128.604 | 7.8 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 16 | 1 | yes | 0.996 | 124.790 | 8.0 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 32 | 1 | no | 1.000 | 123.398 | 8.1 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 32 | 1 | yes | 1.000 | 114.731 | 8.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 1 | 1 | no | 0.728 | 211.603 | 4.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 1 | 1 | yes | 0.728 | 186.633 | 5.4 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 2 | 1 | no | 0.876 | 184.303 | 5.4 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 2 | 1 | yes | 0.876 | 164.642 | 6.1 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 4 | 1 | no | 0.956 | 180.948 | 5.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 4 | 1 | yes | 0.956 | 165.395 | 6.0 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 8 | 1 | no | 0.984 | 168.169 | 5.9 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 8 | 1 | yes | 0.984 | 161.974 | 6.2 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 16 | 1 | no | 0.992 | 180.179 | 5.6 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 16 | 1 | yes | 0.992 | 161.421 | 6.2 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 32 | 1 | no | 0.996 | 176.244 | 5.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 32 | 1 | yes | 0.996 | 161.774 | 6.2 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 64 | 1 | no | 1.000 | 169.084 | 5.9 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 64 | 1 | yes | 1.000 | 152.637 | 6.6 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 1 | 1 | no | 0.692 | 212.411 | 4.7 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 1 | 1 | yes | 0.692 | 173.303 | 5.8 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 2 | 1 | no | 0.852 | 183.115 | 5.5 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 2 | 1 | yes | 0.852 | 166.740 | 6.0 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 4 | 1 | no | 0.926 | 186.131 | 5.4 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 4 | 1 | yes | 0.926 | 166.401 | 6.0 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 8 | 1 | no | 0.964 | 184.763 | 5.4 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 8 | 1 | yes | 0.964 | 167.790 | 6.0 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 16 | 1 | no | 0.984 | 185.213 | 5.4 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 16 | 1 | yes | 0.984 | 163.246 | 6.1 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 32 | 1 | no | 0.994 | 150.928 | 6.6 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 32 | 1 | yes | 0.994 | 163.641 | 6.1 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 64 | 1 | no | 0.996 | 176.161 | 5.7 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 64 | 1 | yes | 0.996 | 154.944 | 6.5 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 128 | 1 | no | 0.998 | 172.407 | 5.8 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 128 | 1 | yes | 0.998 | 154.266 | 6.5 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 1 | 1 | no | 0.590 | 204.696 | 4.9 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 1 | 1 | yes | 0.590 | 180.635 | 5.5 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 2 | 1 | no | 0.756 | 177.685 | 5.6 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 2 | 1 | yes | 0.756 | 151.771 | 6.6 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 4 | 1 | no | 0.888 | 178.627 | 5.6 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 4 | 1 | yes | 0.888 | 152.788 | 6.5 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 8 | 1 | no | 0.942 | 162.529 | 6.2 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 8 | 1 | yes | 0.942 | 156.196 | 6.4 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 16 | 1 | no | 0.970 | 180.377 | 5.5 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 16 | 1 | yes | 0.970 | 163.222 | 6.1 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 32 | 1 | no | 0.982 | 177.482 | 5.6 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 32 | 1 | yes | 0.982 | 156.877 | 6.4 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 64 | 1 | no | 0.994 | 165.916 | 6.0 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 64 | 1 | yes | 0.994 | 160.733 | 6.2 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 128 | 1 | no | 0.998 | 177.562 | 5.6 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 128 | 1 | yes | 0.998 | 154.598 | 6.5 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 256 | 1 | no | 1.000 | 173.596 | 5.8 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 256 | 1 | yes | 1.000 | 162.595 | 6.2 | - | - | 25 |
| lakehouse_ivf_flat_numpy | 128 | 1 | 1 |  | 0.734 | 1.251 | 799.5 | 350 | 150 | - |
| lakehouse_ivf_flat_numpy | 128 | 2 | 1 |  | 0.872 | 0.902 | 1108.8 | 640 | 199 | - |
| lakehouse_ivf_flat_numpy | 128 | 4 | 1 |  | 0.948 | 0.723 | 1382.3 | 1212 | 296 | - |
| lakehouse_ivf_flat_numpy | 128 | 8 | 1 |  | 0.986 | 0.414 | 2413.5 | 2347 | 478 | - |
| lakehouse_ivf_flat_numpy | 128 | 16 | 1 |  | 0.998 | 0.193 | 5187.7 | 4568 | 806 | - |
| lakehouse_ivf_flat_numpy | 128 | 32 | 1 |  | 1.000 | 0.103 | 9674.5 | 8848 | 1309 | - |
| lakehouse_ivf_flat_numpy | 256 | 1 | 1 |  | 0.730 | 1.655 | 604.4 | 232 | 150 | - |
| lakehouse_ivf_flat_numpy | 256 | 2 | 1 |  | 0.876 | 1.386 | 721.4 | 381 | 200 | - |
| lakehouse_ivf_flat_numpy | 256 | 4 | 1 |  | 0.942 | 1.252 | 798.8 | 672 | 297 | - |
| lakehouse_ivf_flat_numpy | 256 | 8 | 1 |  | 0.980 | 1.046 | 955.8 | 1241 | 488 | - |
| lakehouse_ivf_flat_numpy | 256 | 16 | 1 |  | 0.994 | 0.507 | 1972.9 | 2380 | 850 | - |
| lakehouse_ivf_flat_numpy | 256 | 32 | 1 |  | 0.998 | 0.228 | 4394.4 | 4603 | 1495 | - |
| lakehouse_ivf_flat_numpy | 256 | 64 | 1 |  | 1.000 | 0.125 | 7975.3 | 8886 | 2455 | - |
| lakehouse_ivf_flat_numpy | 512 | 1 | 1 |  | 0.632 | 1.745 | 573.0 | 201 | 150 | - |
| lakehouse_ivf_flat_numpy | 512 | 2 | 1 |  | 0.808 | 1.469 | 681.0 | 280 | 200 | - |
| lakehouse_ivf_flat_numpy | 512 | 4 | 1 |  | 0.910 | 1.303 | 767.7 | 434 | 298 | - |
| lakehouse_ivf_flat_numpy | 512 | 8 | 1 |  | 0.962 | 1.110 | 901.3 | 739 | 492 | - |
| lakehouse_ivf_flat_numpy | 512 | 16 | 1 |  | 0.986 | 0.803 | 1245.7 | 1339 | 866 | - |
| lakehouse_ivf_flat_numpy | 512 | 32 | 1 |  | 0.996 | 0.395 | 2532.6 | 2543 | 1558 | - |
| lakehouse_ivf_flat_numpy | 512 | 64 | 1 |  | 0.998 | 0.204 | 4902.7 | 4936 | 2731 | - |
| lakehouse_ivf_flat_numpy | 512 | 128 | 1 |  | 1.000 | 0.122 | 8173.5 | 9657 | 4255 | - |
| lakehouse_ivf_flat_numpy | 1024 | 1 | 1 |  | 0.600 | 1.737 | 575.7 | 244 | 150 | - |
| lakehouse_ivf_flat_numpy | 1024 | 2 | 1 |  | 0.768 | 1.479 | 676.2 | 288 | 200 | - |
| lakehouse_ivf_flat_numpy | 1024 | 4 | 1 |  | 0.862 | 1.275 | 784.1 | 373 | 298 | - |
| lakehouse_ivf_flat_numpy | 1024 | 8 | 1 |  | 0.950 | 1.088 | 918.7 | 539 | 492 | - |
| lakehouse_ivf_flat_numpy | 1024 | 16 | 1 |  | 0.980 | 0.830 | 1204.5 | 873 | 871 | - |
| lakehouse_ivf_flat_numpy | 1024 | 32 | 1 |  | 0.990 | 0.547 | 1828.7 | 1555 | 1577 | - |
| lakehouse_ivf_flat_numpy | 1024 | 64 | 1 |  | 0.996 | 0.279 | 3582.3 | 2950 | 2826 | - |
| lakehouse_ivf_flat_numpy | 1024 | 128 | 1 |  | 0.998 | 0.162 | 6185.3 | 5865 | 4687 | - |
| lakehouse_ivf_flat_numpy | 1024 | 256 | 1 |  | 1.000 | 0.103 | 9704.0 | 11911 | 6286 | - |

## Average build time within recall range (s)

| recall | lakehouse_ivf_flat_cuvs | lakehouse_ivf_flat_cuvs_gpu_search | lakehouse_ivf_flat_numpy |
|---|---:|---:|---:|
| 80–90% | 170 | - | 955 |
| 90–95% | 136 | 160 | 955 |
| 95–99% | 205 | 160 | 1033 |
| ≥ 99% | 198 | 254 | 1096 |

## Average QPS within recall range (throughput plot)

| recall | lakehouse_ivf_flat_cuvs | lakehouse_ivf_flat_cuvs_gpu_search | lakehouse_ivf_flat_numpy |
|---|---:|---:|---:|
| 80–90% | 1.5 | - | 1.4 |
| 90–95% | 1.3 | 186.1 | 1.3 |
| 95–99% | 1.2 | 185.2 | 1.0 |
| ≥ 99% | 0.3 | 177.1 | 0.4 |

## Average latency within recall range, ms (latency plot)

| recall | lakehouse_ivf_flat_cuvs | lakehouse_ivf_flat_cuvs_gpu_search | lakehouse_ivf_flat_numpy |
|---|---:|---:|---:|
| 80–90% | 687.9 | - | 701.2 |
| 90–95% | 765.1 | 5.4 | 783.2 |
| 95–99% | 828.2 | 5.4 | 1034.3 |
| ≥ 99% | 4580.1 | 5.6 | 3740.8 |

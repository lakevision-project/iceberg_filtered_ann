# laion-10M-768-image-throughput: lakehouse-ann on cuVS Bench

k=10, batch size 1, 50 published held-out LAION image queries (image-to-image), PLAIN + IFVR tables on MinIO at 127.0.0.1:9000, NVIDIA/cuvs cuvs_bench @ 8e47c3f

## Builds

| index | build s | files | rows | index MB | data GB |
|---|---:|---:|---:|---:|---:|
| lakehouse_ivf_flat_cuvs_gpu_search.n_clusters128.layoutplain | 228 | 50 | 10,000,000 | 60 | 30.8 |
| lakehouse_ivf_flat_cuvs_gpu_search.n_clusters256.layoutplain | 229 | 50 | 10,000,000 | 80 | 30.8 |
| lakehouse_ivf_flat_cuvs_gpu_search.n_clusters512.layoutplain | 160 | 50 | 10,000,000 | 120 | 30.8 |
| lakehouse_ivf_flat_cuvs_gpu_search.n_clusters1024.layoutplain | 265 | 50 | 10,000,000 | 198 | 30.8 |
| lakehouse_ivf_flat_numpy.n_clusters128.layoutplain | 481 | 50 | 10,000,000 | 60 | 30.8 |
| lakehouse_ivf_flat_numpy.n_clusters256.layoutplain | 718 | 50 | 10,000,000 | 80 | 30.8 |
| lakehouse_ivf_flat_numpy.n_clusters512.layoutplain | 1191 | 50 | 10,000,000 | 120 | 30.8 |
| lakehouse_ivf_flat_numpy.n_clusters1024.layoutplain | 2135 | 50 | 10,000,000 | 198 | 30.8 |

## Search points

| algorithm | n_clusters | nprobe | threads | dynamic_batching | recall@10 | QPS | latency ms | MB/query | requests/query | GPU load s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 1 | 1 | no | 0.768 | 185.201 | 5.4 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 1 | 1 | yes | 0.768 | 167.128 | 6.0 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 1 | 2 | no | 0.768 | 83.974 | 23.8 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 1 | 2 | yes | 0.768 | 176.921 | 11.3 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 1 | 4 | no | 0.768 | 59.195 | 67.6 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 1 | 4 | yes | 0.768 | 308.327 | 13.0 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 1 | 8 | no | 0.768 | 54.168 | 147.7 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 1 | 8 | yes | 0.768 | 486.596 | 16.4 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 1 | 16 | no | 0.768 | 59.258 | 270.0 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 1 | 16 | yes | 0.768 | 712.458 | 22.5 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 2 | 1 | no | 0.906 | 164.107 | 6.1 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 2 | 1 | yes | 0.906 | 148.474 | 6.7 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 2 | 2 | no | 0.906 | 70.007 | 28.6 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 2 | 2 | yes | 0.906 | 165.083 | 12.1 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 2 | 4 | no | 0.906 | 49.970 | 80.0 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 2 | 4 | yes | 0.906 | 277.415 | 14.4 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 2 | 8 | no | 0.906 | 39.252 | 203.8 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 2 | 8 | yes | 0.906 | 470.718 | 17.0 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 2 | 16 | no | 0.906 | 23.058 | 693.9 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 2 | 16 | yes | 0.906 | 656.218 | 24.4 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 4 | 1 | no | 0.970 | 153.682 | 6.5 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 4 | 1 | yes | 0.970 | 136.404 | 7.3 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 4 | 2 | no | 0.970 | 69.255 | 28.9 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 4 | 2 | yes | 0.970 | 150.808 | 13.3 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 4 | 4 | no | 0.970 | 36.026 | 111.0 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 4 | 4 | yes | 0.970 | 256.084 | 15.6 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 4 | 8 | no | 0.970 | 35.191 | 227.3 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 4 | 8 | yes | 0.970 | 376.025 | 21.3 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 4 | 16 | no | 0.970 | 52.833 | 302.8 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 4 | 16 | yes | 0.970 | 736.312 | 21.7 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 8 | 1 | no | 0.990 | 144.569 | 6.9 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 8 | 1 | yes | 0.990 | 134.111 | 7.5 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 8 | 2 | no | 0.990 | 72.493 | 27.6 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 8 | 2 | yes | 0.990 | 139.546 | 14.3 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 8 | 4 | no | 0.990 | 50.099 | 79.8 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 8 | 4 | yes | 0.990 | 254.086 | 15.7 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 8 | 8 | no | 0.990 | 51.221 | 156.2 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 8 | 8 | yes | 0.990 | 434.874 | 18.4 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 8 | 16 | no | 0.990 | 48.972 | 326.7 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 8 | 16 | yes | 0.990 | 709.940 | 22.5 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 16 | 1 | no | 0.996 | 134.739 | 7.4 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 16 | 1 | yes | 0.996 | 124.398 | 8.0 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 16 | 2 | no | 0.996 | 65.220 | 30.7 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 16 | 2 | yes | 0.996 | 131.883 | 15.2 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 16 | 4 | no | 0.996 | 51.072 | 78.3 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 16 | 4 | yes | 0.996 | 237.755 | 16.8 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 16 | 8 | no | 0.996 | 51.816 | 154.4 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 16 | 8 | yes | 0.996 | 416.331 | 19.2 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 16 | 16 | no | 0.996 | 23.399 | 683.8 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 16 | 16 | yes | 0.996 | 654.535 | 24.4 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 32 | 1 | no | 1.000 | 118.373 | 8.4 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 32 | 1 | yes | 1.000 | 121.718 | 8.2 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 32 | 2 | no | 1.000 | 76.223 | 26.2 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 32 | 2 | yes | 1.000 | 119.781 | 16.7 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 32 | 4 | no | 1.000 | 51.023 | 78.4 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 32 | 4 | yes | 1.000 | 217.691 | 18.4 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 32 | 8 | no | 1.000 | 48.864 | 163.7 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 32 | 8 | yes | 1.000 | 362.343 | 22.1 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 32 | 16 | no | 1.000 | 49.324 | 324.4 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 32 | 16 | yes | 1.000 | 373.354 | 42.9 | - | - | 23 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 1 | 1 | no | 0.728 | 206.588 | 4.8 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 1 | 1 | yes | 0.728 | 185.706 | 5.4 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 1 | 2 | no | 0.728 | 75.077 | 26.6 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 1 | 2 | yes | 0.728 | 211.848 | 9.4 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 1 | 4 | no | 0.728 | 55.062 | 72.6 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 1 | 4 | yes | 0.728 | 344.256 | 11.6 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 1 | 8 | no | 0.728 | 53.800 | 148.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 1 | 8 | yes | 0.728 | 560.047 | 14.3 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 1 | 16 | no | 0.728 | 56.540 | 283.0 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 1 | 16 | yes | 0.728 | 704.079 | 22.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 2 | 1 | no | 0.876 | 177.306 | 5.6 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 2 | 1 | yes | 0.876 | 165.693 | 6.0 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 2 | 2 | no | 0.876 | 58.843 | 34.0 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 2 | 2 | yes | 0.876 | 175.187 | 11.4 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 2 | 4 | no | 0.876 | 49.286 | 81.2 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 2 | 4 | yes | 0.876 | 330.091 | 12.1 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 2 | 8 | no | 0.876 | 54.186 | 147.6 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 2 | 8 | yes | 0.876 | 529.361 | 15.1 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 2 | 16 | no | 0.876 | 23.392 | 684.0 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 2 | 16 | yes | 0.876 | 753.583 | 21.2 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 4 | 1 | no | 0.956 | 169.484 | 5.9 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 4 | 1 | yes | 0.956 | 164.038 | 6.1 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 4 | 2 | no | 0.956 | 71.049 | 28.1 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 4 | 2 | yes | 0.956 | 153.647 | 13.0 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 4 | 4 | no | 0.956 | 53.659 | 74.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 4 | 4 | yes | 0.956 | 325.190 | 12.3 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 4 | 8 | no | 0.956 | 49.957 | 160.1 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 4 | 8 | yes | 0.956 | 510.352 | 15.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 4 | 16 | no | 0.956 | 46.052 | 347.4 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 4 | 16 | yes | 0.956 | 697.035 | 23.0 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 8 | 1 | no | 0.984 | 176.966 | 5.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 8 | 1 | yes | 0.984 | 164.004 | 6.1 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 8 | 2 | no | 0.984 | 73.425 | 27.2 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 8 | 2 | yes | 0.984 | 174.522 | 11.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 8 | 4 | no | 0.984 | 48.034 | 83.3 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 8 | 4 | yes | 0.984 | 312.393 | 12.8 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 8 | 8 | no | 0.984 | 49.221 | 162.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 8 | 8 | yes | 0.984 | 510.470 | 15.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 8 | 16 | no | 0.984 | 24.896 | 642.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 8 | 16 | yes | 0.984 | 735.237 | 21.8 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 16 | 1 | no | 0.992 | 173.124 | 5.8 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 16 | 1 | yes | 0.992 | 163.078 | 6.1 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 16 | 2 | no | 0.992 | 93.457 | 21.4 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 16 | 2 | yes | 0.992 | 170.984 | 11.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 16 | 4 | no | 0.992 | 45.337 | 88.2 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 16 | 4 | yes | 0.992 | 312.142 | 12.8 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 16 | 8 | no | 0.992 | 48.815 | 163.9 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 16 | 8 | yes | 0.992 | 303.537 | 26.4 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 16 | 16 | no | 0.992 | 51.010 | 313.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 16 | 16 | yes | 0.992 | 667.725 | 24.0 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 32 | 1 | no | 0.996 | 173.974 | 5.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 32 | 1 | yes | 0.996 | 154.504 | 6.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 32 | 2 | no | 0.996 | 99.483 | 20.1 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 32 | 2 | yes | 0.996 | 165.047 | 12.1 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 32 | 4 | no | 0.996 | 46.776 | 85.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 32 | 4 | yes | 0.996 | 228.783 | 17.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 32 | 8 | no | 0.996 | 49.758 | 160.8 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 32 | 8 | yes | 0.996 | 483.723 | 16.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 32 | 16 | no | 0.996 | 22.488 | 711.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 32 | 16 | yes | 0.996 | 561.974 | 28.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 64 | 1 | no | 1.000 | 164.348 | 6.1 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 64 | 1 | yes | 1.000 | 151.352 | 6.6 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 64 | 2 | no | 1.000 | 66.260 | 30.2 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 64 | 2 | yes | 1.000 | 157.674 | 12.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 64 | 4 | no | 1.000 | 50.094 | 79.9 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 64 | 4 | yes | 1.000 | 265.327 | 15.1 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 64 | 8 | no | 1.000 | 48.313 | 165.6 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 64 | 8 | yes | 1.000 | 371.904 | 21.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 64 | 16 | no | 1.000 | 48.757 | 328.2 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 64 | 16 | yes | 1.000 | 347.451 | 46.0 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 1 | 1 | no | 0.692 | 212.724 | 4.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 1 | 1 | yes | 0.692 | 180.489 | 5.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 1 | 2 | no | 0.692 | 83.014 | 24.1 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 1 | 2 | yes | 0.692 | 201.472 | 9.9 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 1 | 4 | no | 0.692 | 55.496 | 72.1 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 1 | 4 | yes | 0.692 | 356.092 | 11.2 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 1 | 8 | no | 0.692 | 55.750 | 143.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 1 | 8 | yes | 0.692 | 604.966 | 13.2 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 1 | 16 | no | 0.692 | 30.408 | 526.2 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 1 | 16 | yes | 0.692 | 722.150 | 22.2 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 2 | 1 | no | 0.852 | 177.029 | 5.6 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 2 | 1 | yes | 0.852 | 161.681 | 6.2 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 2 | 2 | no | 0.852 | 69.009 | 29.0 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 2 | 2 | yes | 0.852 | 175.733 | 11.4 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 2 | 4 | no | 0.852 | 20.022 | 199.8 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 2 | 4 | yes | 0.852 | 310.581 | 12.9 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 2 | 8 | no | 0.852 | 28.727 | 278.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 2 | 8 | yes | 0.852 | 557.618 | 14.3 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 2 | 16 | no | 0.852 | 50.881 | 314.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 2 | 16 | yes | 0.852 | 658.284 | 24.3 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 4 | 1 | no | 0.926 | 177.712 | 5.6 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 4 | 1 | yes | 0.926 | 164.259 | 6.1 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 4 | 2 | no | 0.926 | 69.682 | 28.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 4 | 2 | yes | 0.926 | 141.712 | 14.1 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 4 | 4 | no | 0.926 | 48.151 | 83.1 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 4 | 4 | yes | 0.926 | 305.269 | 13.1 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 4 | 8 | no | 0.926 | 42.096 | 190.0 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 4 | 8 | yes | 0.926 | 542.268 | 14.8 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 4 | 16 | no | 0.926 | 46.952 | 340.8 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 4 | 16 | yes | 0.926 | 670.787 | 23.9 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 8 | 1 | no | 0.964 | 181.682 | 5.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 8 | 1 | yes | 0.964 | 165.259 | 6.1 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 8 | 2 | no | 0.964 | 77.004 | 26.0 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 8 | 2 | yes | 0.964 | 171.336 | 11.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 8 | 4 | no | 0.964 | 46.794 | 85.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 8 | 4 | yes | 0.964 | 327.105 | 12.2 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 8 | 8 | no | 0.964 | 49.171 | 162.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 8 | 8 | yes | 0.964 | 551.815 | 14.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 8 | 16 | no | 0.964 | 50.227 | 318.6 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 8 | 16 | yes | 0.964 | 644.770 | 24.8 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 16 | 1 | no | 0.984 | 181.767 | 5.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 16 | 1 | yes | 0.984 | 165.313 | 6.0 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 16 | 2 | no | 0.984 | 77.191 | 25.9 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 16 | 2 | yes | 0.984 | 170.395 | 11.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 16 | 4 | no | 0.984 | 36.194 | 110.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 16 | 4 | yes | 0.984 | 327.063 | 12.2 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 16 | 8 | no | 0.984 | 48.652 | 164.4 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 16 | 8 | yes | 0.984 | 533.542 | 15.0 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 16 | 16 | no | 0.984 | 40.675 | 393.4 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 16 | 16 | yes | 0.984 | 685.463 | 23.3 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 32 | 1 | no | 0.994 | 176.755 | 5.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 32 | 1 | yes | 0.994 | 164.615 | 6.1 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 32 | 2 | no | 0.994 | 98.020 | 20.4 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 32 | 2 | yes | 0.994 | 173.018 | 11.6 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 32 | 4 | no | 0.994 | 48.495 | 82.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 32 | 4 | yes | 0.994 | 326.832 | 12.2 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 32 | 8 | no | 0.994 | 51.878 | 154.2 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 32 | 8 | yes | 0.994 | 426.143 | 18.8 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 32 | 16 | no | 0.994 | 49.283 | 324.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 32 | 16 | yes | 0.994 | 663.223 | 24.1 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 64 | 1 | no | 0.996 | 173.941 | 5.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 64 | 1 | yes | 0.996 | 156.370 | 6.4 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 64 | 2 | no | 0.996 | 66.034 | 30.3 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 64 | 2 | yes | 0.996 | 166.475 | 12.0 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 64 | 4 | no | 0.996 | 48.038 | 83.3 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 64 | 4 | yes | 0.996 | 306.016 | 13.1 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 64 | 8 | no | 0.996 | 45.774 | 174.8 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 64 | 8 | yes | 0.996 | 478.000 | 16.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 64 | 16 | no | 0.996 | 48.270 | 331.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 64 | 16 | yes | 0.996 | 544.918 | 29.4 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 128 | 1 | no | 0.998 | 172.400 | 5.8 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 128 | 1 | yes | 0.998 | 156.693 | 6.4 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 128 | 2 | no | 0.998 | 63.466 | 31.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 128 | 2 | yes | 0.998 | 167.421 | 11.9 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 128 | 4 | no | 0.998 | 50.017 | 80.0 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 128 | 4 | yes | 0.998 | 264.590 | 15.1 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 128 | 8 | no | 0.998 | 46.323 | 172.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 128 | 8 | yes | 0.998 | 306.134 | 26.1 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 128 | 16 | no | 0.998 | 29.659 | 539.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 128 | 16 | yes | 0.998 | 334.941 | 47.8 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 1 | 1 | no | 0.590 | 205.185 | 4.9 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 1 | 1 | yes | 0.590 | 174.935 | 5.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 1 | 2 | no | 0.590 | 97.759 | 20.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 1 | 2 | yes | 0.590 | 189.781 | 10.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 1 | 4 | no | 0.590 | 54.220 | 73.8 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 1 | 4 | yes | 0.590 | 340.033 | 11.8 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 1 | 8 | no | 0.590 | 52.439 | 152.6 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 1 | 8 | yes | 0.590 | 562.272 | 14.2 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 1 | 16 | no | 0.590 | 52.592 | 304.2 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 1 | 16 | yes | 0.590 | 705.537 | 22.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 2 | 1 | no | 0.756 | 146.675 | 6.8 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 2 | 1 | yes | 0.756 | 159.249 | 6.3 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 2 | 2 | no | 0.756 | 87.153 | 22.9 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 2 | 2 | yes | 0.756 | 162.667 | 12.3 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 2 | 4 | no | 0.756 | 48.584 | 82.3 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 2 | 4 | yes | 0.756 | 309.161 | 12.9 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 2 | 8 | no | 0.756 | 50.792 | 157.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 2 | 8 | yes | 0.756 | 512.518 | 15.6 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 2 | 16 | no | 0.756 | 35.922 | 445.4 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 2 | 16 | yes | 0.756 | 721.468 | 22.2 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 4 | 1 | no | 0.888 | 174.859 | 5.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 4 | 1 | yes | 0.888 | 161.127 | 6.2 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 4 | 2 | no | 0.888 | 66.729 | 30.0 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 4 | 2 | yes | 0.888 | 173.961 | 11.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 4 | 4 | no | 0.888 | 48.610 | 82.3 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 4 | 4 | yes | 0.888 | 316.875 | 12.6 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 4 | 8 | no | 0.888 | 48.507 | 164.9 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 4 | 8 | yes | 0.888 | 518.481 | 15.4 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 4 | 16 | no | 0.888 | 49.166 | 325.4 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 4 | 16 | yes | 0.888 | 657.243 | 24.3 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 8 | 1 | no | 0.942 | 173.964 | 5.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 8 | 1 | yes | 0.942 | 159.297 | 6.3 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 8 | 2 | no | 0.942 | 63.547 | 31.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 8 | 2 | yes | 0.942 | 172.614 | 11.6 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 8 | 4 | no | 0.942 | 46.677 | 85.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 8 | 4 | yes | 0.942 | 310.030 | 12.9 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 8 | 8 | no | 0.942 | 48.166 | 166.1 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 8 | 8 | yes | 0.942 | 559.390 | 14.3 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 8 | 16 | no | 0.942 | 50.324 | 317.9 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 8 | 16 | yes | 0.942 | 657.676 | 24.3 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 16 | 1 | no | 0.970 | 176.975 | 5.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 16 | 1 | yes | 0.970 | 161.823 | 6.2 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 16 | 2 | no | 0.970 | 86.248 | 23.2 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 16 | 2 | yes | 0.970 | 149.841 | 13.3 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 16 | 4 | no | 0.970 | 34.901 | 114.6 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 16 | 4 | yes | 0.970 | 305.199 | 13.1 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 16 | 8 | no | 0.970 | 24.494 | 326.6 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 16 | 8 | yes | 0.970 | 528.310 | 15.1 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 16 | 16 | no | 0.970 | 50.277 | 318.2 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 16 | 16 | yes | 0.970 | 740.196 | 21.6 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 32 | 1 | no | 0.982 | 174.872 | 5.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 32 | 1 | yes | 0.982 | 163.910 | 6.1 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 32 | 2 | no | 0.982 | 61.797 | 32.4 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 32 | 2 | yes | 0.982 | 173.979 | 11.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 32 | 4 | no | 0.982 | 49.844 | 80.3 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 32 | 4 | yes | 0.982 | 308.583 | 13.0 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 32 | 8 | no | 0.982 | 48.050 | 166.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 32 | 8 | yes | 0.982 | 528.444 | 15.1 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 32 | 16 | no | 0.982 | 48.576 | 329.4 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 32 | 16 | yes | 0.982 | 662.708 | 24.1 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 64 | 1 | no | 0.994 | 175.211 | 5.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 64 | 1 | yes | 0.994 | 159.158 | 6.3 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 64 | 2 | no | 0.994 | 65.257 | 30.6 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 64 | 2 | yes | 0.994 | 167.488 | 11.9 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 64 | 4 | no | 0.994 | 32.982 | 121.3 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 64 | 4 | yes | 0.994 | 292.866 | 13.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 64 | 8 | no | 0.994 | 49.965 | 160.1 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 64 | 8 | yes | 0.994 | 538.073 | 14.9 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 64 | 16 | no | 0.994 | 48.002 | 333.3 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 64 | 16 | yes | 0.994 | 658.670 | 24.3 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 128 | 1 | no | 0.998 | 173.204 | 5.8 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 128 | 1 | yes | 0.998 | 160.116 | 6.2 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 128 | 2 | no | 0.998 | 63.541 | 31.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 128 | 2 | yes | 0.998 | 170.114 | 11.8 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 128 | 4 | no | 0.998 | 33.675 | 118.8 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 128 | 4 | yes | 0.998 | 309.789 | 12.9 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 128 | 8 | no | 0.998 | 43.454 | 184.1 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 128 | 8 | yes | 0.998 | 442.869 | 18.1 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 128 | 16 | no | 0.998 | 32.939 | 485.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 128 | 16 | yes | 0.998 | 609.602 | 26.2 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 256 | 1 | no | 1.000 | 172.463 | 5.8 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 256 | 1 | yes | 1.000 | 162.886 | 6.1 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 256 | 2 | no | 1.000 | 75.683 | 26.4 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 256 | 2 | yes | 1.000 | 170.262 | 11.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 256 | 4 | no | 1.000 | 48.549 | 82.4 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 256 | 4 | yes | 1.000 | 246.691 | 16.2 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 256 | 8 | no | 1.000 | 27.327 | 292.8 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 256 | 8 | yes | 1.000 | 303.530 | 26.4 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 256 | 16 | no | 1.000 | 48.486 | 330.0 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 256 | 16 | yes | 1.000 | 338.996 | 47.2 | - | - | 24 |
| lakehouse_ivf_flat_numpy | 128 | 1 | 1 |  | 0.734 | 1.333 | 750.4 | 350 | 150 | - |
| lakehouse_ivf_flat_numpy | 128 | 1 | 2 |  | 0.734 | 1.496 | 1336.9 | 350 | 150 | - |
| lakehouse_ivf_flat_numpy | 128 | 1 | 4 |  | 0.734 | 1.476 | 2710.8 | 354 | 150 | - |
| lakehouse_ivf_flat_numpy | 128 | 1 | 8 |  | 0.734 | 1.495 | 5349.7 | 352 | 150 | - |
| lakehouse_ivf_flat_numpy | 128 | 1 | 16 |  | 0.734 | 1.478 | 10823.5 | 352 | 150 | - |
| lakehouse_ivf_flat_numpy | 128 | 2 | 1 |  | 0.872 | 1.109 | 901.4 | 640 | 199 | - |
| lakehouse_ivf_flat_numpy | 128 | 2 | 2 |  | 0.872 | 1.310 | 1526.3 | 640 | 199 | - |
| lakehouse_ivf_flat_numpy | 128 | 2 | 4 |  | 0.872 | 1.386 | 2886.9 | 646 | 199 | - |
| lakehouse_ivf_flat_numpy | 128 | 2 | 8 |  | 0.872 | 1.352 | 5916.7 | 643 | 199 | - |
| lakehouse_ivf_flat_numpy | 128 | 2 | 16 |  | 0.872 | 1.368 | 11692.8 | 645 | 199 | - |
| lakehouse_ivf_flat_numpy | 128 | 4 | 1 |  | 0.948 | 0.975 | 1026.0 | 1212 | 296 | - |
| lakehouse_ivf_flat_numpy | 128 | 4 | 2 |  | 0.948 | 1.137 | 1759.1 | 1212 | 296 | - |
| lakehouse_ivf_flat_numpy | 128 | 4 | 4 |  | 0.948 | 1.162 | 3443.6 | 1215 | 296 | - |
| lakehouse_ivf_flat_numpy | 128 | 4 | 8 |  | 0.948 | 1.157 | 6914.8 | 1215 | 296 | - |
| lakehouse_ivf_flat_numpy | 128 | 4 | 16 |  | 0.948 | 1.079 | 14834.1 | 1218 | 296 | - |
| lakehouse_ivf_flat_numpy | 128 | 8 | 1 |  | 0.986 | 0.514 | 1946.9 | 2347 | 478 | - |
| lakehouse_ivf_flat_numpy | 128 | 8 | 2 |  | 0.986 | 0.552 | 3621.9 | 2347 | 478 | - |
| lakehouse_ivf_flat_numpy | 128 | 8 | 4 |  | 0.986 | 0.539 | 7418.2 | 2351 | 478 | - |
| lakehouse_ivf_flat_numpy | 128 | 8 | 8 |  | 0.986 | 0.522 | 15319.0 | 2357 | 478 | - |
| lakehouse_ivf_flat_numpy | 128 | 8 | 16 |  | 0.986 | 0.511 | 31315.2 | 2360 | 478 | - |
| lakehouse_ivf_flat_numpy | 128 | 16 | 1 |  | 0.998 | 0.204 | 4899.8 | 4568 | 806 | - |
| lakehouse_ivf_flat_numpy | 128 | 16 | 2 |  | 0.998 | 0.210 | 9537.0 | 4568 | 806 | - |
| lakehouse_ivf_flat_numpy | 128 | 16 | 4 |  | 0.998 | 0.211 | 18968.6 | 4578 | 806 | - |
| lakehouse_ivf_flat_numpy | 128 | 16 | 8 |  | 0.998 | 0.210 | 38097.9 | 4583 | 805 | - |
| lakehouse_ivf_flat_numpy | 128 | 16 | 16 |  | 0.998 | 0.213 | 75077.6 | 4581 | 805 | - |
| lakehouse_ivf_flat_numpy | 128 | 32 | 1 |  | 1.000 | 0.106 | 9472.5 | 8848 | 1309 | - |
| lakehouse_ivf_flat_numpy | 128 | 32 | 2 |  | 1.000 | 0.107 | 18730.7 | 8848 | 1309 | - |
| lakehouse_ivf_flat_numpy | 128 | 32 | 4 |  | 1.000 | 0.107 | 37518.3 | 8868 | 1309 | - |
| lakehouse_ivf_flat_numpy | 128 | 32 | 8 |  | 1.000 | 0.107 | 74905.5 | 8874 | 1309 | - |
| lakehouse_ivf_flat_numpy | 128 | 32 | 16 |  | 1.000 | 0.107 | 149294.5 | 8875 | 1309 | - |
| lakehouse_ivf_flat_numpy | 256 | 1 | 1 |  | 0.730 | 1.681 | 594.7 | 232 | 150 | - |
| lakehouse_ivf_flat_numpy | 256 | 1 | 2 |  | 0.730 | 1.907 | 1049.0 | 232 | 150 | - |
| lakehouse_ivf_flat_numpy | 256 | 1 | 4 |  | 0.730 | 1.988 | 2011.6 | 234 | 150 | - |
| lakehouse_ivf_flat_numpy | 256 | 1 | 8 |  | 0.730 | 2.085 | 3836.9 | 234 | 150 | - |
| lakehouse_ivf_flat_numpy | 256 | 1 | 16 |  | 0.730 | 2.190 | 7307.5 | 233 | 150 | - |
| lakehouse_ivf_flat_numpy | 256 | 2 | 1 |  | 0.876 | 1.426 | 701.2 | 381 | 200 | - |
| lakehouse_ivf_flat_numpy | 256 | 2 | 2 |  | 0.876 | 1.602 | 1248.6 | 381 | 200 | - |
| lakehouse_ivf_flat_numpy | 256 | 2 | 4 |  | 0.876 | 1.692 | 2363.6 | 384 | 200 | - |
| lakehouse_ivf_flat_numpy | 256 | 2 | 8 |  | 0.876 | 1.715 | 4664.4 | 383 | 200 | - |
| lakehouse_ivf_flat_numpy | 256 | 2 | 16 |  | 0.876 | 1.715 | 9329.4 | 384 | 200 | - |
| lakehouse_ivf_flat_numpy | 256 | 4 | 1 |  | 0.942 | 1.284 | 778.7 | 672 | 297 | - |
| lakehouse_ivf_flat_numpy | 256 | 4 | 2 |  | 0.942 | 1.470 | 1360.9 | 672 | 297 | - |
| lakehouse_ivf_flat_numpy | 256 | 4 | 4 |  | 0.942 | 1.491 | 2681.9 | 677 | 297 | - |
| lakehouse_ivf_flat_numpy | 256 | 4 | 8 |  | 0.942 | 1.478 | 5413.2 | 676 | 297 | - |
| lakehouse_ivf_flat_numpy | 256 | 4 | 16 |  | 0.942 | 1.476 | 10842.2 | 677 | 297 | - |
| lakehouse_ivf_flat_numpy | 256 | 8 | 1 |  | 0.980 | 1.104 | 906.0 | 1241 | 488 | - |
| lakehouse_ivf_flat_numpy | 256 | 8 | 2 |  | 0.980 | 1.225 | 1633.1 | 1241 | 488 | - |
| lakehouse_ivf_flat_numpy | 256 | 8 | 4 |  | 0.980 | 1.250 | 3199.5 | 1244 | 488 | - |
| lakehouse_ivf_flat_numpy | 256 | 8 | 8 |  | 0.980 | 1.256 | 6370.3 | 1244 | 488 | - |
| lakehouse_ivf_flat_numpy | 256 | 8 | 16 |  | 0.980 | 1.238 | 12919.1 | 1246 | 488 | - |
| lakehouse_ivf_flat_numpy | 256 | 16 | 1 |  | 0.994 | 0.537 | 1863.1 | 2380 | 850 | - |
| lakehouse_ivf_flat_numpy | 256 | 16 | 2 |  | 0.994 | 0.572 | 3496.0 | 2380 | 850 | - |
| lakehouse_ivf_flat_numpy | 256 | 16 | 4 |  | 0.994 | 0.615 | 6508.1 | 2385 | 850 | - |
| lakehouse_ivf_flat_numpy | 256 | 16 | 8 |  | 0.994 | 0.606 | 13210.4 | 2387 | 850 | - |
| lakehouse_ivf_flat_numpy | 256 | 16 | 16 |  | 0.994 | 0.599 | 26732.2 | 2390 | 850 | - |
| lakehouse_ivf_flat_numpy | 256 | 32 | 1 |  | 0.998 | 0.237 | 4214.3 | 4603 | 1495 | - |
| lakehouse_ivf_flat_numpy | 256 | 32 | 2 |  | 0.998 | 0.244 | 8187.5 | 4603 | 1495 | - |
| lakehouse_ivf_flat_numpy | 256 | 32 | 4 |  | 0.998 | 0.248 | 16155.7 | 4614 | 1494 | - |
| lakehouse_ivf_flat_numpy | 256 | 32 | 8 |  | 0.998 | 0.251 | 31832.5 | 4616 | 1494 | - |
| lakehouse_ivf_flat_numpy | 256 | 32 | 16 |  | 0.998 | 0.245 | 65348.3 | 4615 | 1493 | - |
| lakehouse_ivf_flat_numpy | 256 | 64 | 1 |  | 1.000 | 0.129 | 7724.2 | 8886 | 2455 | - |
| lakehouse_ivf_flat_numpy | 256 | 64 | 2 |  | 1.000 | 0.132 | 15134.9 | 8886 | 2455 | - |
| lakehouse_ivf_flat_numpy | 256 | 64 | 4 |  | 1.000 | 0.132 | 30397.5 | 8906 | 2455 | - |
| lakehouse_ivf_flat_numpy | 256 | 64 | 8 |  | 1.000 | 0.129 | 61781.8 | 8910 | 2455 | - |
| lakehouse_ivf_flat_numpy | 256 | 64 | 16 |  | 1.000 | 0.130 | 123042.9 | 8908 | 2454 | - |
| lakehouse_ivf_flat_numpy | 512 | 1 | 1 |  | 0.632 | 1.770 | 564.9 | 201 | 150 | - |
| lakehouse_ivf_flat_numpy | 512 | 1 | 2 |  | 0.632 | 1.995 | 1002.3 | 201 | 150 | - |
| lakehouse_ivf_flat_numpy | 512 | 1 | 4 |  | 0.632 | 2.077 | 1925.7 | 202 | 150 | - |
| lakehouse_ivf_flat_numpy | 512 | 1 | 8 |  | 0.632 | 2.173 | 3681.0 | 202 | 150 | - |
| lakehouse_ivf_flat_numpy | 512 | 1 | 16 |  | 0.632 | 2.288 | 6992.6 | 201 | 150 | - |
| lakehouse_ivf_flat_numpy | 512 | 2 | 1 |  | 0.808 | 1.487 | 672.5 | 280 | 200 | - |
| lakehouse_ivf_flat_numpy | 512 | 2 | 2 |  | 0.808 | 1.642 | 1217.8 | 280 | 200 | - |
| lakehouse_ivf_flat_numpy | 512 | 2 | 4 |  | 0.808 | 1.740 | 2299.4 | 282 | 200 | - |
| lakehouse_ivf_flat_numpy | 512 | 2 | 8 |  | 0.808 | 1.775 | 4507.0 | 282 | 200 | - |
| lakehouse_ivf_flat_numpy | 512 | 2 | 16 |  | 0.808 | 1.770 | 9038.5 | 281 | 200 | - |
| lakehouse_ivf_flat_numpy | 512 | 4 | 1 |  | 0.910 | 1.302 | 767.9 | 434 | 298 | - |
| lakehouse_ivf_flat_numpy | 512 | 4 | 2 |  | 0.910 | 1.429 | 1400.1 | 434 | 298 | - |
| lakehouse_ivf_flat_numpy | 512 | 4 | 4 |  | 0.910 | 1.461 | 2737.8 | 437 | 298 | - |
| lakehouse_ivf_flat_numpy | 512 | 4 | 8 |  | 0.910 | 1.460 | 5480.4 | 438 | 298 | - |
| lakehouse_ivf_flat_numpy | 512 | 4 | 16 |  | 0.910 | 1.466 | 10912.8 | 437 | 298 | - |
| lakehouse_ivf_flat_numpy | 512 | 8 | 1 |  | 0.962 | 1.131 | 884.0 | 739 | 492 | - |
| lakehouse_ivf_flat_numpy | 512 | 8 | 2 |  | 0.962 | 1.187 | 1684.6 | 739 | 492 | - |
| lakehouse_ivf_flat_numpy | 512 | 8 | 4 |  | 0.962 | 1.204 | 3322.6 | 744 | 492 | - |
| lakehouse_ivf_flat_numpy | 512 | 8 | 8 |  | 0.962 | 1.182 | 6765.9 | 744 | 492 | - |
| lakehouse_ivf_flat_numpy | 512 | 8 | 16 |  | 0.962 | 1.201 | 13317.9 | 744 | 492 | - |
| lakehouse_ivf_flat_numpy | 512 | 16 | 1 |  | 0.986 | 0.834 | 1199.2 | 1339 | 866 | - |
| lakehouse_ivf_flat_numpy | 512 | 16 | 2 |  | 0.986 | 0.893 | 2240.6 | 1339 | 866 | - |
| lakehouse_ivf_flat_numpy | 512 | 16 | 4 |  | 0.986 | 0.891 | 4490.3 | 1342 | 866 | - |
| lakehouse_ivf_flat_numpy | 512 | 16 | 8 |  | 0.986 | 0.882 | 9070.7 | 1344 | 866 | - |
| lakehouse_ivf_flat_numpy | 512 | 16 | 16 |  | 0.986 | 0.875 | 18289.6 | 1343 | 866 | - |
| lakehouse_ivf_flat_numpy | 512 | 32 | 1 |  | 0.996 | 0.431 | 2319.2 | 2543 | 1558 | - |
| lakehouse_ivf_flat_numpy | 512 | 32 | 2 |  | 0.996 | 0.450 | 4445.6 | 2543 | 1558 | - |
| lakehouse_ivf_flat_numpy | 512 | 32 | 4 |  | 0.996 | 0.450 | 8883.7 | 2549 | 1558 | - |
| lakehouse_ivf_flat_numpy | 512 | 32 | 8 |  | 0.996 | 0.449 | 17816.7 | 2552 | 1558 | - |
| lakehouse_ivf_flat_numpy | 512 | 32 | 16 |  | 0.996 | 0.446 | 35903.6 | 2550 | 1558 | - |
| lakehouse_ivf_flat_numpy | 512 | 64 | 1 |  | 0.998 | 0.204 | 4901.7 | 4936 | 2731 | - |
| lakehouse_ivf_flat_numpy | 512 | 64 | 2 |  | 0.998 | 0.209 | 9556.3 | 4936 | 2731 | - |
| lakehouse_ivf_flat_numpy | 512 | 64 | 4 |  | 0.998 | 0.210 | 19012.7 | 4946 | 2731 | - |
| lakehouse_ivf_flat_numpy | 512 | 64 | 8 |  | 0.998 | 0.211 | 37986.5 | 4949 | 2730 | - |
| lakehouse_ivf_flat_numpy | 512 | 64 | 16 |  | 0.998 | 0.211 | 75660.8 | 4946 | 2731 | - |
| lakehouse_ivf_flat_numpy | 512 | 128 | 1 |  | 1.000 | 0.123 | 8127.6 | 9657 | 4255 | - |
| lakehouse_ivf_flat_numpy | 512 | 128 | 2 |  | 1.000 | 0.126 | 15935.5 | 9657 | 4255 | - |
| lakehouse_ivf_flat_numpy | 512 | 128 | 4 |  | 1.000 | 0.125 | 31942.8 | 9679 | 4254 | - |
| lakehouse_ivf_flat_numpy | 512 | 128 | 8 |  | 1.000 | 0.124 | 64293.1 | 9679 | 4252 | - |
| lakehouse_ivf_flat_numpy | 512 | 128 | 16 |  | 1.000 | 0.124 | 128939.8 | 9674 | 4255 | - |
| lakehouse_ivf_flat_numpy | 1024 | 1 | 1 |  | 0.600 | 1.768 | 565.5 | 244 | 150 | - |
| lakehouse_ivf_flat_numpy | 1024 | 1 | 2 |  | 0.600 | 1.942 | 1030.0 | 244 | 150 | - |
| lakehouse_ivf_flat_numpy | 1024 | 1 | 4 |  | 0.600 | 2.042 | 1958.5 | 244 | 150 | - |
| lakehouse_ivf_flat_numpy | 1024 | 1 | 8 |  | 0.600 | 2.170 | 3687.2 | 244 | 150 | - |
| lakehouse_ivf_flat_numpy | 1024 | 1 | 16 |  | 0.600 | 2.240 | 7143.1 | 244 | 150 | - |
| lakehouse_ivf_flat_numpy | 1024 | 2 | 1 |  | 0.768 | 1.487 | 672.6 | 288 | 200 | - |
| lakehouse_ivf_flat_numpy | 1024 | 2 | 2 |  | 0.768 | 1.639 | 1220.5 | 288 | 200 | - |
| lakehouse_ivf_flat_numpy | 1024 | 2 | 4 |  | 0.768 | 1.746 | 2291.3 | 289 | 200 | - |
| lakehouse_ivf_flat_numpy | 1024 | 2 | 8 |  | 0.768 | 1.744 | 4587.4 | 289 | 200 | - |
| lakehouse_ivf_flat_numpy | 1024 | 2 | 16 |  | 0.768 | 1.744 | 9176.4 | 288 | 200 | - |
| lakehouse_ivf_flat_numpy | 1024 | 4 | 1 |  | 0.862 | 1.292 | 773.8 | 373 | 298 | - |
| lakehouse_ivf_flat_numpy | 1024 | 4 | 2 |  | 0.862 | 1.391 | 1437.6 | 373 | 298 | - |
| lakehouse_ivf_flat_numpy | 1024 | 4 | 4 |  | 0.862 | 1.455 | 2750.0 | 375 | 298 | - |
| lakehouse_ivf_flat_numpy | 1024 | 4 | 8 |  | 0.862 | 1.451 | 5511.8 | 376 | 298 | - |
| lakehouse_ivf_flat_numpy | 1024 | 4 | 16 |  | 0.862 | 1.445 | 11071.1 | 374 | 298 | - |
| lakehouse_ivf_flat_numpy | 1024 | 8 | 1 |  | 0.950 | 1.088 | 919.5 | 539 | 492 | - |
| lakehouse_ivf_flat_numpy | 1024 | 8 | 2 |  | 0.950 | 1.147 | 1743.1 | 539 | 492 | - |
| lakehouse_ivf_flat_numpy | 1024 | 8 | 4 |  | 0.950 | 1.152 | 3473.5 | 542 | 492 | - |
| lakehouse_ivf_flat_numpy | 1024 | 8 | 8 |  | 0.950 | 1.149 | 6962.3 | 544 | 492 | - |
| lakehouse_ivf_flat_numpy | 1024 | 8 | 16 |  | 0.950 | 1.149 | 13925.0 | 542 | 492 | - |
| lakehouse_ivf_flat_numpy | 1024 | 16 | 1 |  | 0.980 | 0.841 | 1188.9 | 873 | 871 | - |
| lakehouse_ivf_flat_numpy | 1024 | 16 | 2 |  | 0.980 | 0.856 | 2336.5 | 873 | 871 | - |
| lakehouse_ivf_flat_numpy | 1024 | 16 | 4 |  | 0.980 | 0.856 | 4675.6 | 877 | 871 | - |
| lakehouse_ivf_flat_numpy | 1024 | 16 | 8 |  | 0.980 | 0.850 | 9417.0 | 880 | 870 | - |
| lakehouse_ivf_flat_numpy | 1024 | 16 | 16 |  | 0.980 | 0.853 | 18749.2 | 879 | 870 | - |
| lakehouse_ivf_flat_numpy | 1024 | 32 | 1 |  | 0.990 | 0.564 | 1773.2 | 1555 | 1577 | - |
| lakehouse_ivf_flat_numpy | 1024 | 32 | 2 |  | 0.990 | 0.584 | 3426.8 | 1555 | 1577 | - |
| lakehouse_ivf_flat_numpy | 1024 | 32 | 4 |  | 0.990 | 0.578 | 6917.0 | 1557 | 1577 | - |
| lakehouse_ivf_flat_numpy | 1024 | 32 | 8 |  | 0.990 | 0.575 | 13924.9 | 1563 | 1576 | - |
| lakehouse_ivf_flat_numpy | 1024 | 32 | 16 |  | 0.990 | 0.581 | 27556.8 | 1562 | 1576 | - |
| lakehouse_ivf_flat_numpy | 1024 | 64 | 1 |  | 0.996 | 0.302 | 3313.4 | 2950 | 2826 | - |
| lakehouse_ivf_flat_numpy | 1024 | 64 | 2 |  | 0.996 | 0.310 | 6452.5 | 2950 | 2826 | - |
| lakehouse_ivf_flat_numpy | 1024 | 64 | 4 |  | 0.996 | 0.308 | 12968.0 | 2954 | 2826 | - |
| lakehouse_ivf_flat_numpy | 1024 | 64 | 8 |  | 0.996 | 0.307 | 26089.3 | 2962 | 2826 | - |
| lakehouse_ivf_flat_numpy | 1024 | 64 | 16 |  | 0.996 | 0.305 | 52390.8 | 2958 | 2826 | - |
| lakehouse_ivf_flat_numpy | 1024 | 128 | 1 |  | 0.998 | 0.161 | 6206.0 | 5865 | 4687 | - |
| lakehouse_ivf_flat_numpy | 1024 | 128 | 2 |  | 0.998 | 0.164 | 12158.9 | 5865 | 4687 | - |
| lakehouse_ivf_flat_numpy | 1024 | 128 | 4 |  | 0.998 | 0.165 | 24310.5 | 5874 | 4687 | - |
| lakehouse_ivf_flat_numpy | 1024 | 128 | 8 |  | 0.998 | 0.164 | 48754.2 | 5882 | 4686 | - |
| lakehouse_ivf_flat_numpy | 1024 | 128 | 16 |  | 0.998 | 0.164 | 97385.3 | 5875 | 4686 | - |
| lakehouse_ivf_flat_numpy | 1024 | 256 | 1 |  | 1.000 | 0.105 | 9550.6 | 11911 | 6286 | - |
| lakehouse_ivf_flat_numpy | 1024 | 256 | 2 |  | 1.000 | 0.107 | 18754.9 | 11911 | 6286 | - |
| lakehouse_ivf_flat_numpy | 1024 | 256 | 4 |  | 1.000 | 0.106 | 37673.0 | 11930 | 6285 | - |
| lakehouse_ivf_flat_numpy | 1024 | 256 | 8 |  | 1.000 | 0.106 | 75511.0 | 11931 | 6286 | - |
| lakehouse_ivf_flat_numpy | 1024 | 256 | 16 |  | 1.000 | 0.106 | 150929.2 | 11928 | 6284 | - |

## Average build time within recall range (s)

| recall | lakehouse_ivf_flat_cuvs_gpu_search | lakehouse_ivf_flat_numpy |
|---|---:|---:|
| 80–90% | 229 | 955 |
| 90–95% | - | 718 |
| 95–99% | 247 | 955 |
| ≥ 99% | 223 | 837 |

## Average QPS within recall range (throughput plot)

| recall | lakehouse_ivf_flat_cuvs_gpu_search | lakehouse_ivf_flat_numpy |
|---|---:|---:|
| 80–90% | 753.6 | 1.7 |
| 90–95% | - | 1.5 |
| 95–99% | 737.7 | 1.1 |
| ≥ 99% | 613.1 | 0.4 |

## Average latency within recall range, ms (latency plot)

| recall | lakehouse_ivf_flat_cuvs_gpu_search | lakehouse_ivf_flat_numpy |
|---|---:|---:|
| 80–90% | - | 686.9 |
| 90–95% | - | 773.3 |
| 95–99% | 5.5 | 996.4 |
| ≥ 99% | 5.7 | 3578.8 |

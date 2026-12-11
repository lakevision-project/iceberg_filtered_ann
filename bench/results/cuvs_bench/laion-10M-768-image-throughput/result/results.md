# laion-10M-768-image-throughput: lakehouse-ann on cuVS Bench

k=10, batch size 10, 50 published held-out LAION image queries (image-to-image), PLAIN + IFVR tables on MinIO at 127.0.0.1:9000, NVIDIA/cuvs cuvs_bench @ 8e47c3f

## Builds

| index | build s | files | rows | index MB | data GB |
|---|---:|---:|---:|---:|---:|
| lakehouse_ivf_flat_cuvs.n_clusters128.layoutplain | 204 | 50 | 10,000,000 | 60 | 30.8 |
| lakehouse_ivf_flat_cuvs.n_clusters256.layoutplain | 205 | 50 | 10,000,000 | 80 | 30.8 |
| lakehouse_ivf_flat_cuvs.n_clusters512.layoutplain | 136 | 50 | 10,000,000 | 120 | 30.8 |
| lakehouse_ivf_flat_cuvs.n_clusters1024.layoutplain | 240 | 50 | 10,000,000 | 198 | 30.8 |
| lakehouse_ivf_flat_cuvs_gpu_search.n_clusters128.layoutplain | 229 | 50 | 10,000,000 | 60 | 30.8 |
| lakehouse_ivf_flat_cuvs_gpu_search.n_clusters256.layoutplain | 228 | 50 | 10,000,000 | 80 | 30.8 |
| lakehouse_ivf_flat_cuvs_gpu_search.n_clusters512.layoutplain | 159 | 50 | 10,000,000 | 120 | 30.8 |
| lakehouse_ivf_flat_cuvs_gpu_search.n_clusters1024.layoutplain | 265 | 50 | 10,000,000 | 198 | 30.8 |

## Search points

| algorithm | n_clusters | nprobe | threads | recall@10 | QPS | latency ms | MB/query | requests/query | GPU load s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| lakehouse_ivf_flat_cuvs | 128 | 1 | 4 | 0.768 | 1.404 | 28490.6 | 360 | 150 | - |
| lakehouse_ivf_flat_cuvs | 128 | 2 | 4 | 0.906 | 1.069 | 37435.6 | 660 | 199 | - |
| lakehouse_ivf_flat_cuvs | 128 | 4 | 4 | 0.970 | 0.795 | 50335.7 | 1254 | 296 | - |
| lakehouse_ivf_flat_cuvs | 128 | 8 | 4 | 0.990 | 0.436 | 91820.6 | 2431 | 479 | - |
| lakehouse_ivf_flat_cuvs | 128 | 16 | 4 | 0.996 | 0.191 | 209404.8 | 4716 | 806 | - |
| lakehouse_ivf_flat_cuvs | 128 | 32 | 4 | 1.000 | 0.099 | 402546.5 | 9140 | 1304 | - |
| lakehouse_ivf_flat_cuvs | 256 | 1 | 4 | 0.728 | 1.980 | 20199.6 | 238 | 150 | - |
| lakehouse_ivf_flat_cuvs | 256 | 2 | 4 | 0.876 | 1.707 | 23437.2 | 396 | 200 | - |
| lakehouse_ivf_flat_cuvs | 256 | 4 | 4 | 0.956 | 1.496 | 26743.3 | 705 | 298 | - |
| lakehouse_ivf_flat_cuvs | 256 | 8 | 4 | 0.984 | 1.221 | 32755.2 | 1304 | 489 | - |
| lakehouse_ivf_flat_cuvs | 256 | 16 | 4 | 0.992 | 0.568 | 70392.8 | 2498 | 850 | - |
| lakehouse_ivf_flat_cuvs | 256 | 32 | 4 | 0.996 | 0.228 | 175710.9 | 4831 | 1491 | - |
| lakehouse_ivf_flat_cuvs | 256 | 64 | 4 | 1.000 | 0.122 | 328254.5 | 9281 | 2450 | - |
| lakehouse_ivf_flat_cuvs | 512 | 1 | 4 | 0.692 | 2.069 | 19329.6 | 202 | 150 | - |
| lakehouse_ivf_flat_cuvs | 512 | 2 | 4 | 0.852 | 1.709 | 23404.4 | 284 | 200 | - |
| lakehouse_ivf_flat_cuvs | 512 | 4 | 4 | 0.926 | 1.462 | 27368.8 | 444 | 299 | - |
| lakehouse_ivf_flat_cuvs | 512 | 8 | 4 | 0.964 | 1.191 | 33573.4 | 761 | 493 | - |
| lakehouse_ivf_flat_cuvs | 512 | 16 | 4 | 0.984 | 0.889 | 45017.1 | 1382 | 868 | - |
| lakehouse_ivf_flat_cuvs | 512 | 32 | 4 | 0.994 | 0.446 | 89655.2 | 2616 | 1562 | - |
| lakehouse_ivf_flat_cuvs | 512 | 64 | 4 | 0.996 | 0.206 | 194507.5 | 5070 | 2726 | - |
| lakehouse_ivf_flat_cuvs | 512 | 128 | 4 | 0.998 | 0.122 | 328084.9 | 9842 | 4265 | - |
| lakehouse_ivf_flat_cuvs | 1024 | 1 | 4 | 0.590 | 2.042 | 19590.1 | 241 | 150 | - |
| lakehouse_ivf_flat_cuvs | 1024 | 2 | 4 | 0.756 | 1.750 | 22859.1 | 283 | 200 | - |
| lakehouse_ivf_flat_cuvs | 1024 | 4 | 4 | 0.888 | 1.457 | 27459.4 | 365 | 299 | - |
| lakehouse_ivf_flat_cuvs | 1024 | 8 | 4 | 0.942 | 1.150 | 34788.3 | 531 | 493 | - |
| lakehouse_ivf_flat_cuvs | 1024 | 16 | 4 | 0.970 | 0.858 | 46615.0 | 860 | 872 | - |
| lakehouse_ivf_flat_cuvs | 1024 | 32 | 4 | 0.982 | 0.579 | 69106.3 | 1526 | 1587 | - |
| lakehouse_ivf_flat_cuvs | 1024 | 64 | 4 | 0.994 | 0.314 | 127465.2 | 2891 | 2853 | - |
| lakehouse_ivf_flat_cuvs | 1024 | 128 | 4 | 0.998 | 0.165 | 241765.4 | 5711 | 4755 | - |
| lakehouse_ivf_flat_cuvs | 1024 | 256 | 4 | 1.000 | 0.106 | 376743.0 | 11602 | 6452 | - |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 1 | 1 | 0.768 | 1408.387 | 7.1 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 1 | 2 | 0.768 | 561.527 | 35.6 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 1 | 4 | 0.768 | 441.250 | 90.7 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 1 | 8 | 0.768 | 433.063 | 184.7 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 2 | 1 | 0.906 | 1183.018 | 8.5 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 2 | 2 | 0.906 | 427.904 | 46.7 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 2 | 4 | 0.906 | 344.790 | 116.0 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 2 | 8 | 0.906 | 366.750 | 218.1 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 4 | 1 | 0.970 | 1192.118 | 8.4 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 4 | 2 | 0.970 | 378.737 | 52.8 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 4 | 4 | 0.970 | 329.434 | 121.4 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 4 | 8 | 0.970 | 307.528 | 260.1 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 8 | 1 | 0.990 | 1143.245 | 8.7 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 8 | 2 | 0.990 | 455.940 | 43.9 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 8 | 4 | 0.990 | 381.343 | 104.9 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 8 | 8 | 0.990 | 377.003 | 212.2 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 16 | 1 | 0.996 | 958.998 | 10.4 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 16 | 2 | 0.996 | 370.069 | 54.0 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 16 | 4 | 0.996 | 317.971 | 125.8 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 16 | 8 | 0.996 | 331.777 | 241.1 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 32 | 1 | 1.000 | 520.923 | 19.2 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 32 | 2 | 1.000 | 439.279 | 45.5 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 32 | 4 | 1.000 | 232.575 | 172.0 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 128 | 32 | 8 | 1.000 | 327.697 | 244.1 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 1 | 1 | 0.728 | 1397.753 | 7.2 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 1 | 2 | 0.728 | 459.492 | 43.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 1 | 4 | 0.728 | 344.705 | 116.0 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 1 | 8 | 0.728 | 200.774 | 398.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 2 | 1 | 0.876 | 1047.167 | 9.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 2 | 2 | 0.876 | 325.496 | 61.4 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 2 | 4 | 0.876 | 276.615 | 144.6 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 2 | 8 | 0.876 | 210.193 | 380.6 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 4 | 1 | 0.956 | 1024.514 | 9.8 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 4 | 2 | 0.956 | 274.058 | 73.0 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 4 | 4 | 0.956 | 275.725 | 145.1 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 4 | 8 | 0.956 | 290.950 | 275.0 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 8 | 1 | 0.984 | 1009.589 | 9.9 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 8 | 2 | 0.984 | 280.955 | 71.2 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 8 | 4 | 0.984 | 273.054 | 146.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 8 | 8 | 0.984 | 283.787 | 281.9 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 16 | 1 | 0.992 | 977.554 | 10.2 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 16 | 2 | 0.992 | 288.407 | 69.3 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 16 | 4 | 0.992 | 263.729 | 151.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 16 | 8 | 0.992 | 301.090 | 265.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 32 | 1 | 0.996 | 942.031 | 10.6 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 32 | 2 | 0.996 | 430.211 | 46.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 32 | 4 | 0.996 | 259.720 | 154.0 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 32 | 8 | 0.996 | 279.725 | 286.0 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 64 | 1 | 1.000 | 392.765 | 25.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 64 | 2 | 1.000 | 162.784 | 122.9 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 64 | 4 | 1.000 | 251.150 | 159.3 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 256 | 64 | 8 | 1.000 | 247.148 | 323.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 1 | 1 | 0.692 | 1141.988 | 8.8 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 1 | 2 | 0.692 | 245.356 | 81.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 1 | 4 | 0.692 | 321.199 | 124.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 1 | 8 | 0.692 | 293.727 | 272.4 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 2 | 1 | 0.852 | 829.554 | 12.1 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 2 | 2 | 0.852 | 244.110 | 81.9 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 2 | 4 | 0.852 | 236.852 | 168.9 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 2 | 8 | 0.852 | 228.238 | 350.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 4 | 1 | 0.926 | 805.450 | 12.4 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 4 | 2 | 0.926 | 264.673 | 75.6 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 4 | 4 | 0.926 | 215.636 | 185.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 4 | 8 | 0.926 | 239.701 | 333.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 8 | 1 | 0.964 | 786.556 | 12.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 8 | 2 | 0.964 | 244.360 | 81.8 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 8 | 4 | 0.964 | 283.889 | 140.9 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 8 | 8 | 0.964 | 220.564 | 362.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 16 | 1 | 0.984 | 534.460 | 18.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 16 | 2 | 0.984 | 272.867 | 73.3 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 16 | 4 | 0.984 | 187.276 | 213.6 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 16 | 8 | 0.984 | 207.460 | 385.6 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 32 | 1 | 0.994 | 736.554 | 13.6 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 32 | 2 | 0.994 | 226.093 | 88.5 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 32 | 4 | 0.994 | 238.728 | 167.6 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 32 | 8 | 0.994 | 218.471 | 366.2 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 64 | 1 | 0.996 | 708.270 | 14.1 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 64 | 2 | 0.996 | 215.509 | 92.8 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 64 | 4 | 0.996 | 207.527 | 192.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 64 | 8 | 0.996 | 198.638 | 402.7 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 128 | 1 | 0.998 | 371.045 | 27.0 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 128 | 2 | 0.998 | 223.269 | 89.6 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 128 | 4 | 0.998 | 206.894 | 193.3 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 512 | 128 | 8 | 0.998 | 111.328 | 718.6 | - | - | 24 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 1 | 1 | 0.590 | 861.806 | 11.6 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 1 | 2 | 0.590 | 251.300 | 79.6 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 1 | 4 | 0.590 | 223.465 | 179.0 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 1 | 8 | 0.590 | 212.197 | 377.0 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 2 | 1 | 0.756 | 629.765 | 15.9 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 2 | 2 | 0.756 | 180.513 | 110.8 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 2 | 4 | 0.756 | 178.358 | 224.3 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 2 | 8 | 0.756 | 168.060 | 476.0 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 4 | 1 | 0.888 | 590.699 | 16.9 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 4 | 2 | 0.888 | 180.779 | 110.6 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 4 | 4 | 0.888 | 141.455 | 282.8 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 4 | 8 | 0.888 | 115.001 | 695.6 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 8 | 1 | 0.942 | 589.018 | 17.0 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 8 | 2 | 0.942 | 170.201 | 117.5 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 8 | 4 | 0.942 | 158.152 | 252.9 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 8 | 8 | 0.942 | 147.250 | 543.3 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 16 | 1 | 0.970 | 415.091 | 24.1 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 16 | 2 | 0.970 | 172.359 | 116.0 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 16 | 4 | 0.970 | 163.121 | 245.2 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 16 | 8 | 0.970 | 159.311 | 502.2 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 32 | 1 | 0.982 | 553.065 | 18.1 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 32 | 2 | 0.982 | 157.250 | 127.2 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 32 | 4 | 0.982 | 163.320 | 244.9 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 32 | 8 | 0.982 | 148.723 | 537.9 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 64 | 1 | 0.994 | 541.871 | 18.5 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 64 | 2 | 0.994 | 165.823 | 120.6 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 64 | 4 | 0.994 | 158.943 | 251.7 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 64 | 8 | 0.994 | 136.768 | 584.9 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 128 | 1 | 0.998 | 522.492 | 19.1 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 128 | 2 | 0.998 | 164.308 | 121.7 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 128 | 4 | 0.998 | 154.518 | 258.9 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 128 | 8 | 0.998 | 141.520 | 565.3 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 256 | 1 | 1.000 | 345.983 | 28.9 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 256 | 2 | 1.000 | 175.488 | 114.0 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 256 | 4 | 1.000 | 140.683 | 284.3 | - | - | 25 |
| lakehouse_ivf_flat_cuvs_gpu_search | 1024 | 256 | 8 | 1.000 | 143.860 | 556.1 | - | - | 25 |

## Average build time within recall range (s)

| recall | lakehouse_ivf_flat_cuvs | lakehouse_ivf_flat_cuvs_gpu_search |
|---|---:|---:|
| 80–90% | 170 | - |
| 90–95% | - | - |
| 95–99% | 205 | 229 |
| ≥ 99% | 198 | 236 |

## Average QPS within recall range (throughput plot)

| recall | lakehouse_ivf_flat_cuvs | lakehouse_ivf_flat_cuvs_gpu_search |
|---|---:|---:|
| 80–90% | 1.7 | - |
| 90–95% | - | - |
| 95–99% | 1.4 | 1192.1 |
| ≥ 99% | 0.3 | 824.6 |

## Average latency within recall range, ms (latency plot)

| recall | lakehouse_ivf_flat_cuvs | lakehouse_ivf_flat_cuvs_gpu_search |
|---|---:|---:|
| 80–90% | 23420.8 | - |
| 90–95% | - | - |
| 95–99% | 29749.3 | 8.4 |
| ≥ 99% | 181155.7 | 13.5 |

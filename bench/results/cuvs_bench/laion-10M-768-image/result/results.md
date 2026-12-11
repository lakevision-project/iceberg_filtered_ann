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
| lakehouse_ivf_pq_cuvs.n_clusters128.layoutplain.pq_subspaces96 | 565 | 50 | 10,000,000 | 60 | 999 | 30.8 |
| lakehouse_ivf_pq_cuvs.n_clusters256.layoutplain.pq_subspaces96 | 585 | 50 | 10,000,000 | 80 | 999 | 30.8 |
| lakehouse_ivf_pq_cuvs.n_clusters512.layoutplain.pq_subspaces96 | 638 | 50 | 10,000,000 | 120 | 999 | 30.8 |
| lakehouse_ivf_pq_cuvs.n_clusters1024.layoutplain.pq_subspaces96 | 657 | 50 | 10,000,000 | 198 | 1000 | 30.8 |

## Search points

| algorithm | n_clusters | nprobe | pq_rerank | recall@10 | QPS | p50 ms | MB/query | requests/query |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| lakehouse_ivf_flat_cuvs | 128 | 1 |  | 0.768 | 1.186 | 778 | 357 | 150 |
| lakehouse_ivf_flat_cuvs | 128 | 2 |  | 0.906 | 0.873 | 1125 | 650 | 199 |
| lakehouse_ivf_flat_cuvs | 128 | 4 |  | 0.970 | 0.696 | 1415 | 1238 | 296 |
| lakehouse_ivf_flat_cuvs | 128 | 8 |  | 0.990 | 0.397 | 2513 | 2409 | 479 |
| lakehouse_ivf_flat_cuvs | 128 | 16 |  | 0.996 | 0.197 | 5164 | 4683 | 806 |
| lakehouse_ivf_flat_cuvs | 128 | 32 |  | 1.000 | 0.105 | 9699 | 9096 | 1304 |
| lakehouse_ivf_flat_cuvs | 256 | 1 |  | 0.728 | 1.679 | 578 | 235 | 150 |
| lakehouse_ivf_flat_cuvs | 256 | 2 |  | 0.876 | 1.414 | 680 | 389 | 200 |
| lakehouse_ivf_flat_cuvs | 256 | 4 |  | 0.956 | 1.303 | 772 | 694 | 298 |
| lakehouse_ivf_flat_cuvs | 256 | 8 |  | 0.984 | 1.125 | 880 | 1287 | 489 |
| lakehouse_ivf_flat_cuvs | 256 | 16 |  | 0.992 | 0.551 | 1804 | 2477 | 850 |
| lakehouse_ivf_flat_cuvs | 256 | 32 |  | 0.996 | 0.233 | 4353 | 4798 | 1491 |
| lakehouse_ivf_flat_cuvs | 256 | 64 |  | 1.000 | 0.125 | 7968 | 9236 | 2450 |
| lakehouse_ivf_flat_cuvs | 512 | 1 |  | 0.692 | 1.758 | 568 | 200 | 150 |
| lakehouse_ivf_flat_cuvs | 512 | 2 |  | 0.852 | 1.495 | 673 | 280 | 200 |
| lakehouse_ivf_flat_cuvs | 512 | 4 |  | 0.926 | 1.307 | 769 | 437 | 299 |
| lakehouse_ivf_flat_cuvs | 512 | 8 |  | 0.964 | 1.115 | 910 | 748 | 493 |
| lakehouse_ivf_flat_cuvs | 512 | 16 |  | 0.984 | 0.832 | 1199 | 1362 | 868 |
| lakehouse_ivf_flat_cuvs | 512 | 32 |  | 0.994 | 0.447 | 2225 | 2590 | 1563 |
| lakehouse_ivf_flat_cuvs | 512 | 64 |  | 0.996 | 0.201 | 5029 | 5031 | 2726 |
| lakehouse_ivf_flat_cuvs | 512 | 128 |  | 0.998 | 0.121 | 8333 | 9790 | 4266 |
| lakehouse_ivf_flat_cuvs | 1024 | 1 |  | 0.590 | 1.762 | 568 | 240 | 150 |
| lakehouse_ivf_flat_cuvs | 1024 | 2 |  | 0.756 | 1.385 | 679 | 281 | 200 |
| lakehouse_ivf_flat_cuvs | 1024 | 4 |  | 0.888 | 1.222 | 779 | 362 | 299 |
| lakehouse_ivf_flat_cuvs | 1024 | 8 |  | 0.942 | 0.992 | 941 | 524 | 493 |
| lakehouse_ivf_flat_cuvs | 1024 | 16 |  | 0.970 | 0.797 | 1227 | 846 | 872 |
| lakehouse_ivf_flat_cuvs | 1024 | 32 |  | 0.982 | 0.519 | 1822 | 1503 | 1588 |
| lakehouse_ivf_flat_cuvs | 1024 | 64 |  | 0.994 | 0.293 | 3193 | 2857 | 2853 |
| lakehouse_ivf_flat_cuvs | 1024 | 128 |  | 0.998 | 0.152 | 6365 | 5663 | 4757 |
| lakehouse_ivf_flat_cuvs | 1024 | 256 |  | 1.000 | 0.101 | 9929 | 11533 | 6462 |
| lakehouse_ivf_flat_numpy | 128 | 1 |  | 0.734 | 1.251 | 739 | 350 | 150 |
| lakehouse_ivf_flat_numpy | 128 | 2 |  | 0.872 | 0.902 | 1039 | 640 | 199 |
| lakehouse_ivf_flat_numpy | 128 | 4 |  | 0.948 | 0.723 | 1350 | 1212 | 296 |
| lakehouse_ivf_flat_numpy | 128 | 8 |  | 0.986 | 0.414 | 2415 | 2347 | 478 |
| lakehouse_ivf_flat_numpy | 128 | 16 |  | 0.998 | 0.193 | 5242 | 4568 | 806 |
| lakehouse_ivf_flat_numpy | 128 | 32 |  | 1.000 | 0.103 | 9877 | 8848 | 1309 |
| lakehouse_ivf_flat_numpy | 256 | 1 |  | 0.730 | 1.655 | 598 | 232 | 150 |
| lakehouse_ivf_flat_numpy | 256 | 2 |  | 0.876 | 1.386 | 713 | 381 | 200 |
| lakehouse_ivf_flat_numpy | 256 | 4 |  | 0.942 | 1.252 | 800 | 672 | 297 |
| lakehouse_ivf_flat_numpy | 256 | 8 |  | 0.980 | 1.046 | 930 | 1241 | 488 |
| lakehouse_ivf_flat_numpy | 256 | 16 |  | 0.994 | 0.507 | 1977 | 2380 | 850 |
| lakehouse_ivf_flat_numpy | 256 | 32 |  | 0.998 | 0.228 | 4454 | 4603 | 1495 |
| lakehouse_ivf_flat_numpy | 256 | 64 |  | 1.000 | 0.125 | 8071 | 8886 | 2455 |
| lakehouse_ivf_flat_numpy | 512 | 1 |  | 0.632 | 1.745 | 572 | 201 | 150 |
| lakehouse_ivf_flat_numpy | 512 | 2 |  | 0.808 | 1.469 | 680 | 280 | 200 |
| lakehouse_ivf_flat_numpy | 512 | 4 |  | 0.910 | 1.303 | 769 | 434 | 298 |
| lakehouse_ivf_flat_numpy | 512 | 8 |  | 0.962 | 1.110 | 903 | 739 | 492 |
| lakehouse_ivf_flat_numpy | 512 | 16 |  | 0.986 | 0.803 | 1247 | 1339 | 866 |
| lakehouse_ivf_flat_numpy | 512 | 32 |  | 0.996 | 0.395 | 2534 | 2543 | 1558 |
| lakehouse_ivf_flat_numpy | 512 | 64 |  | 0.998 | 0.204 | 4950 | 4936 | 2731 |
| lakehouse_ivf_flat_numpy | 512 | 128 |  | 1.000 | 0.122 | 8321 | 9657 | 4255 |
| lakehouse_ivf_flat_numpy | 1024 | 1 |  | 0.600 | 1.737 | 574 | 244 | 150 |
| lakehouse_ivf_flat_numpy | 1024 | 2 |  | 0.768 | 1.479 | 676 | 288 | 200 |
| lakehouse_ivf_flat_numpy | 1024 | 4 |  | 0.862 | 1.275 | 784 | 373 | 298 |
| lakehouse_ivf_flat_numpy | 1024 | 8 |  | 0.950 | 1.088 | 924 | 539 | 492 |
| lakehouse_ivf_flat_numpy | 1024 | 16 |  | 0.980 | 0.830 | 1217 | 873 | 871 |
| lakehouse_ivf_flat_numpy | 1024 | 32 |  | 0.990 | 0.547 | 1827 | 1555 | 1577 |
| lakehouse_ivf_flat_numpy | 1024 | 64 |  | 0.996 | 0.279 | 3590 | 2950 | 2826 |
| lakehouse_ivf_flat_numpy | 1024 | 128 |  | 0.998 | 0.162 | 6205 | 5865 | 4687 |
| lakehouse_ivf_flat_numpy | 1024 | 256 |  | 1.000 | 0.103 | 9764 | 11911 | 6286 |
| lakehouse_ivf_pq_cuvs | 128 | 2 | 10 | 0.658 | 1.794 | 561 | 124 | 248 |
| lakehouse_ivf_pq_cuvs | 128 | 2 | 50 | 0.892 | 1.328 | 718 | 127 | 281 |
| lakehouse_ivf_pq_cuvs | 128 | 2 | 200 | 0.906 | 0.985 | 940 | 160 | 356 |
| lakehouse_ivf_pq_cuvs | 128 | 4 | 10 | 0.688 | 1.370 | 692 | 157 | 316 |
| lakehouse_ivf_pq_cuvs | 128 | 4 | 50 | 0.954 | 1.118 | 859 | 160 | 350 |
| lakehouse_ivf_pq_cuvs | 128 | 4 | 200 | 0.970 | 0.897 | 1080 | 191 | 430 |
| lakehouse_ivf_pq_cuvs | 128 | 8 | 10 | 0.692 | 0.979 | 945 | 243 | 400 |
| lakehouse_ivf_pq_cuvs | 128 | 8 | 50 | 0.974 | 0.872 | 1109 | 246 | 434 |
| lakehouse_ivf_pq_cuvs | 128 | 8 | 200 | 0.990 | 0.707 | 1346 | 276 | 516 |
| lakehouse_ivf_pq_cuvs | 128 | 16 | 10 | 0.692 | 0.679 | 1394 | 449 | 439 |
| lakehouse_ivf_pq_cuvs | 128 | 16 | 50 | 0.980 | 0.609 | 1562 | 451 | 473 |
| lakehouse_ivf_pq_cuvs | 128 | 16 | 200 | 0.996 | 0.523 | 1798 | 481 | 556 |
| lakehouse_ivf_pq_cuvs | 128 | 32 | 10 | 0.692 | 0.420 | 2270 | 800 | 320 |
| lakehouse_ivf_pq_cuvs | 128 | 32 | 50 | 0.984 | 0.395 | 2421 | 803 | 354 |
| lakehouse_ivf_pq_cuvs | 128 | 32 | 200 | 1.000 | 0.356 | 2657 | 833 | 437 |
| lakehouse_ivf_pq_cuvs | 256 | 2 | 10 | 0.664 | 1.656 | 568 | 135 | 248 |
| lakehouse_ivf_pq_cuvs | 256 | 2 | 50 | 0.860 | 1.316 | 720 | 140 | 278 |
| lakehouse_ivf_pq_cuvs | 256 | 2 | 200 | 0.876 | 1.046 | 919 | 175 | 329 |
| lakehouse_ivf_pq_cuvs | 256 | 4 | 10 | 0.692 | 1.362 | 698 | 159 | 317 |
| lakehouse_ivf_pq_cuvs | 256 | 4 | 50 | 0.936 | 1.127 | 856 | 163 | 348 |
| lakehouse_ivf_pq_cuvs | 256 | 4 | 200 | 0.956 | 0.882 | 1077 | 196 | 408 |
| lakehouse_ivf_pq_cuvs | 256 | 8 | 10 | 0.700 | 1.017 | 941 | 228 | 407 |
| lakehouse_ivf_pq_cuvs | 256 | 8 | 50 | 0.964 | 0.881 | 1095 | 232 | 438 |
| lakehouse_ivf_pq_cuvs | 256 | 8 | 200 | 0.984 | 0.725 | 1317 | 264 | 502 |
| lakehouse_ivf_pq_cuvs | 256 | 16 | 10 | 0.696 | 0.680 | 1391 | 406 | 459 |
| lakehouse_ivf_pq_cuvs | 256 | 16 | 50 | 0.972 | 0.613 | 1552 | 410 | 490 |
| lakehouse_ivf_pq_cuvs | 256 | 16 | 200 | 0.992 | 0.534 | 1767 | 441 | 555 |
| lakehouse_ivf_pq_cuvs | 256 | 32 | 10 | 0.696 | 0.410 | 2246 | 732 | 368 |
| lakehouse_ivf_pq_cuvs | 256 | 32 | 50 | 0.974 | 0.393 | 2393 | 735 | 399 |
| lakehouse_ivf_pq_cuvs | 256 | 32 | 200 | 0.996 | 0.368 | 2607 | 767 | 465 |
| lakehouse_ivf_pq_cuvs | 256 | 64 | 10 | 0.696 | 0.241 | 3901 | 1022 | 196 |
| lakehouse_ivf_pq_cuvs | 256 | 64 | 50 | 0.976 | 0.236 | 4053 | 1026 | 227 |
| lakehouse_ivf_pq_cuvs | 256 | 64 | 200 | 1.000 | 0.223 | 4258 | 1057 | 293 |
| lakehouse_ivf_pq_cuvs | 512 | 2 | 10 | 0.650 | 1.686 | 583 | 170 | 249 |
| lakehouse_ivf_pq_cuvs | 512 | 2 | 50 | 0.842 | 1.265 | 740 | 174 | 276 |
| lakehouse_ivf_pq_cuvs | 512 | 2 | 200 | 0.850 | 1.019 | 913 | 203 | 315 |
| lakehouse_ivf_pq_cuvs | 512 | 4 | 10 | 0.676 | 1.365 | 700 | 189 | 319 |
| lakehouse_ivf_pq_cuvs | 512 | 4 | 50 | 0.916 | 1.055 | 858 | 193 | 348 |
| lakehouse_ivf_pq_cuvs | 512 | 4 | 200 | 0.926 | 0.915 | 1049 | 220 | 397 |
| lakehouse_ivf_pq_cuvs | 512 | 8 | 10 | 0.684 | 1.020 | 930 | 250 | 409 |
| lakehouse_ivf_pq_cuvs | 512 | 8 | 50 | 0.952 | 0.833 | 1092 | 254 | 438 |
| lakehouse_ivf_pq_cuvs | 512 | 8 | 200 | 0.964 | 0.735 | 1286 | 280 | 492 |
| lakehouse_ivf_pq_cuvs | 512 | 16 | 10 | 0.688 | 0.704 | 1360 | 411 | 471 |
| lakehouse_ivf_pq_cuvs | 512 | 16 | 50 | 0.970 | 0.614 | 1527 | 415 | 500 |
| lakehouse_ivf_pq_cuvs | 512 | 16 | 200 | 0.984 | 0.535 | 1712 | 440 | 556 |
| lakehouse_ivf_pq_cuvs | 512 | 32 | 10 | 0.690 | 0.433 | 2163 | 723 | 393 |
| lakehouse_ivf_pq_cuvs | 512 | 32 | 50 | 0.980 | 0.404 | 2328 | 727 | 422 |
| lakehouse_ivf_pq_cuvs | 512 | 32 | 200 | 0.994 | 0.375 | 2533 | 753 | 479 |
| lakehouse_ivf_pq_cuvs | 512 | 64 | 10 | 0.690 | 0.249 | 3771 | 1031 | 218 |
| lakehouse_ivf_pq_cuvs | 512 | 64 | 50 | 0.980 | 0.242 | 3890 | 1035 | 247 |
| lakehouse_ivf_pq_cuvs | 512 | 64 | 200 | 0.996 | 0.228 | 4110 | 1060 | 304 |
| lakehouse_ivf_pq_cuvs | 512 | 128 | 10 | 0.690 | 0.136 | 6936 | 1113 | 160 |
| lakehouse_ivf_pq_cuvs | 512 | 128 | 50 | 0.980 | 0.133 | 7067 | 1117 | 189 |
| lakehouse_ivf_pq_cuvs | 512 | 128 | 200 | 0.998 | 0.130 | 7270 | 1142 | 246 |
| lakehouse_ivf_pq_cuvs | 1024 | 2 | 10 | 0.580 | 1.654 | 594 | 246 | 249 |
| lakehouse_ivf_pq_cuvs | 1024 | 2 | 50 | 0.754 | 1.237 | 754 | 249 | 275 |
| lakehouse_ivf_pq_cuvs | 1024 | 2 | 200 | 0.754 | 0.978 | 915 | 266 | 307 |
| lakehouse_ivf_pq_cuvs | 1024 | 4 | 10 | 0.648 | 1.321 | 715 | 264 | 320 |
| lakehouse_ivf_pq_cuvs | 1024 | 4 | 50 | 0.874 | 1.085 | 867 | 266 | 348 |
| lakehouse_ivf_pq_cuvs | 1024 | 4 | 200 | 0.882 | 0.912 | 1048 | 283 | 395 |
| lakehouse_ivf_pq_cuvs | 1024 | 8 | 10 | 0.668 | 1.024 | 922 | 319 | 414 |
| lakehouse_ivf_pq_cuvs | 1024 | 8 | 50 | 0.926 | 0.838 | 1078 | 321 | 443 |
| lakehouse_ivf_pq_cuvs | 1024 | 8 | 200 | 0.940 | 0.731 | 1279 | 337 | 495 |
| lakehouse_ivf_pq_cuvs | 1024 | 16 | 10 | 0.674 | 0.731 | 1314 | 470 | 481 |
| lakehouse_ivf_pq_cuvs | 1024 | 16 | 50 | 0.946 | 0.634 | 1470 | 473 | 510 |
| lakehouse_ivf_pq_cuvs | 1024 | 16 | 200 | 0.964 | 0.549 | 1676 | 488 | 565 |
| lakehouse_ivf_pq_cuvs | 1024 | 32 | 10 | 0.678 | 0.463 | 2052 | 772 | 410 |
| lakehouse_ivf_pq_cuvs | 1024 | 32 | 50 | 0.964 | 0.422 | 2224 | 775 | 439 |
| lakehouse_ivf_pq_cuvs | 1024 | 32 | 200 | 0.982 | 0.384 | 2412 | 790 | 495 |
| lakehouse_ivf_pq_cuvs | 1024 | 64 | 10 | 0.680 | 0.269 | 3512 | 1088 | 232 |
| lakehouse_ivf_pq_cuvs | 1024 | 64 | 50 | 0.972 | 0.255 | 3670 | 1091 | 261 |
| lakehouse_ivf_pq_cuvs | 1024 | 64 | 200 | 0.992 | 0.243 | 3850 | 1107 | 317 |
| lakehouse_ivf_pq_cuvs | 1024 | 128 | 10 | 0.680 | 0.146 | 6418 | 1189 | 162 |
| lakehouse_ivf_pq_cuvs | 1024 | 128 | 50 | 0.976 | 0.142 | 6620 | 1192 | 191 |
| lakehouse_ivf_pq_cuvs | 1024 | 128 | 200 | 0.996 | 0.138 | 6793 | 1207 | 247 |
| lakehouse_ivf_pq_cuvs | 1024 | 256 | 10 | 0.680 | 0.076 | 12419 | 1196 | 159 |
| lakehouse_ivf_pq_cuvs | 1024 | 256 | 50 | 0.978 | 0.075 | 12621 | 1198 | 188 |
| lakehouse_ivf_pq_cuvs | 1024 | 256 | 200 | 0.998 | 0.074 | 12794 | 1214 | 244 |

## Average build time within recall range (s)

| recall | lakehouse_ivf_flat_cuvs | lakehouse_ivf_flat_numpy | lakehouse_ivf_pq_cuvs |
|---|---:|---:|---:|
| 80–90% | 170 | 955 | 565 |
| 90–95% | 136 | 955 | 585 |
| 95–99% | 205 | 1033 | 570 |
| ≥ 99% | 198 | 1096 | 570 |

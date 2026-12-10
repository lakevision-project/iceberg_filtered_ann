"""GPU index build with NVIDIA cuVS: drop-in versions of build.kmeans / build.assign.

    build_blob(vectors, n_clusters, gpu=True)
    python -m lakehouse_ann.write index ... --gpu          # also: attach --gpu

Only k-means (cuVS) and the row-to-cluster assignment (CuPy) run on the GPU. The IFVI blob,
the cluster sort and everything a reader sees are unchanged, so a GPU-built
index is an ordinary index that any reader searches on CPU.

cuVS k-means is not bit-identical to build.kmeans (its own k-means++ seeding,
GPU float reduction order), so indexing the same file on CPU and on GPU gives
slightly different clusters. Results are correct either way. Trained on the
same 65,536-row sample, both reach the same recall. By default the GPU trains
on up to 1M rows instead, which covers a whole data file at the recommended
sizes; that costs a fraction of a second and gives better clusters
(docs/cuvs.md).

Needs the `gpu` extra: cuVS and CuPy built for the installed CUDA major version.
"""
from __future__ import annotations

import numpy as np


def available() -> bool:
    """True if cuVS and CuPy import and a CUDA device is visible."""
    try:
        import cupy as cp
        from cuvs.cluster import kmeans  # noqa: F401
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _modules():
    try:
        import cupy as cp
        from cuvs.cluster import kmeans as km
    except ImportError as e:
        raise RuntimeError("the GPU index build needs cuVS and CuPy: "
                           "pip install -e '.[gpu]'") from e
    return cp, km


def kmeans(x: np.ndarray, k: int, *, iters: int = 20, sample: int = 1 << 20, seed: int = 42) -> np.ndarray:
    """build.kmeans on the GPU, trained on up to `sample` rows (build.kmeans: 65,536)."""
    cp, km = _modules()
    rng = np.random.default_rng(seed)
    k = max(1, min(k, len(x)))
    s = x[rng.choice(len(x), sample, replace=False)] if len(x) > sample else x
    # cuVS rejects tol <= 0; a tiny tol keeps the iteration cap as the stopping rule.
    params = km.KMeansParams(n_clusters=k, max_iter=iters, tol=1e-12, init_method="KMeansPlusPlus")
    cent, _, _ = km.fit(params, cp.asarray(np.ascontiguousarray(s, dtype=np.float32)))
    cent = cp.asarray(cent).get().astype(np.float32, copy=False)
    bad = ~np.isfinite(cent).all(axis=1)
    if bad.any():                     # same remedy as build.kmeans for dead centroids
        cent[bad] = s[rng.choice(len(s), int(bad.sum()), replace=False)]
    return cent


def assign(x: np.ndarray, centroids: np.ndarray, chunk: int | None = None) -> np.ndarray:
    """build.assign on the GPU: index of the nearest centroid (L2) for every
    row, `chunk` rows at a time (default: ~256 MB of distances per chunk).

    A float32 GEMM + argmin rather than cuvs kmeans.predict: in cuVS 26.10,
    predict can put a row in a slightly farther cluster depending on which
    other rows share the call."""
    if not len(x):
        return np.empty(0, np.int64)
    cp, _ = _modules()
    c = cp.asarray(np.ascontiguousarray(centroids, dtype=np.float32))
    cc = (c * c).sum(1)
    chunk = chunk or max(1, (256 << 20) // (4 * len(c)))
    out = []
    for i in range(0, len(x), chunk):
        xd = cp.asarray(np.ascontiguousarray(x[i:i + chunk], dtype=np.float32))
        out.append(cp.argmin(cc[None, :] - 2 * (xd @ c.T), axis=1).get())
    return np.concatenate(out).astype(np.int64)

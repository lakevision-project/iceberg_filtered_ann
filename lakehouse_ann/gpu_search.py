"""Vector search on the GPU with cuVS IVF-Flat, over the same per-file IVF indexes.

    from lakehouse_ann.gpu_search import GpuIndex

    gi = GpuIndex.load(tbl, "emb", columns=("id", "region"))   # reads every file once
    gi.search(q, k=10, nprobe=8, row_filter="region = 'r3'")   # pa.Table, like vector_search
    dist, pos = gi.search_batch(Q, k=10, nprobe=8)             # (n, k) arrays for a batch
    gi.take(pos, "id")                                         # row positions -> column values

`load` reads each data file's IFVI index (Puffin or footer) and its vectors
once, and puts them in GPU memory as one cuVS IVF-Flat index per file, with the
file's own centroids and clusters: cuVS probes the `nprobe` clusters nearest the
query and scores their rows exactly, which is what iceberg.vector_search does on
the CPU, so both return the same rows (up to ties). Queries then touch no object
storage at all; a batch of queries is scored by one cuVS call per file.

  index    the stored centroids are written into an empty cuVS index, and
           cuvs ivf_flat.extend puts each row in its nearest centroid's list,
           which is how the stored lists were built (build.assign, gpu.assign).
           Files without an index get a one-list index: an exact scan.
  vectors  with an IFVR runs blob (PLAIN embeddings), the vector bytes are
           fetched as large parallel ranged reads and sliced out directly;
           otherwise the column is read through Parquet.
  deletes  rows removed by positional deletes are left out at load time.
  filters  pyiceberg plans `row_filter` as usual, so pruned files are not
           searched. A file whose residual is not AlwaysTrue is scored exactly
           over its matching rows (a cuVS bitset filter), from the cached
           columns when they hold every filter column, else by reading the
           filter columns from the file.
  streams  a small batch is launch bound (one cuVS call per file), so the
           files are spread over `streams` CUDA streams. cuVS takes its
           search workspace from RMM, and cudaFree serializes streams: set a
           stream-ordered device resource, rmm.mr.CudaAsyncMemoryResource
           (cudaMallocAsync), or the streams do not overlap. RMM's
           PoolMemoryResource overlaps them too, but keeps a free list per
           stream and slows down once many streams have searched.
  batching search_batch holds the GIL while it issues its cuVS calls, so
           threads calling it take turns. Batcher gathers the queries of
           concurrent callers into one search_batch, as cuVS's dynamic
           batching does, so many callers with a query each get the
           throughput of one large batch.

A GpuIndex is a snapshot: it does not see later commits. GPU memory is about
the table's raw vector bytes (rows x dim x 4) plus the centroids.
"""
from __future__ import annotations

import ctypes
import dataclasses
import functools
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from pyiceberg.expressions import AlwaysTrue, BooleanExpression
from pyiceberg.expressions.parser import parse

from .build import embedding_matrix
from .footer import read_index, read_runs
from .format import IndexBlob, ValueRuns
from .search import DISTANCE_COL, SearchConfig, _filter_mask

__all__ = ["Batcher", "GpuIndex"]

_RANGE_GAP = 1 << 20          # merge vector byte runs closer than this into one read
_RANGE_CHUNK = 16 << 20       # and split reads into pieces of at most this size
# Per-file searches overlap on parallel streams while each is small (launch
# bound); once one fills the GPU, overlapping them is slower (H100: above
# about 4k queries x probes per file).
_OVERLAP_WORK = 4096


def _modules():
    try:
        import cupy as cp
        from cuvs.common import Resources
        from cuvs.neighbors import filters, ivf_flat
    except ImportError as e:
        raise RuntimeError("GPU search needs cuVS and CuPy: pip install -e '.[gpu]'") from e
    return cp, Resources, filters, ivf_flat


@functools.cache
def _stream_set():
    """cuvsStreamSet(cuvsResources_t, cudaStream_t) -> cuvsError_t, from the C API."""
    try:
        from libcuvs import load_library
        libs = [lib for lib in load_library() if lib is not None]
    except ImportError:                       # conda: on the loader path
        libs = [ctypes.CDLL("libcuvs_c.so")]
    for lib in libs:
        try:
            fn = lib.cuvsStreamSet
        except AttributeError:
            continue
        fn.argtypes = [ctypes.c_size_t, ctypes.c_void_p]
        fn.restype = ctypes.c_int
        return fn
    raise RuntimeError("cuvsStreamSet not found in libcuvs_c")


@dataclasses.dataclass
class _File:
    path: str
    start: int                    # global position of the file's row 0
    n_rows: int
    n_live: int                   # rows in the cuVS index (deleted rows are not)
    n_clusters: int               # 1 = no stored index, exact scan
    index: object                 # cuvs.neighbors.ivf_flat.Index


@dataclasses.dataclass
class _Host:
    """One data file, read on a loader thread."""
    path: str
    vectors: np.ndarray
    blob: IndexBlob | None
    columns: pa.Table | None
    deleted: np.ndarray | None
    bytes_read: int


def _read_ranges(src, spans: list[tuple[int, int]], threads: int) -> tuple[dict[int, np.ndarray], int]:
    """{range start: bytes} for each (start, end) span, fetched in parallel pieces."""
    pieces = [(lo, off, min(off + _RANGE_CHUNK, hi)) for lo, hi in spans
              for off in range(lo, hi, _RANGE_CHUNK)]
    out = {lo: np.empty(hi - lo, np.uint8) for lo, hi in spans}

    def get(piece):
        lo, a, b = piece
        buf = src.read_at(b - a, a)
        if len(buf) != b - a:
            raise IOError(f"short read: {len(buf)} of {b - a} bytes at {a}")
        out[lo][a - lo:b - lo] = np.frombuffer(buf, np.uint8)
        return b - a

    with ThreadPoolExecutor(min(threads, len(pieces)) or 1) as ex:
        total = sum(ex.map(get, pieces))
    return out, total


def _vectors_from_runs(src, runs: ValueRuns, n_rows: int, threads: int) -> tuple[np.ndarray, int]:
    """Every row's vector, sliced out of the IFVR byte runs (PLAIN embeddings)."""
    vb = runs.dim * 4
    first = runs.first_row.astype(np.int64)
    counts = np.diff(np.append(first, n_rows))
    starts = runs.byte_offset.astype(np.int64)
    ends = starts + counts * vb
    spans, lo, hi = [], int(starts[0]), int(ends[0])
    for s, e in zip(starts[1:].tolist(), ends[1:].tolist()):
        if s - hi > _RANGE_GAP:
            spans.append((lo, hi))
            lo = s
        hi = max(hi, e)
    spans.append((lo, hi))
    bufs, nbytes = _read_ranges(src, spans, threads)
    span_lo = np.array([s[0] for s in spans], np.int64)
    which = np.searchsorted(span_lo, starts, side="right") - 1
    out = np.empty((n_rows, runs.dim), np.float32)
    for r0, cnt, s, w in zip(first.tolist(), counts.tolist(), starts.tolist(), which.tolist()):
        base = int(span_lo[w])
        out[r0:r0 + cnt] = bufs[base][s - base:s - base + cnt * vb].view("<f4").reshape(cnt, runs.dim)
    return out, nbytes


class GpuIndex:
    """A table snapshot's per-file IVF indexes and vectors in GPU memory (see module doc)."""

    def __init__(self, tbl, column: str, snapshot_id: int | None, files: list[_File],
                 columns: pa.Table | None, dim: int, load_seconds: float, bytes_read: int,
                 streams: int = 8):
        self._tbl = tbl
        self.streams = max(1, streams)
        self.column = column
        self.snapshot_id = snapshot_id
        self.files = files
        self.columns = columns
        self.dim = dim
        self.n_rows = sum(f.n_rows for f in files)
        self.load_seconds = load_seconds
        self.bytes_read = bytes_read
        self._by_path = {f.path: f for f in files}
        self._params: dict[int, object] = {}
        self._res: dict[int, object] = {}
        self._lock = threading.Lock()

    # ── loading ──────────────────────────────────────────────────────────────

    @classmethod
    def load(cls, tbl, column: str, *, columns: tuple[str, ...] = (), snapshot_id: int | None = None,
             file_workers: int = 4, io_threads: int = 16, streams: int = 8, log=None) -> GpuIndex:
        """Read every data file of the snapshot once and build its cuVS index on
        the current CUDA device. `columns` are kept in host memory so results
        can carry them (and filters on them need no reads). A search spreads
        the files over `streams` CUDA streams, so their kernels overlap."""
        from .iceberg import _deleted_positions
        from .puffin import index_refs, read_index_blobs, ref_for

        cp, Resources, _, ivf_flat = _modules()
        t0 = time.perf_counter()
        snapshot_id = snapshot_id or (tbl.current_snapshot().snapshot_id if tbl.current_snapshot() else None)
        tasks = list(tbl.scan(snapshot_id=snapshot_id).plan_files())
        refs = index_refs(tbl, column)

        def read(task) -> _Host:
            path = task.file.file_path
            with tbl.io.new_input(path).open() as src:
                md = pq.read_metadata(src)
                blob = runs = None
                ref = ref_for(refs, task.file)
                nbytes = 0
                if ref is not None:
                    blob, runs, nbytes, _ = read_index_blobs(tbl.io, ref)
                else:
                    blob = read_index(src, md)
                    runs = read_runs(src, md) if blob is not None else None
                if blob is not None and blob.n_rows != md.num_rows:
                    blob = runs = None           # index built for different contents
                if runs is not None:
                    vectors, n = _vectors_from_runs(src, runs, md.num_rows, io_threads)
                else:
                    pf = pq.ParquetFile(src, pre_buffer=True)
                    vectors = embedding_matrix(pf.read(columns=[column], use_threads=True)[column])
                    n = sum(md.row_group(g).column(i).total_compressed_size
                            for g in range(md.num_row_groups) for i in range(md.num_columns)
                            if md.row_group(g).column(i).path_in_schema.split(".")[0] == column)
                cols = None
                if columns:
                    cols = pq.ParquetFile(src, pre_buffer=True).read(columns=list(columns), use_threads=True)
            return _Host(path, vectors, blob, cols, _deleted_positions(tbl, task), nbytes + n)

        res = Resources()
        files, tables, dim, start, total = [], [], None, 0, 0
        window = max(1, 2 * file_workers)
        with ThreadPoolExecutor(file_workers) as ex:
            pending = [ex.submit(read, t) for t in tasks[:window]]
            nxt = window
            for i in range(len(tasks)):
                h = pending[i].result()
                pending[i] = None
                if nxt < len(tasks):
                    pending.append(ex.submit(read, tasks[nxt]))
                    nxt += 1
                n = len(h.vectors)
                dim = dim or h.vectors.shape[1]
                if h.vectors.shape[1] != dim:
                    raise ValueError(f"{h.path}: vectors have dim {h.vectors.shape[1]}, expected {dim}")
                live = np.ones(n, bool)
                if h.deleted is not None and len(h.deleted):
                    live[h.deleted] = False
                keep = np.flatnonzero(live)
                index, n_clusters = None, 0
                if len(keep):
                    index, n_clusters = cls._file_index(cp, ivf_flat, res, h.vectors, keep, h.blob, start)
                files.append(_File(h.path, start, n, len(keep), n_clusters, index))
                if columns:
                    tables.append(h.columns)
                start += n
                total += h.bytes_read
                if log:
                    log(f"{h.path}: {n} rows, {n_clusters} lists, {h.bytes_read / 1e6:.0f} MB")
        res.sync()
        cols = pa.concat_tables(tables) if tables else None
        return cls(tbl, column, snapshot_id, files, cols, dim or 0, time.perf_counter() - t0, total,
                   streams)

    @staticmethod
    def _file_index(cp, ivf_flat, res, vectors: np.ndarray, keep: np.ndarray,
                    blob: IndexBlob | None, start: int):
        x = cp.asarray(vectors[keep] if len(keep) < len(vectors) else vectors)
        if blob is not None:
            cent = cp.asarray(np.ascontiguousarray(blob.centroids, dtype=np.float32))
        else:
            cent = x.mean(axis=0, keepdims=True)
        n_lists = cent.shape[0]
        params = ivf_flat.IndexParams(n_lists=n_lists, metric="sqeuclidean", add_data_on_build=False,
                                      adaptive_centers=False, kmeans_n_iters=1,
                                      conservative_memory_allocation=True)
        index = ivf_flat.build(params, cent, resources=res)
        res.sync()
        centers = cp.asarray(index.centers)
        centers[...] = cent
        cp.cuda.get_current_stream().synchronize()
        if not bool(cp.array_equal(cp.asarray(index.centers), cent)):
            raise RuntimeError("this cuVS version returns a copy of the IVF-Flat centers, so the "
                               "stored centroids cannot be loaded into it")
        ids = cp.asarray(keep.astype(np.int64) + start)
        index = ivf_flat.extend(index, x, ids, resources=res)
        res.sync()
        return index, n_lists

    # ── searching ────────────────────────────────────────────────────────────

    def _search_params(self, ivf_flat, n_probes: int):
        with self._lock:
            p = self._params.get(n_probes)
            if p is None:
                p = self._params[n_probes] = ivf_flat.SearchParams(n_probes=n_probes)
            return p

    def _plan(self, row_filter, filters_mod, cp):
        """[(file, filtered)] to search, and the bitset filter for the filtered ones."""
        if isinstance(row_filter, str):
            row_filter = parse(row_filter)
        if row_filter is None or isinstance(row_filter, AlwaysTrue):
            return [(f, False) for f in self.files if f.index is not None], None
        from .iceberg import _arrow_filter
        plan, bits = [], None
        for task in self._tbl.scan(row_filter=row_filter, snapshot_id=self.snapshot_id).plan_files():
            f = self._by_path.get(task.file.file_path)
            if f is None or f.index is None:
                continue
            expr, cols = _arrow_filter(self._tbl, task.residual)
            if expr is None:
                plan.append((f, False))
                continue
            mask = self._mask(f, expr, cols)
            if not mask.any():
                continue
            if bits is None:
                bits = np.zeros(self.n_rows, bool)
            bits[f.start:f.start + f.n_rows] = mask
            plan.append((f, True))
        flt = None
        if bits is not None:
            words = np.packbits(bits, bitorder="little")
            words = np.pad(words, (0, -len(words) % 4)).view("<u4")
            flt = filters_mod.from_bitset(cp.asarray(words))
        return plan, flt

    def _mask(self, f: _File, expr, cols: list[str]) -> np.ndarray:
        if self.columns is not None and all(c in self.columns.column_names for c in cols):
            t = self.columns.slice(f.start, f.n_rows).select(cols)
            t = t.append_column("__pos", pa.array(np.arange(t.num_rows, dtype=np.int64)))
            mask = np.zeros(t.num_rows, bool)
            mask[t.filter(expr)["__pos"].to_numpy()] = True
            return mask
        with self._tbl.io.new_input(f.path).open() as src:
            return _filter_mask(pq.ParquetFile(src), expr, cols, SearchConfig(), src)

    def _lanes(self, cp, Resources, stream) -> list[tuple[object, object]]:
        """The (stream, cuVS handle) pairs that searches issued on `stream` run on."""
        # Resources(stream=ptr) casts the Python int object, not its value, to
        # cudaStream_t (cuVS 26.10), so the stream is set through the C API.
        # The caller's stream is kept alive with its lanes: a new stream could
        # otherwise reuse the address of a destroyed one.
        with self._lock:
            hit = self._res.get(stream.ptr)
            if hit is None:
                lanes = []
                for _ in range(self.streams):
                    s = cp.cuda.Stream(non_blocking=True)
                    res = Resources()
                    if _stream_set()(res.get_c_obj(), s.ptr) != 1:
                        raise RuntimeError("cuvsStreamSet failed")
                    lanes.append((s, res))
                hit = self._res[stream.ptr] = (stream, lanes)
            return hit[1]

    def search_batch(self, queries, k: int = 10, nprobe: int = 8, *,
                     row_filter: str | BooleanExpression | None = None,
                     stream=None) -> tuple[np.ndarray, np.ndarray]:
        """(distances (n, k) float32, positions (n, k) int64) of the k nearest
        rows for each query, nearest first; L2 distances as vector_search
        reports them. Missing slots (fewer than k rows) hold inf and -1.
        Positions index the snapshot's rows in file order (see take).

        Runs on `stream` (a cupy.cuda.Stream; default: CuPy's current stream),
        so threads with a stream each can search concurrently."""
        cp, Resources, filters_mod, ivf_flat = _modules()
        q = np.ascontiguousarray(np.atleast_2d(np.asarray(queries, dtype=np.float32)))
        if q.shape[1] != self.dim:
            raise ValueError(f"query dim {q.shape[1]} != index dim {self.dim}")
        n = len(q)
        stream = stream or cp.cuda.get_current_stream()
        lanes = self._lanes(cp, Resources, stream)
        with stream:
            plan, flt = self._plan(row_filter, filters_mod, cp)
            if not plan:
                return np.full((n, k), np.inf, np.float32), np.full((n, k), -1, np.int64)
            qd = cp.asarray(q)
            dist = cp.full((len(plan), n, k), cp.inf, cp.float32)
            pos = cp.full((len(plan), n, k), -1, cp.int64)
            if n * nprobe > _OVERLAP_WORK:
                lanes = lanes[:1]
            ready = stream.record()
            for s, _ in lanes:
                s.wait_event(ready)
            for j, (f, filtered) in enumerate(plan):
                s, res = lanes[j % len(lanes)]
                kf = min(k, f.n_live)
                probes = f.n_clusters if filtered else min(nprobe, f.n_clusters)
                sp = self._search_params(ivf_flat, probes)
                if kf == k:
                    ivf_flat.search(sp, f.index, qd, k, neighbors=pos[j], distances=dist[j],
                                    resources=res, filter=flt if filtered else None)
                else:
                    with s:
                        d = cp.empty((n, kf), cp.float32)
                        i = cp.empty((n, kf), cp.int64)
                        ivf_flat.search(sp, f.index, qd, kf, neighbors=i, distances=d,
                                        resources=res, filter=flt if filtered else None)
                        dist[j, :, :kf] = d
                        pos[j, :, :kf] = i
            for s, _ in lanes[:len(plan)]:
                stream.wait_event(s.record())
            dist = dist.transpose(1, 0, 2).reshape(n, -1)
            pos = pos.transpose(1, 0, 2).reshape(n, -1)
            bad = (pos < 0) | (pos >= self.n_rows) | (dist >= cp.finfo(cp.float32).max)
            dist[bad] = cp.inf
            pos[bad] = -1
            top = cp.argsort(dist, axis=1)[:, :k]
            d = cp.sqrt(cp.take_along_axis(dist, top, axis=1).clip(0))
            p = cp.take_along_axis(pos, top, axis=1)
            d, p = d.get(stream=stream), p.get(stream=stream)
            stream.synchronize()
        return d, p

    def take(self, positions: np.ndarray, column: str) -> np.ndarray:
        """Values of a cached column at `positions` (-1 -> null in the result)."""
        if self.columns is None or column not in self.columns.column_names:
            raise KeyError(f"{column!r} was not cached: pass it in GpuIndex.load(columns=...)")
        flat = np.asarray(positions).reshape(-1)
        out = self.columns[column].take(pa.array(np.where(flat < 0, 0, flat)))
        out = pc.if_else(pa.array(flat < 0), pa.nulls(len(flat), out.type), out)
        return out.to_numpy(zero_copy_only=False).reshape(np.shape(positions))

    def search(self, query, k: int = 10, nprobe: int = 8, *,
               row_filter: str | BooleanExpression | None = None,
               selected_fields: tuple[str, ...] | None = None) -> pa.Table:
        """One query, as iceberg.vector_search returns it: the cached columns
        (or `selected_fields` among them) and `_distance`, nearest first."""
        d, p = self.search_batch(query, k, nprobe, row_filter=row_filter)
        keep = p[0] >= 0
        rows = pa.array(p[0][keep])
        names = list(selected_fields) if selected_fields is not None else (
            self.columns.column_names if self.columns is not None else [])
        out = {}
        for name in names:
            if self.columns is None or name not in self.columns.column_names:
                raise KeyError(f"{name!r} was not cached: pass it in GpuIndex.load(columns=...)")
            out[name] = self.columns[name].take(rows)
        out[DISTANCE_COL] = pa.array(d[0][keep], pa.float32())
        return pa.table(out)

    def close(self) -> None:
        """Free the GPU memory now rather than when the object is collected."""
        for f in self.files:
            f.index = None
        self._res.clear()


_STOP = object()


@dataclasses.dataclass
class _Request:
    queries: np.ndarray
    done: threading.Event = dataclasses.field(default_factory=threading.Event)
    dist: np.ndarray | None = None
    pos: np.ndarray | None = None
    error: BaseException | None = None


class Batcher:
    """Concurrent searches of one GpuIndex, batched (see module doc).

        with Batcher(gi, k=10, nprobe=8) as b:     # then, from any thread:
            dist, pos = b.search(q)                # gi.search_batch(q, 10, 8)

    A dispatcher thread takes every queued query, up to `max_batch` once it
    has more than one caller's, and runs them as one search_batch on its own
    stream; each caller waits for its rows. A lone caller pays a thread
    handoff over calling search_batch itself."""

    def __init__(self, index: GpuIndex, k: int = 10, nprobe: int = 8, *, max_batch: int = 1024):
        cp, _, _, _ = _modules()
        self.index, self.k, self.nprobe, self.max_batch = index, k, nprobe, max(1, max_batch)
        self._stream = cp.cuda.Stream(non_blocking=True)
        self._queue: queue.SimpleQueue = queue.SimpleQueue()
        self._lock = threading.Lock()
        self._closed = False
        self._thread = threading.Thread(target=self._dispatch, name="gpu-search-batcher", daemon=True)
        self._thread.start()

    def search(self, queries) -> tuple[np.ndarray, np.ndarray]:
        """index.search_batch(queries, k, nprobe), batched with concurrent calls."""
        req = _Request(np.ascontiguousarray(np.atleast_2d(np.asarray(queries, dtype=np.float32))))
        with self._lock:
            if self._closed:
                raise RuntimeError("Batcher is closed")
            self._queue.put(req)
        req.done.wait()
        if req.error is not None:
            raise req.error
        return req.dist, req.pos

    def _dispatch(self) -> None:
        held = None
        while True:
            req = held if held is not None else self._queue.get()
            held = None
            if req is _STOP:
                return
            batch, n = [req], len(req.queries)
            while n < self.max_batch:
                try:
                    nxt = self._queue.get_nowait()
                except queue.Empty:
                    break
                if nxt is _STOP or n + len(nxt.queries) > self.max_batch:
                    held = nxt
                    break
                batch.append(nxt)
                n += len(nxt.queries)
            try:
                q = batch[0].queries if len(batch) == 1 else np.concatenate([r.queries for r in batch])
                dist, pos = self.index.search_batch(q, self.k, self.nprobe, stream=self._stream)
                i = 0
                for r in batch:
                    r.dist, r.pos = dist[i:i + len(r.queries)], pos[i:i + len(r.queries)]
                    i += len(r.queries)
            except BaseException as e:
                for r in batch:
                    r.error = e
            for r in batch:
                r.done.set()

    def close(self) -> None:
        """Finish the queued searches and stop the dispatcher."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._queue.put(_STOP)
        self._thread.join()

    def __enter__(self) -> Batcher:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

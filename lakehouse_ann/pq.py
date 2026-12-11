"""IFPQ v1 — product-quantized codes for every row of an IVF-indexed data file.

A companion to the file's IFVI blob (format.py), stored as its own Puffin blob
(`lakehouse-ann-ivf-pq-v1`, see puffin.py). A reader ranks a probe's
candidates on these small codes instead of full float32 vectors, then fetches
exact vectors from the data file only for the best few (search.py). Readers
that do not know the blob ignore it and search exactly as before.

Encoding (IVF-PQ, one codebook per subspace shared by all clusters):

  * a row x in IFVI cluster c is encoded as its residual r = x - centroid[c],
    with the centroids and cluster membership of the IFVI blob the codes are
    bound to (`ifvi_crc`);
  * r is cut into M subspaces of dsub = dim / M consecutive dimensions; each
    subspace has 256 codewords, and the row stores one byte per subspace, the
    index of its nearest codeword (L2): M bytes per row;
  * the squared L2 distance to a query q is approximated per probed cluster
    with one (M, 256) table, T[m][j] = || (q - centroid[c])_m - codeword[m][j] ||^2:
    distance ≈ sum_m T[m][code_m].

Layout (all integers little-endian):

    0   magic        b"IFPQ"
    4   version      u8   (= 1)
    5   metric       u8   (0 = L2)
    6   code_bits    u8   (= 8)
    7   flags        u8   (= 0)
    8   dim          u32
    12  n_subspaces  u32  (M, a divisor of dim)
    16  n_clusters   u32  (= the IFVI blob's)
    20  ifvi_crc     u32  (the IFVI blob's CRC32 trailer)
    24  n_rows       u64
    32  codebooks    M * 256 * dsub * f32; codeword j of subspace m at (m * 256 + j) * dsub
    ..  cluster_crc  n_clusters * u32, CRC32 of each cluster's code bytes
    ..  head_crc     u32 over every preceding byte
    ..  codes        n_rows * M u8 in IFVI posting order: cluster 0's rows first,
                     each cluster's rows in its posting-list order

The head (everything through head_crc) has a size known from dim, M and
n_clusters, so a reader fetches it in one ranged read, then only the code
ranges of the clusters it probes: cluster c's codes start at
head_size + offsets[c] * M, with the IFVI blob's offsets. Every range is
checked against its cluster_crc entry, so no read needs the whole blob.
"""
from __future__ import annotations

import dataclasses
import struct
import zlib

import numpy as np

from .format import FormatError, IndexBlob

MAGIC = b"IFPQ"
VERSION_V1 = 1
METRIC_L2 = 0
CODE_BITS = 8
BOOK = 1 << CODE_BITS              # codewords per subspace
HEADER_SIZE = 32
_HEADER = struct.Struct("<4sBBBBIIIIQ")
assert _HEADER.size == HEADER_SIZE


def head_size(dim: int, n_subspaces: int, n_clusters: int) -> int:
    return HEADER_SIZE + BOOK * dim * 4 + n_clusters * 4 + 4


@dataclasses.dataclass
class PQHead:
    dim: int
    n_subspaces: int
    n_clusters: int
    n_rows: int
    ifvi_crc: int
    codebooks: np.ndarray          # (M, 256, dsub) float32
    cluster_crc: np.ndarray        # (n_clusters,) uint32

    @property
    def size(self) -> int:
        return head_size(self.dim, self.n_subspaces, self.n_clusters)

    def code_range(self, blob: IndexBlob, c: int) -> tuple[int, int]:
        """(offset within the PQ blob, length) of cluster c's codes."""
        m = self.n_subspaces
        lo, hi = int(blob.offsets[c]), int(blob.offsets[c + 1])
        return self.size + lo * m, (hi - lo) * m

    def codes_of(self, c: int, raw: bytes) -> np.ndarray:
        """Cluster c's codes, (rows, M) uint8, after checking their CRC."""
        if zlib.crc32(raw) & 0xFFFFFFFF != int(self.cluster_crc[c]):
            raise FormatError(f"PQ codes of cluster {c}: CRC mismatch")
        return np.frombuffer(raw, np.uint8).reshape(-1, self.n_subspaces)

    def table(self, centroid: np.ndarray, query: np.ndarray) -> np.ndarray:
        """(M, 256) lookup table of `query` for the cluster with `centroid`."""
        m, dsub = self.n_subspaces, self.dim // self.n_subspaces
        r = (query - centroid).reshape(m, 1, dsub)
        return ((self.codebooks - r) ** 2).sum(-1, dtype=np.float32)


def adc(table: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Approximate squared distances of `codes` (rows, M) with one (M, 256) table."""
    m = table.shape[0]
    return table.reshape(-1)[codes.astype(np.int64) + np.arange(m) * BOOK].sum(1)


def ifvi_crc(ifvi: bytes) -> int:
    """The CRC32 trailer of a serialized IFVI blob, which PQ codes bind to."""
    return struct.unpack_from("<I", ifvi, len(ifvi) - 4)[0]


def n_subspaces_of(buf: bytes) -> int:
    return struct.unpack_from("<I", buf, 12)[0]


# ── writing ──────────────────────────────────────────────────────────────────

def encode(vectors: np.ndarray, blob: IndexBlob, n_subspaces: int, *, gpu: bool = False,
           seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Train codebooks on `vectors`' residuals to their `blob` clusters and
    encode every row. `vectors` are in the file's row order (what the blob's
    postings refer to). Returns (codebooks (M, 256, dsub) float32,
    codes (n_rows, M) uint8 in posting order). `gpu` trains and encodes with
    cuVS / CuPy (gpu.py), else with build.kmeans / build.assign."""
    n, dim = vectors.shape
    if n_subspaces <= 0 or dim % n_subspaces:
        raise ValueError(f"n_subspaces must divide dim {dim}, got {n_subspaces}")
    if n != blob.n_rows:
        raise ValueError(f"{n} vectors for a blob of {blob.n_rows} rows")
    if gpu:
        from .gpu import assign, kmeans
    else:
        from .build import assign, kmeans
    pos = blob.postings.astype(np.int64)
    cluster = np.repeat(np.arange(blob.n_clusters), blob.cluster_sizes().astype(np.int64))
    resid = vectors[pos] - blob.centroids[cluster]
    dsub = dim // n_subspaces
    books = np.empty((n_subspaces, BOOK, dsub), np.float32)
    codes = np.empty((n, n_subspaces), np.uint8)
    for m in range(n_subspaces):
        sub = np.ascontiguousarray(resid[:, m * dsub:(m + 1) * dsub])
        cb = kmeans(sub, BOOK, seed=seed + m)
        books[m, :len(cb)] = cb
        books[m, len(cb):] = cb[0]                   # fewer rows than codewords: never chosen
        codes[:, m] = assign(sub, cb)
    return books, codes


def serialize(codebooks: np.ndarray, codes: np.ndarray, blob: IndexBlob, ifvi_crc: int) -> bytes:
    m, book, dsub = codebooks.shape
    if book != BOOK or codes.shape != (blob.n_rows, m):
        raise ValueError("codebooks/codes do not match the blob")
    flat = np.ascontiguousarray(codes, dtype=np.uint8).reshape(-1)
    off = blob.offsets.astype(np.int64) * m
    crcs = np.array([zlib.crc32(flat[off[c]:off[c + 1]]) & 0xFFFFFFFF
                     for c in range(blob.n_clusters)], dtype="<u4")
    head = (_HEADER.pack(MAGIC, VERSION_V1, METRIC_L2, CODE_BITS, 0, m * dsub, m,
                         blob.n_clusters, ifvi_crc, blob.n_rows)
            + np.ascontiguousarray(codebooks, dtype="<f4").tobytes() + crcs.tobytes())
    head += struct.pack("<I", zlib.crc32(head) & 0xFFFFFFFF)
    return head + flat.tobytes()


def build(vectors: np.ndarray, blob: IndexBlob, ifvi: bytes, n_subspaces: int, *,
          gpu: bool = False) -> bytes:
    """encode + serialize: the IFPQ blob for `vectors` bound to the serialized `ifvi`."""
    books, codes = encode(vectors, blob, n_subspaces, gpu=gpu)
    return serialize(books, codes, blob, ifvi_crc(ifvi))


# ── reading ──────────────────────────────────────────────────────────────────

def parse_head(buf: bytes) -> PQHead:
    if len(buf) < HEADER_SIZE:
        raise FormatError(f"PQ head too short: {len(buf)} bytes")
    magic, version, metric, bits, flags, dim, m, n_clusters, crc_ivf, n_rows = \
        _HEADER.unpack_from(buf, 0)
    if magic != MAGIC:
        raise FormatError(f"bad PQ magic {magic!r}")
    if version != VERSION_V1 or metric != METRIC_L2 or bits != CODE_BITS or flags:
        raise FormatError(f"unsupported PQ blob (version {version}, metric {metric}, "
                          f"bits {bits}, flags {flags:#x})")
    if m == 0 or dim % m:
        raise FormatError(f"n_subspaces {m} does not divide dim {dim}")
    size = head_size(dim, m, n_clusters)
    if len(buf) < size:
        raise FormatError(f"PQ head is {size} bytes, got {len(buf)}")
    (crc,) = struct.unpack_from("<I", buf, size - 4)
    if zlib.crc32(buf[:size - 4]) & 0xFFFFFFFF != crc:
        raise FormatError("PQ head CRC mismatch")
    books = np.frombuffer(buf, "<f4", BOOK * dim, HEADER_SIZE).reshape(m, BOOK, dim // m)
    crcs = np.frombuffer(buf, "<u4", n_clusters, HEADER_SIZE + BOOK * dim * 4)
    return PQHead(dim=dim, n_subspaces=m, n_clusters=n_clusters, n_rows=n_rows,
                  ifvi_crc=crc_ivf, codebooks=books, cluster_crc=crcs)


def parse(buf: bytes, blob: IndexBlob) -> tuple[PQHead, np.ndarray]:
    """Whole blob -> (head, codes (n_rows, M) in posting order), every CRC checked."""
    head = parse_head(buf)
    if len(buf) != head.size + head.n_rows * head.n_subspaces:
        raise FormatError("PQ blob length mismatch")
    for c in range(head.n_clusters):
        off, n = head.code_range(blob, c)
        head.codes_of(c, buf[off:off + n])
    codes = np.frombuffer(buf, np.uint8, head.n_rows * head.n_subspaces, head.size)
    return head, codes.reshape(head.n_rows, head.n_subspaces)

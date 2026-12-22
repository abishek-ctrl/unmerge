"""Entropy coding of integers: rANS with many interleaved lanes, so that numpy can do the work.

Integers are split into a token (exact for small values, a size class for large ones) and plain
extra bits. Tokens are coded with one frequency table per context. The context of every integer
must be known to the reader before it reads that integer.
"""

from __future__ import annotations

import struct
import zlib

import numpy as np

BITS = 14  # precision of the probabilities
TOTAL = 1 << BITS
LOW = 1 << 16  # lower end of the coder state
DIRECT = 16  # zigzag values below this are their own token
STEPS = 2048  # integers per lane


def _tokens(n: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Token, number of extra bits, extra bits."""
    z = np.where(n < 0, -2 * n - 1, 2 * n).astype(np.int64)
    size = np.frexp(z.astype(np.float64))[1].astype(np.int64)  # bit length, exact below 2^53
    big = z >= DIRECT
    extra = np.where(big, size - 2, 0)
    top = z >> np.maximum(size - 2, 0)  # 2 or 3
    token = np.where(big, DIRECT + 2 * (size - 5) + (top - 2), z)
    return token, extra, np.where(big, z & ((np.int64(1) << extra) - 1), 0)


def _split(token: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Number of extra bits and the smallest zigzag value of a token."""
    big = token >= DIRECT
    size = (token - DIRECT) // 2 + 5
    extra = np.where(big, size - 2, 0)
    return extra, np.where(big, (2 + (token - DIRECT) % 2) << extra, token)


def _frequencies(count: np.ndarray) -> np.ndarray:
    """Scale the counts of every row to TOTAL, keeping whatever occurs above zero."""
    out = np.zeros_like(count)
    for i, c in enumerate(count):
        if not c.any():
            continue
        f = np.maximum((c * TOTAL) // c.sum(), c > 0)
        while (over := int(f.sum()) - TOTAL) > 0:
            j = int(np.argmax(f))
            f[j] -= min(over, max(1, int(f[j]) // 2))
        f[np.argmax(f)] += TOTAL - f.sum()
        out[i] = f
    return out


def encode(n: np.ndarray, context: np.ndarray, contexts: int) -> bytes:
    n, context = n.ravel(), context.ravel().astype(np.int64)
    if not n.size:
        return b""
    token, extra, rest = _tokens(n)
    alphabet = int(token.max()) + 1
    count = np.bincount(context * alphabet + token, minlength=contexts * alphabet)
    freq = _frequencies(count.reshape(contexts, alphabet))
    start = np.cumsum(freq, 1) - freq
    lanes = max(1, -(-n.size // STEPS))
    f = freq[context, token].astype(np.uint64)
    c = start[context, token].astype(np.uint64)
    x = np.full(lanes, LOW, np.uint64)
    out = []
    for a in range((n.size - 1) // lanes * lanes, -1, -lanes):
        fa, ca = f[a : a + lanes], c[a : a + lanes]
        y = x[: len(fa)]
        full = y >= fa << np.uint64(32 - BITS)
        out.append((y[full] & np.uint64(0xFFFF)).astype("<u2"))
        y = np.where(full, y >> np.uint64(16), y)
        q, r = np.divmod(y, fa)
        x[: len(fa)] = (q << np.uint64(BITS)) + r + ca
    words = np.concatenate(out[::-1]).tobytes()
    plain = []
    for k in np.unique(extra[extra > 0]):  # the reader knows the sizes, so group by size
        v = rest[extra == k]
        plain.append(np.packbits((v[:, None] >> np.arange(k)) & 1).tobytes())
    table = zlib.compress(freq.astype("<u2").T.tobytes(), 9)
    head = struct.pack("<HII", alphabet, len(table), len(words))
    return head + table + x.astype("<u4").tobytes() + words + b"".join(plain)


def decode(data: bytes | memoryview, context: np.ndarray, contexts: int) -> np.ndarray:
    context = context.ravel().astype(np.int64)
    size = context.size
    if not size:
        return np.zeros(0, np.int64)
    alphabet, n_table, n_words = struct.unpack_from("<HII", data)
    at = struct.calcsize("<HII")
    freq = np.frombuffer(zlib.decompress(data[at : at + n_table]), "<u2")
    freq = freq.reshape(alphabet, contexts).T.astype(np.int64)
    at += n_table
    lanes = max(1, -(-size // STEPS))
    x = np.frombuffer(data, "<u4", lanes, at).astype(np.uint64)
    at += 4 * lanes
    words = np.frombuffer(data, "<u2", n_words // 2, at).astype(np.uint64)
    at += n_words
    start = np.cumsum(freq, 1) - freq
    lookup = np.zeros((contexts, TOTAL), np.int64)
    for i in np.flatnonzero(freq.any(1)):
        lookup[i] = np.repeat(np.arange(alphabet), freq[i])
    lookup, base = lookup.ravel(), context * TOTAL
    freq, start = freq.ravel().astype(np.uint64), start.ravel().astype(np.uint64)
    token = np.empty(size, np.int64)
    pos = 0
    mask = np.uint64(TOTAL - 1)
    for a in range(0, size, lanes):
        b = min(a + lanes, size)
        y = x[: b - a]
        slot = y & mask
        s = lookup[base[a:b] + slot.astype(np.int64)]
        token[a:b] = s
        s = s + context[a:b] * alphabet
        y = freq[s] * (y >> np.uint64(BITS)) + slot - start[s]
        low = np.flatnonzero(y < LOW)
        y[low] = (y[low] << np.uint64(16)) | words[pos : pos + len(low)]
        pos += len(low)
        x[: b - a] = y
    extra, z = _split(token)
    for k in np.unique(extra[extra > 0]):
        where = np.flatnonzero(extra == k)
        n_bytes = (len(where) * int(k) + 7) // 8
        bits = np.unpackbits(np.frombuffer(data, np.uint8, n_bytes, at), count=len(where) * int(k))
        z[where] += (bits.reshape(-1, k).astype(np.int64) << np.arange(k)).sum(1)
        at += n_bytes
    return np.where(z & 1, -((z + 1) >> 1), z >> 1)

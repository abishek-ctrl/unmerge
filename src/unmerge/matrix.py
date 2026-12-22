"""Pack one tensor as a change to its base tensor.

same     nothing changed (after converting the base to the new format)
diff     difference of the ordered integers
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field

import numpy as np

from . import coder
from .numbers import WIDTH, ordered, round_to, to_float, unordered

BLOCK = 1 << 22  # entries coded together


@dataclass
class Packed:
    mode: str
    data: bytes = b""
    info: dict = field(default_factory=dict)


# ---- differences -------------------------------------------------------------------------------


def _blocks(size: int) -> list[slice]:
    return [slice(a, min(a + BLOCK, size)) for a in range(0, size, BLOCK)]


def _join(parts: list[bytes]) -> bytes:
    return struct.pack(f"<I{len(parts)}Q", len(parts), *map(len, parts)) + b"".join(parts)


def _cut(data: memoryview) -> list[memoryview]:
    n = struct.unpack_from("<I", data)[0]
    sizes = struct.unpack_from(f"<{n}Q", data, 4)
    ends = 4 + 8 * n + np.cumsum(sizes)
    return [data[int(e) - s : int(e)] for e, s in zip(ends, sizes, strict=True)]


def _size_class(x: np.ndarray) -> np.ndarray:
    """How large the base value is, in powers of two: small weights move by more steps."""
    return np.clip(np.where(x == 0, -40, np.frexp(x)[1]) + 24, 0, 31)


def _based(base: np.ndarray, base_dtype: str, dtype: str) -> tuple[np.ndarray, np.ndarray]:
    x = to_float(base, base_dtype)
    ok = np.isfinite(x)
    x = np.where(ok, x, 0.0)
    return x, round_to(x, dtype)[0] if base_dtype != dtype else ordered(base, dtype)


def pack_diff(base: np.ndarray, base_dtype: str, new: np.ndarray, dtype: str) -> Packed:
    parts = []
    for s in _blocks(new.size):
        x, n = _based(base[s], base_dtype, dtype)
        parts.append(coder.encode(ordered(new[s], dtype) - n, _size_class(x), 32))
    return Packed("diff", _join(parts))


def _unpack_diff(p: Packed, base: np.ndarray, base_dtype: str, dtype: str) -> np.ndarray:
    out = []
    for s, part in zip(_blocks(base.size), _cut(memoryview(p.data)), strict=True):
        x, n = _based(base[s], base_dtype, dtype)
        out.append(unordered(n + coder.decode(part, _size_class(x), 32), dtype))
    return np.concatenate(out)


# ---- low rank ----------------------------------------------------------------------------------


@dataclass
class Factors:
    """B and A as integers times powers of two, one power per direction."""

    b: np.ndarray
    a: np.ndarray
    pb: np.ndarray
    pa: np.ndarray

    def exact(self) -> bool:
        """Is every partial sum of the product an integer below 2^53, whatever the order?"""
        low = int((self.pb + self.pa).min())
        w = np.ldexp(1.0, self.pb + self.pa - low)
        most = (np.abs(self.b).max(0) * np.abs(self.a).max(1) * w).sum()
        return bool(most < 2.0**52)

    def product(self) -> np.ndarray:
        """B A in float64. Exact, so it is the same with any BLAS, order or thread count."""
        return np.ldexp(self.b.astype(np.float64), self.pb) @ np.ldexp(
            self.a.astype(np.float64), self.pa[:, None]
        )

    def bits(self) -> float:
        """Rough size when stored."""
        total = 0.0
        for v, axis in ((self.b, 0), (self.a, 1)):
            total += (np.log2(np.maximum(v.std(axis), 0.3)) + 2.1).sum() * v.shape[axis]
        return float(total)


def quantise(B: np.ndarray, A: np.ndarray, error: float) -> Factors:
    """Round balanced factors so that each side adds about `error` / sqrt(2) to the product.

    Bits are spent where they matter: a direction with a large partner gets finer steps.
    """
    r, m, n = B.shape[1], B.shape[0], A.shape[1]
    # an error d in column j of B becomes d * |a_j| / sqrt(n) per entry of the product
    ga, gb = np.sqrt((A**2).mean(1)), np.sqrt((B**2).mean(0))
    share_b, share_a = math.sqrt(m / (m + n)), math.sqrt(n / (m + n))
    unit = error * math.sqrt(12 / r)
    pb = np.floor(np.log2(unit * share_b / np.maximum(ga, 1e-30)) + 0.5).astype(np.int64)
    pa = np.floor(np.log2(unit * share_a / np.maximum(gb, 1e-30)) + 0.5).astype(np.int64)
    b = np.rint(np.ldexp(B, -pb)).astype(np.int64)
    a = np.rint(np.ldexp(A, -pa[:, None])).astype(np.int64)
    return Factors(b, a, pb, pa)


def _spread(v: np.ndarray, axis: int) -> np.ndarray:
    return np.clip(np.ceil(2 * np.log2(np.sqrt((v**2.0).mean(axis)) + 1)), 0, 63).astype(np.int64)


def _pack_factors(f: Factors) -> list[bytes]:
    r = len(f.pb)
    cb, ca = _spread(f.b, 0), _spread(f.a, 1)
    head = np.concatenate([f.pb, f.pa, cb, ca]).astype("<i2").tobytes()
    return [
        struct.pack("<I", r) + head,
        coder.encode(f.b.T, np.repeat(cb, f.b.shape[0]), 64),
        coder.encode(f.a, np.repeat(ca, f.a.shape[1]), 64),
    ]


def _unpack_factors(parts: list[memoryview], shape: tuple[int, int]) -> Factors:
    m, n = shape
    r = struct.unpack_from("<I", parts[0])[0]
    pb, pa, cb, ca = np.frombuffer(parts[0], "<i2", offset=4).astype(np.int64).reshape(4, r)
    b = coder.decode(parts[1], np.repeat(cb, m), 64).reshape(r, m).T
    a = coder.decode(parts[2], np.repeat(ca, n), 64).reshape(r, n)
    return Factors(b, a, pb, pa)


# ---- one tensor --------------------------------------------------------------------------------


def pack(
    base: np.ndarray,
    base_dtype: str,
    new: np.ndarray,
    dtype: str,
) -> Packed:
    """Arrays hold bit patterns and have the same shape."""
    if base_dtype == dtype and np.array_equal(base, new):
        return Packed("same")
    if base_dtype != dtype and all(
        np.array_equal(
            _based(base.ravel()[s], base_dtype, dtype)[1], ordered(new.ravel()[s], dtype)
        )
        for s in _blocks(new.size)
    ):
        return Packed("same")
    return pack_diff(base.ravel(), base_dtype, new.ravel(), dtype)


def unpack(p: Packed, base: np.ndarray, base_dtype: str, dtype: str) -> np.ndarray:
    if p.mode == "diff":
        return _unpack_diff(p, base.ravel(), base_dtype, dtype).reshape(base.shape)
    if base_dtype == dtype:
        return base
    flat = base.ravel()
    out = np.empty(flat.size, np.uint16 if WIDTH[dtype] == 2 else np.uint32)
    for s in _blocks(flat.size):  # an embedding would need several GB at once
        out[s] = unordered(_based(flat[s], base_dtype, dtype)[1], dtype)
    return out.reshape(base.shape)

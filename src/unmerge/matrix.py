"""Pack one tensor as a change to its base tensor.

same     nothing changed (after converting the base to the new format)
diff     difference of the ordered integers
"""

from __future__ import annotations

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

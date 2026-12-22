"""Pack one tensor as a change to its base tensor.

same     nothing changed (after converting the base to the new format)
lowrank  round(base + B A) plus corrections, B and A stored as integers
diff     difference of the ordered integers, for changes that are not low rank
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field

import numpy as np

from . import coder
from .numbers import WIDTH, interval, ordered, round_to, step_exponent, to_float, unordered

BLOCK = 1 << 22  # entries coded together
EDGES = np.array([0.25, 0.35, 0.42, 0.46, 0.48, 0.49, 0.496])  # distance to the rounding edge
SCALES = 20
LARGEST = 1 << 26  # entries; beyond this no low-rank fit is tried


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


def _predict(y: np.ndarray, dtype: str, typical: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rounded prediction, the side it leans to, and how much to trust it."""
    n, off = round_to(y, dtype)
    scale = np.clip(step_exponent(y, dtype) - typical + SCALES - 6, 0, SCALES - 1)
    context = scale * (len(EDGES) + 1) + np.searchsorted(EDGES, np.abs(off))
    return n, np.where(off < 0, -1, 1), context


CONTEXTS = SCALES * (len(EDGES) + 1)


def _corrections(y: np.ndarray, target: np.ndarray, dtype: str, typical: int) -> list[bytes]:
    parts = []
    for s in _blocks(y.size):
        n, side, context = _predict(y[s], dtype, typical)
        parts.append(coder.encode((target[s] - n) * side, context, CONTEXTS))
    return parts


def pack_lowrank(
    base: np.ndarray,
    base_dtype: str,
    new: np.ndarray,
    dtype: str,
    rounds: int = 16,
    device: str = "cpu",
) -> Packed | None:
    """None if the change does not look low rank."""
    import torch  # only packing needs it

    from .fit import balance, refine, spectrum

    m, n = new.shape
    x, t = to_float(base, base_dtype), to_float(new, dtype)
    if min(m, n) < 8 or new.size > LARGEST or not (np.isfinite(x).all() and np.isfinite(t).all()):
        return None
    mid, half = interval(new, dtype)
    kind = torch.float64 if dtype == "F32" else torch.float32
    if kind == torch.float64 and str(device).startswith("mps"):
        device = "cpu"  # Apple GPUs have no float64
    D, C, H = (torch.from_numpy(v).to(device, kind) for v in (t - x, mid - x, half))
    most = int(0.35 * min(m, n))
    B, A, _, rank = spectrum(D, H, most)
    if not 1 <= rank <= most:
        return None
    B, A = refine(*balance(B[:, :rank], A[:rank]), C, H, rounds)
    B, A = B.cpu().double().numpy(), A.cpu().double().numpy()
    if not (np.isfinite(B).all() and np.isfinite(A).all()):
        return None

    target = ordered(new, dtype)
    typical = int(np.median(step_exponent(t, dtype)))
    # finer factors cost bits and save corrections: try a few settings on a sample of the rows
    rows = np.random.default_rng(0).permutation(m)[: max(64, min(m, 2**19 // n))]
    cost: dict[int, tuple[float, Factors]] = {}

    def attempt(k: int) -> float:
        if k not in cost:
            f = quantise(B, A, math.ldexp(1.0, typical - k))
            if k < 0 or not f.exact():
                cost[k] = (math.inf, f)
            else:
                y = x[rows] + Factors(f.b[rows], f.a, f.pb, f.pa).product()
                fix = _corrections(y.ravel(), target[rows].ravel(), dtype, typical)
                cost[k] = (f.bits() / 8 + sum(map(len, fix)) * m / len(rows), f)
        return cost[k][0]

    k = 6
    while attempt(k + 1) < attempt(k):
        k += 1
    while attempt(k - 1) < attempt(k):
        k -= 1
    if not math.isfinite(cost[k][0]):
        return None
    f = cost[k][1]
    y = x + f.product()
    wrong = float((round_to(y, dtype)[0] != target).mean())
    fix = _corrections(y.ravel(), target.ravel(), dtype, typical)
    head = struct.pack("<h", typical)
    info = {"rank": rank, "wrong": round(wrong, 5), "factors": f.bits() / 8}
    return Packed("lowrank", _join([head, *_pack_factors(f), *fix]), info)


def factors_of(p: Packed, shape: tuple[int, int]) -> Factors:
    return _unpack_factors(_cut(memoryview(p.data))[1:4], shape)


def _unpack_lowrank(p: Packed, base: np.ndarray, base_dtype: str, dtype: str) -> np.ndarray:
    parts = _cut(memoryview(p.data))
    typical = struct.unpack("<h", parts[0])[0]
    f = _unpack_factors(parts[1:4], base.shape)
    y = (to_float(base, base_dtype) + f.product()).ravel()
    out = []
    for s, part in zip(_blocks(y.size), parts[4:], strict=True):
        n, side, context = _predict(y[s], dtype, typical)
        out.append(unordered(n + side * coder.decode(part, context, CONTEXTS), dtype))
    return np.concatenate(out).reshape(base.shape)


# ---- one tensor --------------------------------------------------------------------------------


def pack(
    base: np.ndarray,
    base_dtype: str,
    new: np.ndarray,
    dtype: str,
    rounds: int = 16,
    device: str = "cpu",
) -> Packed:
    """The smallest of the three. Arrays hold bit patterns and have the same shape."""
    if base_dtype == dtype and np.array_equal(base, new):
        return Packed("same")
    if base_dtype != dtype and all(
        np.array_equal(
            _based(base.ravel()[s], base_dtype, dtype)[1], ordered(new.ravel()[s], dtype)
        )
        for s in _blocks(new.size)
    ):
        return Packed("same")
    low = pack_lowrank(base, base_dtype, new, dtype, rounds, device) if new.ndim == 2 else None
    if low is not None and 8 * len(low.data) < new.size:  # below 1 bit per weight: no contest
        return low
    diff = pack_diff(base.ravel(), base_dtype, new.ravel(), dtype)
    return low if low is not None and len(low.data) < len(diff.data) else diff


def unpack(p: Packed, base: np.ndarray, base_dtype: str, dtype: str) -> np.ndarray:
    if p.mode == "lowrank":
        return _unpack_lowrank(p, base, base_dtype, dtype)
    if p.mode == "diff":
        return _unpack_diff(p, base.ravel(), base_dtype, dtype).reshape(base.shape)
    if base_dtype == dtype:
        return base
    flat = base.ravel()
    out = np.empty(flat.size, np.uint16 if WIDTH[dtype] == 2 else np.uint32)
    for s in _blocks(flat.size):  # an embedding would need several GB at once
        out[s] = unordered(_based(flat[s], base_dtype, dtype)[1], dtype)
    return out.reshape(base.shape)

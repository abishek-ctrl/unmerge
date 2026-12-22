"""Exact handling of BF16, F16 and F32 numbers.

Every function here is a chain of single IEEE operations on float64, or integer arithmetic, so it
gives the same bits on every machine. That is what lets the unpacker repeat the packer's result.
"""

from __future__ import annotations

import numpy as np

# significant bits, and the exponent (as numpy.frexp counts it) of the smallest normal number
PRECISION = {"BF16": (8, -125), "F16": (11, -13), "F32": (24, -125)}
WIDTH = {"BF16": 2, "F16": 2, "F32": 4}


def to_float(raw: np.ndarray, dtype: str) -> np.ndarray:
    """Bit patterns to float64. Every value of the three formats is exact in float64."""
    if dtype == "BF16":
        x = (raw.astype(np.uint32) << 16).view(np.float32)
    else:
        x = raw.view(np.float16 if dtype == "F16" else np.float32)
    with np.errstate(invalid="ignore"):  # a NaN stays a NaN
        return x.astype(np.float64)


def ordered(raw: np.ndarray, dtype: str) -> np.ndarray:
    """Bit patterns to integers in the order of the numbers: neighbours differ by 1.

    Negative zero is -1, so that all patterns stay distinct and the map can be undone.
    """
    top = 1 << (8 * WIDTH[dtype] - 1)
    u = raw.astype(np.int64)
    return np.where(u >= top, top - 1 - u, u)


def unordered(n: np.ndarray, dtype: str) -> np.ndarray:
    top = 1 << (8 * WIDTH[dtype] - 1)
    u = np.where(n < 0, top - 1 - n, n)
    return u.astype(np.uint16 if WIDTH[dtype] == 2 else np.uint32)


def step_exponent(x: np.ndarray, dtype: str) -> np.ndarray:
    """log2 of the gap between neighbouring numbers of the format around x."""
    p, emin = PRECISION[dtype]
    e = np.where(x == 0, emin, np.frexp(x)[1])  # frexp calls the exponent of zero 0
    return np.maximum(e, emin) - p


def round_to(x: np.ndarray, dtype: str) -> tuple[np.ndarray, np.ndarray]:
    """Round float64 to the format, ties to even.

    Returns the ordered integers and how far x lies from the rounded value, in steps (-0.5 to 0.5).
    """
    p, emin = PRECISION[dtype]
    a = np.abs(x)
    e = step_exponent(a, dtype)
    m = np.ldexp(a, -e)  # mantissa as a number below 2^p
    k = np.rint(m)
    off = m - k
    # patterns count up by 1 per step; every exponent adds 2^(p-1) of them
    n = k.astype(np.int64) + (e.astype(np.int64) - (emin - p)) * (1 << (p - 1))
    top = {"BF16": 0x7F80, "F16": 0x7C00, "F32": 0x7F800000}[dtype]
    n = np.minimum(n, top)
    neg = np.signbit(x)
    return np.where(neg, -1 - n, n), np.where(neg, -off, off)


def interval(raw: np.ndarray, dtype: str) -> tuple[np.ndarray, np.ndarray]:
    """Centre and half-width of the set of real numbers that round to each entry."""
    t = to_float(raw, dtype)
    p, emin = PRECISION[dtype]
    e = step_exponent(t, dtype)
    step = np.ldexp(1.0, e)
    power = (np.frexp(np.abs(t))[0] == 0.5) & (e > emin - p)
    below = np.where(power, step / 4, step / 2)  # finer under a power of two
    hi, lo = np.abs(t) + step / 2, np.abs(t) - below
    return np.where(t < 0, -1.0, 1.0) * (hi + lo) / 2, (hi - lo) / 2

import numpy as np
import pytest

from unmerge import matrix
from unmerge.numbers import round_to, to_float, unordered

rng = np.random.default_rng(0)


def bits(x, dtype):
    return unordered(round_to(np.asarray(x, np.float64), dtype)[0], dtype)


def same(p, base, new, old, dtype):
    out = matrix.unpack(p, base, old, dtype)
    return out.dtype == new.dtype and np.array_equal(out, new)


def test_unchanged_and_converted():
    base = bits(rng.normal(0, 0.03, (50, 60)), "BF16")
    p = matrix.pack(base, "BF16", base.copy(), "BF16")
    assert p.mode == "same" and not p.data
    half = bits(to_float(base, "BF16"), "F16")
    p = matrix.pack(base, "BF16", half, "F16")
    assert p.mode == "same" and same(p, base, half, "BF16", "F16")


@pytest.mark.parametrize("shape", [(64, 96), (500,), (3, 4, 5), (), (0, 7)])
def test_full_updates_and_odd_shapes(shape):
    base = bits(rng.normal(0, 0.03, shape), "BF16")
    ft = bits(to_float(base, "BF16") + rng.normal(0, 0.001, shape), "BF16")
    p = matrix.pack(base, "BF16", ft, "BF16")
    assert p.mode in ("diff", "same") and same(p, base, ft, "BF16", "BF16")


def test_infinities_nans_and_negative_zero():
    base = bits(rng.normal(0, 0.03, (64, 64)), "BF16")
    ft = base.copy()
    ft[0, :6] = [0x7F80, 0xFF80, 0x7FC0, 0xFFC1, 0x8000, 0x0001]
    base[1, :2] = [0x7FC0, 0x7F80]
    p = matrix.pack(base, "BF16", ft, "BF16")
    assert same(p, base, ft, "BF16", "BF16")


def test_random_patterns():
    base, ft = (rng.integers(0, 65536, (90, 70)).astype(np.uint16) for _ in range(2))
    for dtype in ("BF16", "F16"):
        assert same(matrix.pack(base, dtype, ft, dtype), base, ft, dtype, dtype)


def test_products_that_could_round_are_refused():
    ones = np.ones((4, 2), np.int64)
    zero = np.zeros(2, np.int64)
    assert matrix.Factors(ones << 25, ones.T << 25, zero, zero).exact()
    assert not matrix.Factors(ones << 26, ones.T << 26, zero, zero).exact()
    # small numbers, but the two directions lie too far apart for one float64
    assert not matrix.Factors(ones, ones.T, np.array([0, 60]), zero).exact()


def test_nan_in_the_base_never_reaches_the_arithmetic():
    base = np.array([0x7FC0, 0x7F80, 0xFF80, 0x3C00], np.uint16)
    x, n = matrix._based(base, "BF16", "F16")
    assert x[:3].tolist() == [0, 0, 0] and n[:3].tolist() == [0, 0, 0] and x[3] > 0

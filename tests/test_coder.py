import numpy as np
import pytest

from unmerge.coder import STEPS, decode, encode

rng = np.random.default_rng(0)


@pytest.mark.parametrize("size", [1, 2, STEPS - 1, STEPS, STEPS + 1, 5 * STEPS + 7, 100_000])
@pytest.mark.parametrize("scale", [0.1, 3, 1e4, 1e9])
def test_round_trip(size, scale):
    n = np.rint(rng.normal(0, scale, size)).astype(np.int64)
    ctx = rng.integers(0, 5, size)
    assert (decode(encode(n, ctx, 7), ctx, 7) == n).all()


def test_awkward_inputs():
    for n in (np.zeros(5000, int), np.array([2**40, -(2**40), 0]), np.arange(-40, 40), np.zeros(0)):
        n = n.astype(np.int64)
        ctx = np.zeros(n.shape, int)
        assert (decode(encode(n, ctx, 1), ctx, 1) == n).all()


def test_size_is_close_to_the_entropy():
    p = np.array([0.97, 0.02, 0.01])
    n = rng.choice([0, 1, -1], size=1_000_000, p=p)
    bits = 8 * len(encode(n, np.zeros_like(n), 1)) / n.size
    assert bits < -(p * np.log2(p)).sum() * 1.02 + 0.02


def test_contexts_pay_off():
    ctx = rng.integers(0, 2, 200_000)
    n = np.where(ctx == 1, rng.integers(-8, 8, ctx.size), 0)
    assert len(encode(n, ctx, 2)) < 0.8 * len(encode(n, ctx * 0, 1))

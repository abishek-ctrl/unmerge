import numpy as np
import pytest
import torch

from unmerge.numbers import interval, ordered, round_to, to_float, unordered

ALL16 = np.arange(65536, dtype=np.uint16)
TORCH = {"BF16": torch.bfloat16, "F16": torch.float16}


@pytest.mark.parametrize("dtype", ["BF16", "F16"])
def test_every_pattern_survives(dtype):
    assert (unordered(ordered(ALL16, dtype), dtype) == ALL16).all()
    x = to_float(ALL16, dtype)
    ok = np.isfinite(x)
    n, off = round_to(x[ok], dtype)
    assert (n == ordered(ALL16, dtype)[ok]).all()
    assert not off.any()
    assert (np.diff(np.unique(x[ok])) > 0).all()


@pytest.mark.parametrize("dtype", ["BF16", "F16"])
def test_rounding_is_what_pytorch_does(dtype):
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0, s, 50_000) for s in (1e-42, 1e-39, 1e-7, 1e-4, 0.02, 1, 7e4)])
    x = np.concatenate([x, [0.0, -0.0]]).astype(np.float32)
    want = torch.from_numpy(x).to(TORCH[dtype]).view(torch.uint16).numpy()
    assert (unordered(round_to(x.astype(np.float64), dtype)[0], dtype) == want).all()


def test_rounding_to_float32():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, 200_000) * 10.0 ** rng.integers(-44, 3, 200_000)
    want = x.astype(np.float32).view(np.uint32)
    assert (unordered(round_to(x, "F32")[0], "F32") == want).all()


@pytest.mark.parametrize("dtype", ["BF16", "F16"])
def test_interval_is_exactly_what_rounds_there(dtype):
    x = to_float(ALL16, dtype)
    raw = ALL16[np.isfinite(x) & (np.abs(x) < 6e4)]
    mid, half = interval(raw, dtype)
    n = ordered(raw, dtype)
    away = np.where(np.signbit(to_float(raw, dtype)), -1, 1)
    for side in (-1, 1):
        inside = mid + side * half * (1 - 1e-9)
        outside = mid + side * half * (1 + 1e-9)
        nonzero = to_float(raw, dtype) != 0
        assert (round_to(inside, dtype)[0][nonzero] == n[nonzero]).all()
        moved = round_to(outside, dtype)[0] - n
        assert (moved[nonzero] == (side * np.ones_like(away))[nonzero]).all()


@pytest.mark.parametrize("dtype", ["BF16", "F16"])
def test_offset_points_from_the_rounded_value_to_the_input(dtype):
    x = np.random.default_rng(2).normal(0, 0.05, 20_000)
    n, off = round_to(x, dtype)
    back = to_float(unordered(n, dtype), dtype)
    assert (np.sign(x - back) == np.sign(off)).all()
    assert np.abs(off).max() <= 0.5

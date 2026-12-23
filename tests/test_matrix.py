import struct
import tracemalloc

import numpy as np
import pytest
import torch

from unmerge import fit, matrix
from unmerge.numbers import interval, ordered, round_to, to_float, unordered

rng = np.random.default_rng(0)


def bits(x, dtype):
    return unordered(round_to(np.asarray(x, np.float64), dtype)[0], dtype)


def merged(shape=(160, 224), rank=4, size=0.002, old="BF16", new="BF16", seed=0):
    r = np.random.default_rng(seed)
    base = bits(r.normal(0, 0.03, shape), old)
    B, A = r.normal(0, 1, (shape[0], rank)), r.normal(0, 1, (rank, shape[1]))
    update = size / np.sqrt(rank) * B @ A
    return base, bits(to_float(base, old) + update, new), update


def same(p, base, new, old, dtype):
    out = matrix.unpack(p, base, old, dtype)
    return out.dtype == new.dtype and np.array_equal(out, new)


@pytest.mark.parametrize(
    "old,new", [("BF16", "BF16"), ("BF16", "F16"), ("F16", "F16"), ("F32", "BF16")]
)
def test_merged_matrix_is_rebuilt_exactly(old, new):
    base, ft, _ = merged(old=old, new=new)
    p = matrix.pack(base, old, ft, new)
    assert p.mode == "lowrank" and p.info["rank"] == 4
    assert same(p, base, ft, old, new)
    assert len(p.data) < 0.4 * len(matrix.pack_diff(base.ravel(), old, ft.ravel(), new).data)


def test_merge_in_full_precision():
    base, ft, _ = merged(old="F32", new="F32")
    p = matrix.pack(base, "F32", ft, "F32")
    assert same(p, base, ft, "F32", "F32")


def test_fit_beats_plain_svd():
    base, ft, update = merged(shape=(256, 384), seed=1)
    plain = matrix.pack_lowrank(base, "BF16", ft, "BF16", rounds=0)
    fit = matrix.pack_lowrank(base, "BF16", ft, "BF16")
    assert fit.info["wrong"] < 0.6 * plain.info["wrong"]
    assert len(fit.data) < len(plain.data)

    def error(p):
        return np.abs(matrix.factors_of(p, ft.shape).product() - update).mean()

    assert error(fit) < 0.6 * error(plain)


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


def test_a_few_foreign_entries_do_not_break_the_fit():
    base, ft, _ = merged(seed=2)
    ft[rng.integers(0, 160, 50), rng.integers(0, 224, 50)] = bits(rng.normal(0, 1, 50), "BF16")
    assert same(matrix.pack(base, "BF16", ft, "BF16"), base, ft, "BF16", "BF16")


def test_product_does_not_depend_on_order():
    """The unpacker may run on another BLAS: the product must be exact, not merely close."""
    base, ft, _ = merged(rank=6, seed=3)
    f = matrix.factors_of(matrix.pack_lowrank(base, "BF16", ft, "BF16"), ft.shape)
    assert f.exact()
    low = int((f.pb + f.pa).min())
    whole = f.b.astype(object) @ (
        f.a.astype(object) * (1 << (f.pb + f.pa - low))[:, None].astype(object)
    )
    assert np.array_equal(f.product(), np.ldexp(whole.astype(np.float64), low))
    order = rng.permutation(len(f.pb))
    g = matrix.Factors(f.b[:, order], f.a[order], f.pb[order], f.pa[order])
    assert np.array_equal(f.product(), g.product())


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


def test_context_knows_size_and_distance_to_the_edge():
    def context(x):
        return matrix._predict(np.array([x]), "BF16", typical=-14)[2][0]

    step = 2.0**-14
    centre, edge = 200 * step, 200.499 * step
    assert context(centre) != context(edge)
    assert context(centre) != context(centre / 2**6)


def test_more_rounds_fit_better():
    base, ft, _ = merged(shape=(256, 384), seed=4)
    few, many = (matrix.pack_lowrank(base, "BF16", ft, "BF16", rounds=r) for r in (1, 40))
    assert many.info["wrong"] < 0.6 * few.info["wrong"]


def test_a_direction_barely_above_the_noise_is_found():
    r = np.random.default_rng(5)
    base = bits(r.normal(0, 0.03, (300, 400)), "BF16")
    half = interval(base, "BF16")[1]
    # the largest singular value that rounding alone would give
    noise = np.sqrt((half**2).mean() / 3) * (np.sqrt(300) + np.sqrt(400))
    U, V = (np.linalg.qr(r.normal(size=(n, 2)))[0] for n in (300, 400))
    ft = bits(to_float(base, "BF16") + (U * [200 * noise, 2 * noise]) @ V.T, "BF16")
    # rounding errors follow a pattern when the rank is tiny, so a few extra may turn up
    assert 2 <= matrix.pack_lowrank(base, "BF16", ft, "BF16").info["rank"] <= 6


def test_uneven_rounding_noise_is_not_taken_for_signal():
    """A few large weights among small ones round coarsely, which looks like extra directions."""
    r = np.random.default_rng(8)
    shape = (400, 600)
    large = np.where(r.random(shape) < 0.002, 60, 1)
    base = bits(r.normal(0, 0.0005, shape) * large, "BF16")
    update = 0.0005 * r.normal(size=(400, 4)) @ r.normal(size=(4, 600))
    ft = bits(to_float(base, "BF16") + update, "BF16")
    p = matrix.pack_lowrank(base, "BF16", ft, "BF16")
    assert p.info["rank"] == 4
    assert same(p, base, ft, "BF16", "BF16")


def test_unpacking_never_holds_the_matrix_in_float64(monkeypatch):
    """A 7B model has matrices of 59 million entries: 470 MB for every copy in float64."""
    monkeypatch.setattr(matrix, "BLOCK", 100_001)  # starts and ends in the middle of a row
    shape = (2000, 2500)
    base = bits(rng.normal(0, 0.03, shape), "BF16")
    f = matrix.quantise(rng.normal(size=(2000, 2)) / 50, rng.normal(size=(2, 2500)) / 50, 2.0**-18)
    ft = bits(to_float(base, "BF16") + f.product(), "BF16")
    fix = [
        matrix._correct(
            matrix._sum(base, "BF16", f, s), ordered(ft.ravel()[s], "BF16"), "BF16", -12
        )
        for s in matrix._blocks(base.size)
    ]
    assert not any(wrong for _, wrong in fix)
    parts = [struct.pack("<h", -12), *matrix._pack_factors(f), *(data for data, _ in fix)]
    p = matrix.Packed("lowrank", matrix._join(parts))
    tracemalloc.start()
    out = matrix.unpack(p, base, "BF16", "BF16")
    most = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert np.array_equal(out, ft)
    assert most < 12 * base.size  # two copies would already be 16


def test_fitting_in_parts_changes_nothing(monkeypatch):
    base, ft, _ = merged(shape=(300, 200), seed=7)
    mid, half = interval(ft, "BF16")
    x = to_float(base, "BF16")
    D, C, H = (torch.from_numpy(v) for v in (to_float(ft, "BF16") - x, mid - x, half))
    B, A = (v[:, :4] if v.shape[0] == 300 else v[:4] for v in fit.spectrum(D, H, 100)[:2])
    B1, A1 = fit.refine(B, A, C, H)
    monkeypatch.setattr(fit, "PART", 5000)
    B2, A2 = fit.refine(B, A, C, H)
    assert torch.allclose(B1 @ A1, B2 @ A2, rtol=0, atol=1e-10)


def test_high_ranks_are_fitted_in_smaller_parts(monkeypatch):
    base, ft, _ = merged(shape=(300, 200), rank=30, seed=8)
    mid, half = interval(ft, "BF16")
    x = to_float(base, "BF16")
    D, C, H = (torch.from_numpy(v) for v in (to_float(ft, "BF16") - x, mid - x, half))
    B, A, _, rank = fit.spectrum(D, H, 70)
    assert rank == 30
    B1, A1 = fit.refine(B[:, :30], A[:30], C, H, 4)
    sizes, gram = [], fit._gram
    monkeypatch.setattr(fit, "_gram", lambda w, M: sizes.append(len(w) * len(M) ** 2) or gram(w, M))
    monkeypatch.setattr(fit, "TABLE", 50_000, raising=False)
    B2, A2 = fit.refine(B[:, :30], A[:30], C, H, 4)
    assert max(sizes) <= 50_000  # one table per row, each rank x rank
    assert torch.allclose(B1 @ A1, B2 @ A2, rtol=0, atol=1e-10)


def test_no_fit_when_the_factors_alone_cost_more_than_the_difference(monkeypatch):
    base, _, _ = merged(shape=(300, 300))
    x = to_float(base, "BF16")
    x[:90] += rng.normal(0, 0.002, (90, 300))  # rank 90, but only these rows have changed
    ft = bits(x, "BF16")
    monkeypatch.setattr(fit, "refine", lambda *a: pytest.fail("fitted for nothing"))
    p = matrix.pack(base, "BF16", ft, "BF16")
    assert p.mode == "diff" and same(p, base, ft, "BF16", "BF16")

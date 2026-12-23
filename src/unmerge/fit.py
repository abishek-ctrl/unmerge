"""Recover the low-rank update behind a rounded matrix.

Rounding tells us an interval for every entry of the update: C - H <= B A <= C + H. There are far
more intervals than unknowns, so the factors are pinned down much more tightly than the rounding
step suggests. The fit starts from a noise-weighted SVD and then moves B and A, in turn, to
shrink the total distance by which entries miss their interval.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.nn.functional as F

Tensor = torch.Tensor
PART = 1 << 23  # entries of the matrix worked on at once
TABLE = 1 << 26  # entries in the rank x rank tables of all rows worked on at once


def _leading(S: Tensor, k: int, gen: torch.Generator) -> tuple[Tensor, Tensor, Tensor]:
    """The k largest singular values and their vectors, by random projection."""
    Q = S @ torch.randn(S.shape[1], k, generator=gen, dtype=S.dtype, device=S.device)
    for _ in range(3):
        Q = torch.linalg.qr(S.T @ torch.linalg.qr(Q).Q).Q
        Q = S @ Q
    Q = torch.linalg.qr(Q).Q
    U, s, Vt = (v.to(S) for v in torch.linalg.svd((Q.T @ S).cpu(), full_matrices=False))
    return Q @ U, s, Vt


def spectrum(D: Tensor, H: Tensor, most: int, seed: int = 0) -> tuple[Tensor, Tensor, Tensor, int]:
    """Leading singular vectors of D after scaling the rounding noise even, and how many stand out.

    Returns B, A with D ~ B A (all computed directions, strongest first) and the rank.
    """
    rows, cols = (H**2).mean(1).sqrt(), (H**2).mean(0).sqrt()
    noise = (H**2).mean().sqrt()
    rows, cols = rows / noise, cols / noise
    rows, cols = rows.clamp_min(1e-3), cols.clamp_min(1e-3)
    S = D / rows[:, None] / cols
    # the largest singular value that pure rounding noise of this size and shape would have
    floor = noise / math.sqrt(3) * (math.sqrt(D.shape[0]) + math.sqrt(D.shape[1]))
    small = min(D.shape)
    k = min(48, small)
    gen = torch.Generator(D.device).manual_seed(seed)
    drawn = False
    while True:
        U, s, Vt = _leading(S, k, gen)
        rank = int((s > 1.15 * floor).sum())
        if rank and not drawn and s[rank - 1] < 4 * floor:
            # weak directions: a few coarse entries can lift the noise above the formula, so draw
            # rounding errors of exactly these sizes and look
            drawn = True
            errors = torch.rand(H.shape, generator=gen, dtype=H.dtype, device=H.device)
            errors = errors.mul_(2).sub_(1).mul_(H).div_(rows[:, None]).div_(cols)
            floor = torch.maximum(floor, _leading(errors, k, gen)[1][0])
            del errors
            rank = int((s > 1.15 * floor).sum())
        if rank < 0.7 * k or k == small or k > 1.5 * most:
            break
        k = min(2 * k, small)
    q = s.sqrt()
    return U * q * rows[:, None], q[:, None] * Vt * cols, s / floor, rank


def _gram(w: Tensor, M: Tensor) -> Tensor:
    """For every row of w: M diag(w) M^T."""
    k = M.shape[0]
    i, j = torch.triu_indices(k, k, device=M.device)
    if k <= 64:
        half = w @ (M[i] * M[j]).T
    else:  # the table of products would be too large to hold at once
        half = torch.cat(
            [w @ (M[a] * M[b]).T for a, b in zip(i.split(2048), j.split(2048), strict=True)], 1
        )
    out = w.new_empty(w.shape[0], k, k)
    out[:, i, j] = half
    out[:, j, i] = half
    return out


def _solve(H: Tensor, g: Tensor) -> Tensor:
    d = H.diagonal(dim1=1, dim2=2)
    d += 1e-6 * d.mean(1, keepdim=True) + 1e-30
    L, bad = torch.linalg.cholesky_ex(H)
    x = torch.cholesky_solve(g[..., None], L)[..., 0]
    return torch.where((bad > 0)[:, None] | ~x.isfinite(), 0.0, x)


def _first(B: Tensor, A: Tensor, C: Tensor, W: Tensor, eps: float) -> Tensor:
    """Minimise a parabola that lies above the distance to every interval and touches it."""
    E = (B @ A - C) * W
    up, down = E - 1, -E - 1
    a, b = 0.25 / up.abs().clamp_min(eps), 0.25 / down.abs().clamp_min(eps)
    push = 2 * (b * down.clamp_min(0) - a * up.clamp_min(0)) * W
    return B + _solve(_gram((a + b) * W * W, A), push @ A.T)


def _newton(B: Tensor, A: Tensor, C: Tensor, W: Tensor, t: float) -> Tensor:
    """One checked Newton step for all rows of B on a smoothed distance, softened over t."""
    E = (B @ A).sub_(C).mul_(W)
    out = E.abs().sub_(1).div_(t)
    before = F.softplus(out).sum(1)
    p = out.sigmoid_()
    push = torch.copysign(p, E).mul_(W)
    curve = (p * (1 - p)).div_(t).add_(1e-3).mul_(W).mul_(W)
    step = -_solve(_gram(curve, A), push @ A.T)
    move = (step @ A).mul_(W)
    size = torch.zeros(len(B), 1, dtype=B.dtype, device=B.device)
    left = torch.arange(len(B), device=B.device)
    for trial in (1.0, 0.35, 0.1, 0.03):  # most rows are done after the first
        some = len(left) < len(B)
        G = torch.add(E[left] if some else E, move[left] if some else move, alpha=trial)
        after = F.softplus(G.abs_().sub_(1).div_(t)).sum(1)
        good = after <= before[left]
        size[left[good]] = trial
        left = left[~good]
        if not len(left):
            break
    return B + size * step


def _each(step: Callable, B: Tensor, A: Tensor, C: Tensor, W: Tensor, x: float) -> Tensor:
    """Apply a step to B in parts, to save memory. Its rows do not depend on each other."""
    n = max(1, min(PART // C.shape[1], TABLE // A.shape[0] ** 2))
    parts = zip(B.split(n), C.split(n), W.split(n), strict=True)
    return torch.cat([step(b, A, c, w, x) for b, c, w in parts])


def refine(B: Tensor, A: Tensor, C: Tensor, H: Tensor, rounds: int = 16) -> tuple[Tensor, Tensor]:
    """Move B A into the intervals C +- H as far as possible."""
    if rounds <= 0:
        return B, A
    W = 1 / H.clamp_min(H.median() / 256)  # tighter than this cannot be met in float32
    Ct, Wt = C.T, W.T
    for eps in (0.3, 0.2, 0.15):
        B = _each(_first, B, A, C, W, eps)
        A = _each(_first, A.T, B.T, Ct, Wt, eps).T
        B, A = balance(B, A)
    for i in range(rounds):
        t = max(0.02, 0.3 * (0.02 / 0.3) ** (i / max(1, 0.8 * rounds)))
        B = _each(_newton, B, A, C, W, t)
        A = _each(_newton, A.T, B.T, Ct, Wt, t).T
    return balance(B, A)


def balance(B: Tensor, A: Tensor) -> tuple[Tensor, Tensor]:
    """The same product with orthogonal columns in B and rows in A, both scaled by sqrt(s)."""
    Qb, Rb = torch.linalg.qr(B)
    Qa, Ra = torch.linalg.qr(A.T)
    U, s, Vt = (v.to(B) for v in torch.linalg.svd((Rb @ Ra.T).cpu()))
    q = s.sqrt()
    return Qb @ U * q, q[:, None] * (Vt @ Qa.T)

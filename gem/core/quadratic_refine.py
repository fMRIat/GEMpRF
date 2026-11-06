"""GEM's fine fit for any number of parameters d.

Around the grid winner, the score is modelled as a quadratic

    e(theta) = theta^T A theta + b^T theta + c,

fitted by least squares to the score *and* its gradient at the stencil neighbours: each neighbour gives
d + 1 equations (one value row, d derivative rows). The stationary point solves 2 A theta = -b. With
values and gradients the fit is determined by far fewer neighbours than a values-only fit, which is what
lets GEM refine without iterating.

Coefficient layout (``term_layout``), identical to GEM's hard-coded d = 3 layout for d = 3::

    [a_11, ..., a_dd,  a_12, a_13, ..., a_(d-1)d,  b_1, ..., b_d,  c]

Value row of a point x: ``x_i**2``, ``2 x_i x_j``, ``x_i``, ``1``. Derivative row k: ``2 x_k`` under
a_kk, ``2 x_j`` / ``2 x_i`` under a_ij for k = i / k = j, and ``1`` under b_k. ``design_rows`` evaluates
these in the same order of operations as `gem.space.coefficient_matrix._fill_M_rows`, so for d = 3 in
absolute coordinates the matrices are bit-identical (pinned by a test).

Coordinates. ``solve(..., center=None)`` fits in absolute coordinates, as GEM does today.
``center=winner`` fits in offsets from the winner: the same quadratic mathematically, but M is far better
conditioned (cond 3.5e4 -> 7.6 at d = 4); the step is returned in absolute coordinates either way.

Everything here is batched over a leading axis and works on NumPy or CuPy arrays.
"""
from functools import lru_cache

import numpy as np

from ._xp import array_namespace


@lru_cache(maxsize=None)
def term_layout(d):
    """((i, j) pairs of the quadratic terms), (linear indices), n_coefficients."""
    squares = tuple((i, i) for i in range(d))
    crosses = tuple((i, j) for i in range(d) for j in range(i + 1, d))
    return squares + crosses, tuple(range(d)), len(squares) + len(crosses) + d + 1


def num_coefficients(d):
    return term_layout(d)[2]


def design_rows(points, xp=None):
    """M for a batch of neighbourhoods.

    points : (..., n, d) neighbour coordinates (absolute or centred).
    returns: (..., n * (d + 1), n_coef); rows are neighbour-major: [value, d/dtheta_1, ..., d/dtheta_d]
             for neighbour 0, then neighbour 1, ...
    """
    xp = xp or array_namespace(points)
    points = xp.asarray(points, dtype=xp.float64)
    *batch, n, d = points.shape
    quad, lin, ncoef = term_layout(d)
    M = xp.zeros((*batch, n, d + 1, ncoef), dtype=xp.float64)
    x = [points[..., i] for i in range(d)]
    col = 0
    for (i, j) in quad:
        if i == j:
            M[..., 0, col] = x[i] ** 2
            M[..., 1 + i, col] = 2. * x[i]
        else:
            M[..., 0, col] = 2. * x[i] * x[j]
            M[..., 1 + i, col] = 2. * x[j]
            M[..., 1 + j, col] = 2. * x[i]
        col += 1
    for i in lin:
        M[..., 0, col] = x[i]
        M[..., 1 + i, col] = 1.
        col += 1
    M[..., 0, col] = 1.
    return M.reshape(*batch, n * (d + 1), ncoef)


def coefficients_to_abc(coef, d, xp=None):
    """Split (..., n_coef) coefficients into A (..., d, d) symmetric, b (..., d), c (...)."""
    xp = xp or array_namespace(coef)
    quad, _, ncoef = term_layout(d)
    A = xp.zeros((*coef.shape[:-1], d, d), dtype=coef.dtype)
    for col, (i, j) in enumerate(quad):
        A[..., i, j] = coef[..., col]
        A[..., j, i] = coef[..., col]
    nq = len(quad)
    return A, coef[..., nq:nq + d], coef[..., ncoef - 1]


def rhs_vector(values, gradients, xp=None):
    """Interleave (..., n) values and (..., n, d) gradients into (..., n * (d + 1)), neighbour-major."""
    xp = xp or array_namespace(values, gradients)
    stacked = xp.concatenate([values[..., None], gradients], axis=-1)
    return stacked.reshape(*stacked.shape[:-2], -1)


def solve(points, values, gradients, mask=None, center=None, damping=0.0, xp=None):
    """Fit the quadratic and return its stationary point.

    points    : (B, n, d) neighbour coordinates (absolute)
    values    : (B, n) score at the neighbours
    gradients : (B, n, d) score gradient at the neighbours
    mask      : (B, n) bool, True for neighbours that exist / are valid (default: all)
    center    : (B, d) or None. If given, fit in offsets from it (better conditioned).
    damping   : >= 0. Solves (2A - damping*I) step = -b instead of 2A step = -b, which shortens steps
                along flat or wrong-curvature directions (0 = GEM's behaviour).

    Returns a dict with ``theta`` (B, d) absolute stationary point, ``A``, ``b``, ``c`` (in the fitted
    coordinates), ``value`` (B,) the quadratic's value at theta, ``is_maximum`` (B,) bool (A negative
    definite) and ``coef``.

    Invalid neighbours are removed by zeroing their rows in M and in the right-hand side, which leaves
    the least-squares solution identical to fitting the valid rows only.
    """
    xp = xp or array_namespace(points, values, gradients)
    points = xp.asarray(points, dtype=xp.float64)
    B_, n, d = points.shape
    coords = points if center is None else points - xp.asarray(center, dtype=xp.float64)[:, None, :]
    M = design_rows(coords, xp)
    rhs = rhs_vector(xp.asarray(values, dtype=xp.float64), xp.asarray(gradients, dtype=xp.float64), xp)
    if mask is not None:
        row_mask = xp.repeat(xp.asarray(mask, dtype=bool), d + 1, axis=1)
        M = xp.where(row_mask[..., None], M, 0.0)
        rhs = xp.where(row_mask, xp.nan_to_num(rhs), 0.0)

    coef = xp.einsum("bij,bj->bi", xp.linalg.pinv(M), rhs)
    A, b, c = coefficients_to_abc(coef, d, xp)

    H = 2.0 * A
    if damping:
        H = H - damping * xp.eye(d)[None]
    step = xp.einsum("bij,bj->bi", xp.linalg.pinv(H), -b)
    value = xp.einsum("bi,bij,bj->b", step, A, step) + xp.einsum("bi,bi->b", b, step) + c
    is_max = xp.all(xp.linalg.eigvalsh(A) < 0, axis=-1)
    theta = step if center is None else step + xp.asarray(center, dtype=xp.float64)
    return dict(theta=theta, A=A, b=b, c=c, value=value, is_maximum=is_max, coef=coef)


def trust_region_clip(start, theta, steps, radius=1.0, grid_min=None, grid_max=None):
    """Shorten each step ``theta - start`` so that no parameter moves more than ``radius`` grid steps.

    The quadratic is fitted to the grid neighbours, i.e. within +-1 step of the winner; beyond that it
    is an extrapolation. Scaling the whole step (direction kept) back to the box of ``radius`` steps
    instead of accepting or reverting the extrapolated point measurably improves the fine fit (CPU study
    and GPU A/B of 2026-11-06, `.claude/multiparam-models-findings.md`: lower RMSE and fewer reverts at the
    aperture edge and at low CNR, interior unchanged or better). ``radius <= 0`` disables the clip.

    Grid boundary: a winner on the outermost grid value of an axis has no neighbour beyond it, so a step
    outward from there is extrapolation by construction and the only way to reach a truth outside the
    grid range (e.g. sigma above the largest grid sigma). If ``grid_min`` / ``grid_max`` are given, such
    outward components are not limited (inward ones are).

    start, theta : (B, d) arrays (NumPy or CuPy); steps : (d,) grid step per parameter, axes with a step
    of 0 (a fixed parameter) are not constrained; grid_min, grid_max : (d,) or None. NaN steps stay NaN
    (and are reverted downstream). Returns (clipped theta, bool mask of the clipped rows).
    """
    xp = array_namespace(start, theta)
    if radius is None or radius <= 0:
        return theta, xp.zeros(theta.shape[0], dtype=bool)
    steps = xp.asarray(steps, dtype=xp.float64)
    delta = theta - start
    scale = xp.broadcast_to(xp.where(steps > 0, steps * radius, xp.inf), delta.shape)
    if grid_min is not None and grid_max is not None:
        tol = 1e-9 * xp.where(steps > 0, steps, 1.0)
        at_max = xp.abs(start - xp.asarray(grid_max, dtype=xp.float64)) <= tol
        at_min = xp.abs(start - xp.asarray(grid_min, dtype=xp.float64)) <= tol
        outward = (at_max & (delta > 0)) | (at_min & (delta < 0))
        scale = xp.where(outward, xp.inf, scale)
    reach = xp.max(xp.abs(delta) / scale, axis=1)
    clipped = reach > 1.0
    alpha = xp.where(clipped, 1.0 / xp.where(clipped, reach, 1.0), 1.0)
    return start + alpha[:, None] * (theta - start), clipped


def clip_step(start, theta, max_alpha):
    """Shorten ``theta - start`` to ``start + min(1, max_alpha) * (theta - start)`` (feasible-region clip).

    ``max_alpha`` (B,) is the largest feasible fraction of the step, from the model's
    ``max_step_to_bounds``. Returns (clipped theta, clipped mask).
    """
    xp = array_namespace(start, theta, max_alpha)
    alpha = xp.clip(xp.asarray(max_alpha, dtype=xp.float64), 0.0, 1.0)
    clipped = alpha < 1.0
    return start + alpha[:, None] * (theta - start), clipped

"""GEM's fine fit for any number of parameters d.

Around the grid winner, the score is modelled as a quadratic

    e(theta) = theta^T A theta + b^T theta + c,

fitted by least squares to the score *and* its gradient at the stencil neighbours: each neighbour gives
d + 1 equations (one value row, d derivative rows). The stationary point solves 2 A theta = -b. With
values and gradients the fit is determined by far fewer neighbours than a values-only fit, which is what
lets GEM refine without iterating.

Coefficient layout (``term_layout``; for d = 3 the layout GEM hard-coded until 2026-11)::

    [a_11, ..., a_dd,  a_12, a_13, ..., a_(d-1)d,  b_1, ..., b_d,  c]

Value row of a point x: ``x_i**2``, ``2 x_i x_j``, ``x_i``, ``1``. Derivative row k: ``2 x_k`` under
a_kk, ``2 x_j`` / ``2 x_i`` under a_ij for k = i / k = j, and ``1`` under b_k.

Coordinates. GEM fits with ``center=winner``, i.e. in offsets from the winner: the same quadratic as in
absolute coordinates (which GEM used until 2026-11), but M is far better conditioned (cond 3.5e4 -> 7.6
at d = 4). The step is returned in absolute coordinates either way.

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


def solve(points, values, gradients, mask=None, center=None, method=None, diagnostics=False, xp=None):
    """Fit the quadratic and return its stationary point.

    points    : (B, n, d) neighbour coordinates (absolute)
    values    : (B, n) score at the neighbours
    gradients : (B, n, d) score gradient at the neighbours, or None to fit the values alone (a model without
                derived derivatives; the 3^d neighbourhood has enough points: 27 for 10 coefficients at d = 3).
                CPU study 2026-11-07 (`.claude/multiparam-models-findings.md` section 12): the gradients help the
                Gaussian clearly, the 4-parameter DoG and CSS about equally.
    mask      : (B, n) bool, True for neighbours that exist / are valid (default: all)
    center    : (B, d) or None. If given, fit in offsets from it (better conditioned).
    method    : "normal" solves the (n_coef x n_coef) normal equations M^T M coef = M^T rhs; "pinv" applies
                pinv(M). Default: "normal" with ``center`` (centred M is well conditioned, cond ~ 8 at
                d = 3, so squaring it is harmless) and "pinv" without. The normal equations keep the
                batched solve on small matrices, which CuPy handles in one batched call, while M itself
                is (n * (d + 1)) x n_coef, e.g. 108 x 10 for GEM's 27-point d = 3 neighbourhood.
    diagnostics : also return ``is_maximum`` (B,) bool, A negative definite (one eigvalsh per point).

    Returns a dict with ``theta`` (B, d) absolute stationary point, ``A``, ``b``, ``c`` (in the fitted
    coordinates), ``value`` (B,) the quadratic's value at theta, ``coef`` and, with ``diagnostics``,
    ``is_maximum``.

    Invalid neighbours are removed by zeroing their rows in M and in the right-hand side, which leaves
    the least-squares solution identical to fitting the valid rows only.
    """
    xp = xp or array_namespace(points, values)
    points = xp.asarray(points, dtype=xp.float64)
    B_, n, d = points.shape
    coords = points if center is None else points - xp.asarray(center, dtype=xp.float64)[:, None, :]
    M = design_rows(coords, xp)
    values = xp.asarray(values, dtype=xp.float64)
    if gradients is None:                                       # value rows only
        M, rhs, rows_per_point = M.reshape(B_, n, d + 1, -1)[:, :, 0, :], values, 1
    else:
        rhs, rows_per_point = rhs_vector(values, xp.asarray(gradients, dtype=xp.float64), xp), d + 1
    if mask is not None:
        row_mask = xp.repeat(xp.asarray(mask, dtype=bool), rows_per_point, axis=1)
        M = xp.where(row_mask[..., None], M, 0.0)
        rhs = xp.where(row_mask, xp.nan_to_num(rhs), 0.0)

    method = method or ("pinv" if center is None else "normal")
    if method == "normal":
        MtM = xp.einsum("bri,brj->bij", M, M)
        Mtr = xp.einsum("bri,br->bi", M, rhs)
        coef = xp.einsum("bij,bj->bi", xp.linalg.pinv(MtM), Mtr)
    elif method == "pinv":
        coef = xp.einsum("bij,bj->bi", xp.linalg.pinv(M), rhs)
    else:
        raise ValueError(method)
    A, b, c = coefficients_to_abc(coef, d, xp)

    step = xp.einsum("bij,bj->bi", xp.linalg.pinv(2.0 * A), -b)     # pinv: A can be singular
    value = xp.einsum("bi,bij,bj->b", step, A, step) + xp.einsum("bi,bi->b", b, step) + c
    theta = step if center is None else step + xp.asarray(center, dtype=xp.float64)
    out = dict(theta=theta, A=A, b=b, c=c, value=value, coef=coef)
    if diagnostics:
        out["is_maximum"] = xp.all(xp.linalg.eigvalsh(A) < 0, axis=-1)
    return out


def local_steps(axes, start, theta, steps):
    """(B, d) grid step per row: ``steps`` (d,) on uniform axes; on a non-uniform axis (e.g. log-spaced) the distance
    from the start's grid value to its neighbour in the direction of the step (the other neighbour at the axis end).

    axes : d sorted 1-D host arrays, the grid's values per parameter.
    """
    xp = array_namespace(start, theta)
    out = xp.broadcast_to(xp.asarray(steps, dtype=xp.float64), start.shape).copy()
    for k, values in enumerate(axes):
        values = np.asarray(values, dtype=np.float64)
        d = np.diff(values)
        if len(d) < 2 or np.allclose(d, np.median(d), rtol=1e-6, atol=0):
            continue
        a = xp.asarray(values)
        i = xp.argmin(xp.abs(a[None, :] - start[:, k:k + 1]), axis=1)
        up = a[xp.minimum(i + 1, len(values) - 1)] - a[i]
        down = a[i] - a[xp.maximum(i - 1, 0)]
        out[:, k] = xp.where(theta[:, k] >= start[:, k], xp.where(up > 0, up, down), xp.where(down > 0, down, up))
    return out


def trust_region_clip(start, theta, steps, radius=1.0, grid_min=None, grid_max=None, axes=None):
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

    Non-uniform axes: with ``axes`` (the grid's values per parameter) a step on a non-uniform axis is measured
    in the local grid step (local_steps), not in ``steps`` (the median spacing). On the DoG's log-spaced surround
    axis the median step is ~3x too small near 16 deg and too large near 1 deg; local steps halved 1 - R^2 and
    improved the noise-free position RMSE from 0.16 to 0.12 deg (CPU study, findings section 11).

    start, theta : (B, d) arrays (NumPy or CuPy); steps : (d,) grid step per parameter, axes with a step
    of 0 (a fixed parameter) are not constrained; grid_min, grid_max : (d,) or None. NaN steps stay NaN
    (and are reverted downstream). Returns (clipped theta, bool mask of the clipped rows).
    """
    xp = array_namespace(start, theta)
    if radius is None or radius <= 0:
        return theta, xp.zeros(theta.shape[0], dtype=bool)
    steps = xp.asarray(steps, dtype=xp.float64) if axes is None else local_steps(axes, start, theta, steps)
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


"""Stimulus coverage of a pRF: how much of it the stimulus ever reaches.

coverage = (sum over stimulated pixels of the pRF weight * pixel area) / (integral of the pRF over the plane)

for the peak-1 isotropic Gaussian, whose plane integral is 2 pi sigma^2. A pixel counts as stimulated if
the stimulus is non-zero there in any frame. Coverage near 1 means the whole pRF lies inside the
stimulated region; well below 1 means part of it was never probed, and position and size trade off along
a nearly flat ridge of the score. On the frozen pre-change baseline (2026-11-06, noise-free off-grid
truths) fits with coverage >= 0.8 missed the truth by more than half a grid step in <= 1% of cases, fits
with coverage 0.6-0.8 in 26% and below 0.6 in 79% -- so it is reported per vertex as a reliability measure.

The Gaussian is separable, so sum(mask * g_y g_x^T) = g_y^T mask g_x: one matrix product over all vertices
instead of an exponential per vertex and pixel.
"""
from ._xp import array_namespace


def stimulus_coverage(params, x_coords, y_coords, stimulated, chunk=8192, xp=None):
    """Coverage per vertex.

    params     : (V, >=3) array, columns mu_x, mu_y, sigma (sigma's sign is ignored)
    x_coords   : (cols,) x of each stimulus column;  y_coords : (rows,) y of each stimulus row
    stimulated : (rows, cols) bool, True where the stimulus is ever non-zero
    Returns (V,) in [0, 1]; NaN where the parameters are NaN.

    A single stimulus row is a 1-D stimulus (1-D Gaussian model): the pRF is then a 1-D Gaussian along x,
    whose integral is sqrt(2 pi) sigma, and mu_y is ignored.
    """
    xp = xp or array_namespace(params, x_coords, y_coords, stimulated)
    params = xp.asarray(params, dtype=xp.float64)
    x = xp.asarray(x_coords, dtype=xp.float64)
    y = xp.asarray(y_coords, dtype=xp.float64)
    mask = xp.asarray(stimulated, dtype=xp.float64)
    dx = float(abs(x[1] - x[0])) if x.shape[0] > 1 else 1.0
    dy = float(abs(y[1] - y[0])) if y.shape[0] > 1 else 1.0

    out = xp.empty(params.shape[0], dtype=xp.float64)
    for start in range(0, params.shape[0], chunk):
        p = params[start:start + chunk]
        mx, my, s = p[:, 0:1], p[:, 1:2], xp.abs(p[:, 2:3])
        gx = xp.exp(-(x[None, :] - mx) ** 2 / (2.0 * s ** 2))            # (B, cols)
        gy = xp.exp(-(y[None, :] - my) ** 2 / (2.0 * s ** 2))            # (B, rows)
        if y.shape[0] == 1:
            inside = (gx @ mask[0]) * dx
            out[start:start + chunk] = inside / (xp.sqrt(2.0 * xp.pi) * s[:, 0])
        else:
            inside = xp.sum((gy @ mask) * gx, axis=1) * dx * dy
            out[start:start + chunk] = inside / (2.0 * xp.pi * s[:, 0] ** 2)
    return xp.clip(out, 0.0, 1.0)

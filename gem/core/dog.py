"""Score of a difference-of-Gaussians pRF from its centre and surround regressors.

The DoG prediction is beta_c * s_c + beta_s * s_s, with s_c, s_s the Gaussian signals of the centre and the
surround (same position, sigma_c < sigma_s). Both amplitudes are linear and are profiled out, as GEM does for
the Gaussian's single amplitude. With the nuisance-projected, unit-norm signals s'_c, s'_s:

    p_c = y . s'_c,   p_s = y . s'_s,   r = s'_c . s'_s
    E   = (p_c^2 + p_s^2 - 2 r p_c p_s) / (1 - r^2)          (energy of the best fit)
    b_c = (p_c - r p_s) / (1 - r^2),   b_s = (p_s - r p_c) / (1 - r^2)

A DoG has an excitatory centre and a suppressive surround: b_c > 0 and b_s <= 0 (mrVista's constraint). The
allowed fits are therefore centre + suppressive surround, or the centre alone. Where the unconstrained fit violates
the constraint, the score is the centre alone, i.e. GEM's Gaussian score p_c (a fit without an excitatory centre,
e.g. a surround alone, is a negative response and never wins, as negative fits never win GEM's Gaussian argmax).
Otherwise the score is e = sqrt(E), in the same units as p_c and continuous across the boundary.
"""
from ._xp import array_namespace


def score(p_c, p_s, r, dp_c=None, dp_s=None, dr=None, xp=None):
    """Score e (...), centre/surround amplitudes in unit-norm units (b_c, b_s), and the gradient de (..., d).

    dp_c, dp_s, dr (..., d): derivatives of p_c, p_s and r with respect to the d parameters (optional).
    """
    xp = xp or array_namespace(p_c, p_s, r)
    den = 1.0 - r ** 2
    safe = xp.where(den > 1e-12, den, 1.0)
    b_c = (p_c - r * p_s) / safe
    b_s = (p_s - r * p_c) / safe
    E = (p_c ** 2 + p_s ** 2 - 2.0 * r * p_c * p_s) / safe
    both = (den > 1e-12) & (b_c > 0) & (b_s <= 0)
    e = xp.where(both, xp.sqrt(xp.maximum(E, 0.0)), p_c)
    b_c = xp.where(both, b_c, p_c)
    b_s = xp.where(both, b_s, 0.0)
    if dp_c is None:
        return e, b_c, b_s, None

    r_, pc, ps, E_, s = (a[..., None] for a in (r, p_c, p_s, E, safe))
    dE = (2 * pc * dp_c + 2 * ps * dp_s - 2 * dr * pc * ps - 2 * r_ * (dp_c * ps + pc * dp_s)) / s + E_ * 2 * r_ * dr / s
    de = xp.where(both[..., None], dE / (2.0 * xp.maximum(e, 1e-300)[..., None]), dp_c)
    return e, b_c, b_s, de


def grid_search(P, centre_cols, surround_cols, r, chunk=1 << 16, xp=None):
    """Best DoG grid point per vertex from the Gaussian basis scores, without forming the (V, N_dog) matrix.

    P (V, N_basis): y . s' for every basis signal. centre_cols, surround_cols, r (N_dog,): each DoG point's
    basis columns and the correlation of its two signals. Returns (winner index (V,), its score (V,)).
    """
    xp = xp or array_namespace(P, r)
    best = xp.full(P.shape[0], -xp.inf)
    win = xp.zeros(P.shape[0], dtype=xp.int64)
    for start in range(0, len(r), chunk):
        sl = slice(start, start + chunk)
        e = score(P[:, centre_cols[sl]], P[:, surround_cols[sl]], r[sl][None, :], xp=xp)[0]
        e = xp.where(xp.isfinite(e), e, -xp.inf)
        arg = xp.argmax(e, axis=1)
        val = e[xp.arange(e.shape[0]), arg]
        better = val > best
        best = xp.where(better, val, best)
        win = xp.where(better, arg + start, win)
    return win, best


def pair_terms(s_c, s_s, ds_c, ds_s, xp=None):
    """r = s'_c . s'_s and its derivatives with respect to (x, y, sigma_c, sigma_s).

    s_c, s_s (..., T): the two signals; ds_c, ds_s (3, ..., T): their derivatives with respect to (x, y, sigma).
    Returns r (...) and dr (..., 4).
    """
    xp = xp or array_namespace(s_c, s_s)
    dot = lambda a, b: xp.sum(a * b, axis=-1)                                      # noqa: E731
    r = dot(s_c, s_s)
    dr = xp.stack([dot(ds_c[0], s_s) + dot(s_c, ds_s[0]), dot(ds_c[1], s_s) + dot(s_c, ds_s[1]),
                   dot(ds_c[2], s_s), dot(s_c, ds_s[2])], axis=-1)
    return r, dr


def neighbour_vectors(p_c, p_s, r, dp_c3, dp_s3, dr, xp=None):
    """[e, de/dx, de/dy, de/dsigma_c, de/dsigma_s] (..., 5) for the fine fit.

    p_c, p_s, r (...): projections and correlation; dp_c3, dp_s3 (..., 3): derivatives of p_c (centre signal)
    and p_s (surround signal) with respect to their Gaussian's (x, y, sigma); dr (..., 4) from pair_terms.
    """
    xp = xp or array_namespace(p_c, p_s, r)
    zero = xp.zeros_like(p_c)[..., None]
    dp_c = xp.concatenate([dp_c3, zero], axis=-1)                                   # sigma_s does not move s_c
    dp_s = xp.concatenate([dp_s3[..., :2], zero, dp_s3[..., 2:]], axis=-1)          # sigma_c does not move s_s
    e, _, _, de = score(p_c, p_s, r, dp_c, dp_s, dr, xp=xp)
    return xp.concatenate([e[..., None], de], axis=-1)

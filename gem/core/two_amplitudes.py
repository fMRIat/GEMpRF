"""GEM's score for a model with two linear amplitudes: y ~ b_1 s_1 + b_2 s_2 (plus nuisance).

GEM profiles out a single amplitude as e = y . s'. With two regressors (e.g. a DoG's centre and surround, or
DN's activation and normalization terms) both amplitudes are profiled out the same way. With the
nuisance-projected, unit-norm signals s'_1, s'_2:

    p_1 = y . s'_1,   p_2 = y . s'_2,   r = s'_1 . s'_2
    E   = (p_1^2 + p_2^2 - 2 r p_1 p_2) / (1 - r^2)          (energy of the best fit)
    b_1 = (p_1 - r p_2) / (1 - r^2),   b_2 = (p_2 - r p_1) / (1 - r^2)

Sign rule: the first amplitude is positive (as only positive fits win GEM's Gaussian argmax) and the second has
the sign ``second_sign`` allows (-1: b_2 <= 0, e.g. a suppressive DoG surround, or DN's baseline term with the
regressor C u_n / (1 + C u_n), gem.model.prf_dn_model; +1: b_2 >= 0). Where the
unconstrained fit breaks the rule, the score is the first regressor alone, p_1 (GEM's one-amplitude score);
otherwise e = sqrt(E), in the same units as p_1 and continuous across the boundary.
"""
from ._xp import array_namespace


def score(p_c, p_s, r, dp_c=None, dp_s=None, dr=None, *, second_sign, xp=None):
    """Score e (...), the two amplitudes in unit-norm units (b_c, b_s), and the gradient de (..., d).

    p_c, p_s, r: p_1, p_2 and r above. dp_c, dp_s, dr (..., d): their derivatives with respect to the d
    parameters (optional). second_sign: -1 or +1, the allowed sign of the second amplitude.
    """
    xp = xp or array_namespace(p_c, p_s, r)
    den = 1.0 - r ** 2
    safe = xp.where(den > 1e-12, den, 1.0)
    b_c = (p_c - r * p_s) / safe
    b_s = (p_s - r * p_c) / safe
    E = (p_c ** 2 + p_s ** 2 - 2.0 * r * p_c * p_s) / safe
    both = (den > 1e-12) & (b_c > 0) & (second_sign * b_s >= 0)
    e = xp.where(both, xp.sqrt(xp.maximum(E, 0.0)), p_c)
    b_c = xp.where(both, b_c, p_c)
    b_s = xp.where(both, b_s, 0.0)
    if dp_c is None:
        return e, b_c, b_s, None

    r_, pc, ps, E_, s = (a[..., None] for a in (r, p_c, p_s, E, safe))
    dE = (2 * pc * dp_c + 2 * ps * dp_s - 2 * dr * pc * ps - 2 * r_ * (dp_c * ps + pc * dp_s)) / s + E_ * 2 * r_ * dr / s
    de = xp.where(both[..., None], dE / (2.0 * xp.maximum(e, 1e-300)[..., None]), dp_c)
    return e, b_c, b_s, de


def grid_search(P, centre_cols, surround_cols, r, *, second_sign, chunk=1 << 16, xp=None):
    """Best grid point per vertex from the scores of a shared signal basis, without forming the (V, N) matrix.

    P (V, N_basis): y . s' for every basis signal. centre_cols, surround_cols, r (N,): each grid point's two
    basis columns and the correlation of its two signals. Returns (winner index (V,), its score (V,)).
    """
    xp = xp or array_namespace(P, r)
    best = xp.full(P.shape[0], -xp.inf)
    win = xp.zeros(P.shape[0], dtype=xp.int64)
    for start in range(0, len(r), chunk):
        sl = slice(start, start + chunk)
        e = score(P[:, centre_cols[sl]], P[:, surround_cols[sl]], r[sl][None, :], second_sign=second_sign, xp=xp)[0]
        e = xp.where(xp.isfinite(e), e, -xp.inf)
        arg = xp.argmax(e, axis=1)
        val = e[xp.arange(e.shape[0]), arg]
        better = val > best
        best = xp.where(better, val, best)
        win = xp.where(better, arg + start, win)
    return win, best

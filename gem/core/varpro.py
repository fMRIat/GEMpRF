"""Scores for models with k linear amplitudes (variable projection), with sign constraints and ridge.

GEM scores a single regressor by ``e = y . s'`` where ``s'`` is the nuisance-projected, unit-norm model
signal: the amplitude is profiled out. With k regressors s'_1..s'_k (each nuisance-projected and unit
norm), the profiled fit energy is

    E = p^T G^{-1} p,     p_i = y . s'_i,     G_ij = s'_i . s'_j (+ ridge * I)

and the (normalised) amplitudes are ``beta' = G^{-1} p``; dividing by the norms of the projected
signals gives the amplitudes in data units. The score is ``e = sqrt(E)``: same units as GEM's ``y . s'``
and continuous where a constraint becomes active.

Sign constraints (e.g. DoG: centre > 0, surround <= 0; DN: A > 0, B >= 0) are handled exactly by
enumerating the active sets (2^k subsets; k <= 3 in practice): the best E among subsets whose
amplitudes satisfy the signs. For k = 1 with a positive amplitude this is ``max(p, 0)``, whose argmax
over a grid equals GEM's argmax of ``p`` whenever any grid point has p > 0.

Gradients: with dp/dtheta and dG/dtheta for the active subset,
    dE = 2 p^T G^{-1} dp - p^T G^{-1} dG G^{-1} p,     de = dE / (2 e).
"""
from itertools import combinations

import numpy as np

from ._xp import array_namespace


def energy(p, G, ridge=0.0, xp=None):
    """Unconstrained E (...,) and beta' (..., k) from p (..., k) and G (..., k, k)."""
    xp = xp or array_namespace(p, G)
    k = p.shape[-1]
    if ridge:
        G = G + ridge * xp.eye(k)
    beta = xp.linalg.solve(G, p[..., None])[..., 0]
    return xp.einsum("...i,...i->...", p, beta), beta


def _subsets(k):
    return [s for r in range(k, 0, -1) for s in combinations(range(k), r)]


def constrained_energy(p, G, signs=None, ridge=0.0, xp=None):
    """Best E over sign-feasible active sets.

    signs : length-k sequence of +1 (amplitude must be >= 0), -1 (<= 0) or 0 (free). None = all free.
    Returns E (...,), beta' (..., k) with zeros outside the active set, and active (..., k) bool.
    """
    xp = xp or array_namespace(p, G)
    k = p.shape[-1]
    signs = np.zeros(k) if signs is None else np.asarray(signs, dtype=np.float64)
    best_E = xp.zeros(p.shape[:-1], dtype=xp.float64)
    best_beta = xp.zeros(p.shape, dtype=xp.float64)
    best_active = xp.zeros(p.shape, dtype=bool)
    for subset in _subsets(k):
        idx = list(subset)
        E, b = energy(p[..., idx], G[..., idx, :][..., :, idx], ridge, xp)
        ok = xp.ones(E.shape, dtype=bool)
        for j, i in enumerate(idx):
            if signs[i] > 0:
                ok &= b[..., j] >= 0
            elif signs[i] < 0:
                ok &= b[..., j] <= 0
        take = ok & (E > best_E)
        best_E = xp.where(take, E, best_E)
        full_b = xp.zeros(p.shape, dtype=xp.float64)
        full_b[..., idx] = b
        best_beta = xp.where(take[..., None], full_b, best_beta)
        act = xp.zeros(p.shape, dtype=bool)
        act[..., idx] = True
        best_active = xp.where(take[..., None], act, best_active)
    return best_E, best_beta, best_active


def score(p, G, signs=None, ridge=0.0, xp=None):
    """e = sqrt(constrained E), plus beta' and the active set."""
    xp = xp or array_namespace(p, G)
    E, beta, active = constrained_energy(p, G, signs, ridge, xp)
    return xp.sqrt(xp.maximum(E, 0.0)), beta, active


def score_gradient(p, G, dp, dG, active, ridge=0.0, xp=None):
    """d e / d theta for the given active sets.

    p (..., k), G (..., k, k), dp (..., d, k), dG (..., d, k, k), active (..., k) bool.
    Inactive regressors are removed by zeroing their p/dp entries and replacing their G rows/columns by
    the identity, which leaves the active block's solution unchanged.
    """
    xp = xp or array_namespace(p, G, dp, dG)
    k = p.shape[-1]
    eye = xp.eye(k)
    a = active.astype(xp.float64)
    aa = a[..., :, None] * a[..., None, :]
    Ga = G * aa + eye * (1.0 - a)[..., None, :] * eye
    if ridge:
        Ga = Ga + ridge * eye * aa
    pa = p * a
    dpa = dp * a[..., None, :]
    dGa = dG * aa[..., None, :, :]
    w = xp.linalg.solve(Ga, pa[..., None])[..., 0]                        # G^-1 p
    dE = 2.0 * xp.einsum("...k,...dk->...d", w, dpa) - xp.einsum("...i,...dij,...j->...d", w, dGa, w)
    E = xp.einsum("...k,...k->...", pa, w)
    e = xp.sqrt(xp.maximum(E, 0.0))
    return xp.where(e[..., None] > 0, dE / (2.0 * xp.maximum(e, 1e-300)[..., None]), 0.0)

"""Tier-a (CPU) tests of gem.core.varpro: k-regressor scores with sign constraints.

Checked against an independent solver (scipy.optimize.lsq_linear with bounds) on random problems, against
the k = 2 closed form, and the gradient against finite differences of a smooth signal family.

    python -m pytest gem/tests/test_core_varpro.py -q
"""
import numpy as np
from scipy.optimize import lsq_linear

from gem.core import nuisance, varpro


def _problem(rng, T, k, collinear=0.0):
    S = rng.standard_normal((k, T))
    if collinear and k >= 2:
        S[1] = collinear * S[0] + (1 - collinear) * S[1]
    S, _ = nuisance.normalise(S)
    y = rng.standard_normal(T) + S.T @ rng.uniform(-2, 2, k)
    return S, y


def test_unconstrained_energy_matches_least_squares_and_closed_form():
    rng = np.random.default_rng(0)
    for _ in range(200):
        S, y = _problem(rng, 60, 2, collinear=rng.uniform(0, 0.9))
        p, G = S @ y, S @ S.T
        E, beta = varpro.energy(p, G)
        b_ls, *_ = np.linalg.lstsq(S.T, y, rcond=None)
        assert np.allclose(beta, b_ls) and np.isclose(E, y @ S.T @ b_ls)
        r = G[0, 1]
        assert np.isclose(E, (p[0] ** 2 + p[1] ** 2 - 2 * r * p[0] * p[1]) / (1 - r ** 2))


def test_constrained_energy_matches_bounded_least_squares():
    rng = np.random.default_rng(1)
    for k, signs in [(2, (1, -1)), (2, (1, 1)), (3, (1, -1, 0)), (1, (1,))]:
        for _ in range(150):
            S, y = _problem(rng, 50, k, collinear=rng.uniform(0, 0.8))
            lb = [0 if s > 0 else -np.inf for s in signs]
            ub = [0 if s < 0 else np.inf for s in signs]
            res = lsq_linear(S.T, y, bounds=(lb, ub), method="bvls", tol=1e-12)
            E_ref = y @ y - np.sum((y - S.T @ res.x) ** 2)
            E, beta, active = varpro.constrained_energy(S @ y, S @ S.T, signs)
            assert np.isclose(E, E_ref, rtol=1e-7, atol=1e-9), (k, signs, E, E_ref)
            assert np.allclose(beta, res.x, atol=1e-6)


def test_single_positive_regressor_is_rectified_projection():
    p = np.array([[0.7], [-0.4], [0.0]])
    G = np.ones((3, 1, 1))
    e, beta, active = varpro.score(p, G, signs=(1,))
    assert np.allclose(e, [0.7, 0.0, 0.0]) and active[:, 0].tolist() == [True, False, False]


def test_ridge_shrinks_amplitudes_of_collinear_regressors():
    rng = np.random.default_rng(2)
    S, y = _problem(rng, 80, 2, collinear=0.995)
    _, b0 = varpro.energy(S @ y, S @ S.T)
    _, b1 = varpro.energy(S @ y, S @ S.T, ridge=1e-2)
    assert np.linalg.norm(b1) < np.linalg.norm(b0)


def test_batched_shapes():
    rng = np.random.default_rng(3)
    p = rng.standard_normal((4, 5, 2))
    A = rng.standard_normal((4, 5, 2, 7))
    G = A @ np.swapaxes(A, -1, -2) / 7 + np.eye(2)
    e, beta, active = varpro.score(p, G, signs=(1, -1))
    assert e.shape == (4, 5) and beta.shape == active.shape == (4, 5, 2)


def test_gradient_matches_finite_differences():
    """Two unit-norm, nuisance-projected regressors depending smoothly on theta (a DoG-like pair)."""
    rng = np.random.default_rng(4)
    T = 120
    t = np.linspace(0, 1, T)
    Q = nuisance.dct_basis(T, 1)
    y = rng.standard_normal(T) + 3 * np.exp(-((t - 0.4) / 0.08) ** 2)

    def regressors(theta):
        mu, s1, s2 = theta
        raw = np.stack([np.exp(-((t - mu) / s1) ** 2), -np.exp(-((t - mu) / s2) ** 2)])
        S, _ = nuisance.normalise(nuisance.project_out(raw, Q))
        return S

    def e_of(theta, active):
        S = regressors(theta)
        p, G = S @ y, S @ S.T
        a = active.astype(float)
        Ga = G * np.outer(a, a) + np.diag(1 - a)
        pa = p * a
        return np.sqrt(pa @ np.linalg.solve(Ga, pa))

    theta = np.array([0.42, 0.07, 0.25])
    S = regressors(theta)
    p, G = S @ y, S @ S.T
    h = 1e-6
    dS = np.stack([(regressors(theta + h * np.eye(3)[i]) - regressors(theta - h * np.eye(3)[i])) / (2 * h) for i in range(3)])
    dp = dS @ y                                           # (d, k)
    dG = np.einsum("dkt,jt->dkj", dS, S) + np.einsum("kt,djt->dkj", S, dS)
    for active in (np.array([True, True]), np.array([True, False])):
        grad = varpro.score_gradient(p, G, dp, dG, active)
        fd = np.array([(e_of(theta + h * np.eye(3)[i], active) - e_of(theta - h * np.eye(3)[i], active)) / (2 * h)
                       for i in range(3)])
        assert np.allclose(grad, fd, rtol=1e-5, atol=1e-7), (active, grad, fd)


def test_dct_basis_matches_gem_orthomatrix_formula():
    """gem.core.nuisance.dct_basis is GEM's OrthoMatrix basis (written out here, OrthoMatrix needs a GPU)."""
    for T, nDCT in [(200, 1), (385, 3)]:
        tc = np.linspace(0, 2. * np.pi, T)[:, None]
        q, _ = np.linalg.qr(np.cos(tc.dot(np.arange(0, nDCT + 0.5, 0.5)[None, :])))
        q *= np.sign(q[0, 0])
        assert np.array_equal(nuisance.dct_basis(T, nDCT), q)
        x = np.random.default_rng(5).standard_normal((3, T))
        assert np.allclose(nuisance.project_out(x, q), x @ (np.eye(T) - q @ q.T))

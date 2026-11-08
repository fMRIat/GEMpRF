"""Tier-a (CPU) tests of gem.core.two_amplitudes (with the DoG's sign rule) and of the two-amplitude fit's helpers
(gem.fitting.two_amplitude_fit, with the DoG's regressors): the score against an independent bounded least-squares
solver, gradients by finite differences.

    python -m pytest gem/tests/test_core_two_amplitudes.py -q
"""
import numpy as np
from scipy.optimize import lsq_linear

from gem.core import two_amplitudes
from gem.fitting.two_amplitude_fit import neighbour_vectors, pair_terms
from gem.model.prf_DoG_model import PRFDoGModel

SURROUND = PRFDoGModel.second_sign
LAYOUT = PRFDoGModel.regressor_derivatives


def per_parameter(gaussian_derivatives, layout):
    """The Gaussian derivatives (x, y, sigma) of one regressor, arranged per DoG parameter (None: not moved)."""
    return [gaussian_derivatives[k] if k is not None else None for k in layout]


def score(*a, **k):
    return two_amplitudes.score(*a, second_sign=SURROUND, **k)


def _unit(v):
    return v / np.linalg.norm(v)


def _pair(rng, T=80, overlap=0.7):
    c = _unit(rng.standard_normal(T))
    s = _unit(overlap * c + rng.standard_normal(T) * (1 - overlap))
    return c, s


def test_score_is_the_best_fit_with_an_excitatory_centre():
    """Where the best fit with centre >= 0, surround <= 0 has an active centre, e^2 is its energy; where it does
    not (a surround alone), the score is the centre-only score: a DoG needs an excitatory centre."""
    rng = np.random.default_rng(0)
    checked = {"bounded": 0, "centre_only": 0}
    for _ in range(300):
        c, s = _pair(rng, overlap=rng.uniform(0.1, 0.95))
        y = rng.standard_normal(80) + rng.uniform(0, 3) * c - rng.uniform(-1, 2) * s
        e, b_c, b_s, _ = score(y @ c, y @ s, c @ s)
        res = lsq_linear(np.c_[c, s], y, bounds=([0, -np.inf], [np.inf, 0]), method="bvls", tol=1e-12)
        energy = y @ y - np.sum((y - np.c_[c, s] @ res.x) ** 2)
        if res.x[0] > 1e-9:
            assert np.isclose(e ** 2, energy, rtol=1e-7, atol=1e-9)
            assert np.allclose([b_c, b_s], res.x, atol=1e-6)
            checked["bounded"] += 1
        else:
            assert np.isclose(e, y @ c) and b_s == 0.0
            checked["centre_only"] += 1
    assert min(checked.values()) > 10, checked


def test_falls_back_to_the_centre_score_when_the_surround_would_be_facilitatory():
    rng = np.random.default_rng(1)
    c, s = _pair(rng)
    y = 2.0 * c + 1.5 * s                                # a positive surround: not a DoG
    e, b_c, b_s, _ = score(y @ c, y @ s, c @ s)
    assert np.isclose(e, y @ c) and b_s == 0.0


def test_gradient_matches_finite_differences():
    """A centre/surround pair that depends smoothly on 4 parameters."""
    rng = np.random.default_rng(2)
    T = 120
    t = np.linspace(0, 1, T)
    y = rng.standard_normal(T) * 0.3 + 3 * np.exp(-((t - 0.45) / 0.1) ** 2) - 1.2 * np.exp(-((t - 0.45) / 0.3) ** 2)

    def regressors(th):
        mu, w, s1, s2 = th
        c = _unit(w * np.exp(-((t - mu) / s1) ** 2) + (1 - w) * t)
        s = _unit(w * np.exp(-((t - mu) / s2) ** 2) + (1 - w) * t)
        return c, s

    def parts(th):
        c, s = regressors(th)
        return y @ c, y @ s, c @ s

    th = np.array([0.46, 0.9, 0.11, 0.33])
    h = 1e-6
    steps = h * np.eye(4)
    d = np.array([(np.array(parts(th + st)) - np.array(parts(th - st))) / (2 * h) for st in steps])   # (4, 3)
    p_c, p_s, r = parts(th)
    e, _, _, de = score(p_c, p_s, r, d[:, 0], d[:, 1], d[:, 2])
    fd = np.array([(score(*parts(th + st))[0] - score(*parts(th - st))[0]) / (2 * h) for st in steps])
    assert np.allclose(de, fd, rtol=1e-5, atol=1e-7), (de, fd)


def test_batched():
    rng = np.random.default_rng(3)
    p_c, p_s = rng.standard_normal((2, 5, 7))
    r = rng.uniform(0, 0.9, (5, 7))
    e, b_c, b_s, de = score(p_c, p_s, r, *rng.standard_normal((3, 5, 7, 4)))
    assert e.shape == b_c.shape == b_s.shape == (5, 7) and de.shape == (5, 7, 4)


def _dog_problem():
    from sim import reference as ref
    from sim import scenarios as sc
    stim = sc.bar_stimulus_2d(size=31, n_frames=80)
    rng = np.random.default_rng(4)
    xy = rng.uniform(-4, 4, (6, 2))
    sig = np.array([0.8, 1.5, 3.0, 6.0])
    basis = np.c_[np.repeat(xy, len(sig), 0), np.tile(sig, len(xy))]
    S, dS = ref.unit_signals(basis, stim)
    pairs = [(k * 4 + i, k * 4 + j) for k in range(6) for i in range(4) for j in range(i + 1, 4)]
    bc, bs = np.array(pairs).T
    y = (ref.predict("gaussian_2d", basis[[5]], [[1.0]], stim) - 0.15 * ref.predict("gaussian_2d", basis[[7]], [[1.0]], stim))
    Y = np.vstack([y, y + rng.standard_normal(y.shape) * 0.3])
    return stim, basis, S, dS, bc, bs, Y


def test_grid_search_equals_the_dense_argmax():
    _, _, S, _, bc, bs, Y = _dog_problem()
    P = Y @ S.T
    r = np.sum(S[bc] * S[bs], 1)
    win, best = two_amplitudes.grid_search(P, bc, bs, r, second_sign=SURROUND, chunk=7)
    dense = score(P[:, bc], P[:, bs], r[None])[0]
    assert np.array_equal(win, np.argmax(dense, 1)) and np.allclose(best, dense.max(1))


def test_pair_terms_and_neighbour_vectors_match_finite_differences_of_real_signals():
    from sim import reference as ref
    stim, basis, S, dS, bc, bs, Y = _dog_problem()
    y = Y[1]
    theta = np.array([basis[bc[3], 0], basis[bc[3], 1], basis[bc[3], 2], basis[bs[3], 2]])   # x, y, sigma_c, sigma_s

    def parts(th):
        sc_, dsc = ref.unit_signals(th[[0, 1, 2]], stim)
        ss_, dss = ref.unit_signals(th[[0, 1, 3]], stim)
        return sc_[0], ss_[0], dsc[:, 0], dss[:, 0]

    s_c, s_s, ds_c, ds_s = parts(theta)
    r, dr = pair_terms(s_c, s_s, per_parameter(ds_c, LAYOUT[0]), per_parameter(ds_s, LAYOUT[1]))
    dp = [np.array([0.0 if d is None else d @ y for d in per_parameter(ds, lay)]) for ds, lay in ((ds_c, LAYOUT[0]), (ds_s, LAYOUT[1]))]
    vec = neighbour_vectors(y @ s_c, y @ s_s, r, dp[0], dp[1], dr, SURROUND)
    h = 1e-6
    for k in range(4):
        st = h * np.eye(4)[k]
        a, b = parts(theta + st), parts(theta - st)
        assert np.isclose(dr[k], (a[0] @ a[1] - b[0] @ b[1]) / (2 * h), rtol=1e-5, atol=1e-8), k
        fd = (score(y @ a[0], y @ a[1], a[0] @ a[1])[0] - score(y @ b[0], y @ b[1], b[0] @ b[1])[0]) / (2 * h)
        assert np.isclose(vec[1 + k], fd, rtol=1e-5, atol=1e-7), (k, vec[1 + k], fd)
    assert np.isclose(vec[0], score(y @ s_c, y @ s_s, r)[0])


def test_second_sign_plus_allows_only_a_positive_second_amplitude():
    """The other sign rule (e.g. DN's normalization term): b_2 >= 0, else the first regressor alone."""
    rng = np.random.default_rng(5)
    for _ in range(200):
        c, s = _pair(rng, overlap=rng.uniform(0.1, 0.9))
        y = rng.standard_normal(80) + rng.uniform(0, 3) * c + rng.uniform(-2, 2) * s
        e, b1, b2, _ = two_amplitudes.score(y @ c, y @ s, c @ s, second_sign=+1)
        res = lsq_linear(np.c_[c, s], y, bounds=([0, 0], [np.inf, np.inf]), method="bvls", tol=1e-12)
        if res.x[0] > 1e-9 and res.x[1] > 1e-9:
            assert np.isclose(e ** 2, y @ y - np.sum((y - np.c_[c, s] @ res.x) ** 2), rtol=1e-7)
        elif b2 == 0.0:
            assert np.isclose(e, y @ c)

"""Tier-a (CPU) tests of gem.core.quadratic_refine, the d-generic fine fit.

    python -m pytest gem/tests/test_core_quadratic_refine.py -q
"""
from itertools import product

import numpy as np

from gem.core import quadratic_refine as qr


def _random_quadratic(rng, d):
    Q = np.linalg.qr(rng.standard_normal((d, d)))[0]
    A = -(Q * rng.uniform(0.5, 3.0, d)) @ Q.T            # negative definite: a maximum
    return A, rng.standard_normal(d), rng.standard_normal()


def _eval(A, b, c, X):
    return np.einsum("...i,ij,...j->...", X, A, X) + X @ b + c, 2.0 * X @ A + b


def _cube_neighbourhoods(rng, d, n_winners, steps, origin):
    """(B, 3^d, d) cube neighbourhoods around random grid points, and the winners (B, d)."""
    winners = origin + rng.integers(1, 5, (n_winners, d)) * steps
    offsets = np.array(list(product((-1, 0, 1), repeat=d))) * steps
    return winners[:, None, :] + offsets[None], winners


def test_term_layout():
    quad, lin, n = qr.term_layout(3)
    assert quad == ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)) and lin == (0, 1, 2) and n == 10
    assert [qr.num_coefficients(d) for d in range(1, 7)] == [3, 6, 10, 15, 21, 28]


def test_design_rows_d3_written_out():
    """The d = 3 rows GEM's refine has always used (value, d/dx, d/dy, d/dsigma for one point)."""
    x, y, s = 1.5, -2.0, 0.75
    expected = np.array([
        [x * x, y * y, s * s, 2 * x * y, 2 * x * s, 2 * y * s, x, y, s, 1],
        [2 * x, 0, 0, 2 * y, 2 * s, 0, 1, 0, 0, 0],
        [0, 2 * y, 0, 2 * x, 0, 2 * s, 0, 1, 0, 0],
        [0, 0, 2 * s, 0, 2 * x, 2 * y, 0, 0, 1, 0],
    ])
    assert np.allclose(qr.design_rows(np.array([[[x, y, s]]]))[0], expected, rtol=0, atol=1e-15)


def test_exact_quadratic_recovered_for_any_d():
    rng = np.random.default_rng(1)
    for d in range(2, 7):
        A, b, c = _random_quadratic(rng, d)
        truth = np.linalg.solve(2 * A, -b)
        steps = rng.uniform(0.2, 2.0, d)
        points, winners = _cube_neighbourhoods(rng, d, 10, steps, rng.uniform(-5, 5, d))
        e, g = _eval(A, b, c, points)
        for center, method in ((None, "pinv"), (winners, "normal"), (winners, "pinv")):
            out = qr.solve(points, e, g, center=center, method=method, diagnostics=True)
            assert np.allclose(out["theta"], truth, rtol=1e-6, atol=1e-6), (d, center is None, method)
            assert out["is_maximum"].all()
            assert np.allclose(out["value"], _eval(A, b, c, truth)[0], rtol=1e-6, atol=1e-6)


def test_masked_neighbours_are_ignored_even_with_garbage_values():
    rng = np.random.default_rng(2)
    d = 3
    A, b, c = _random_quadratic(rng, d)
    points, winners = _cube_neighbourhoods(rng, d, 5, np.full(d, 0.5), np.zeros(d))
    e, g = _eval(A, b, c, points)
    mask = np.ones(e.shape, dtype=bool)
    mask[:, -5:] = False
    e[:, -5:], g[:, -5:] = np.nan, 1e9
    out = qr.solve(points, e, g, mask, center=winners)
    assert np.allclose(out["theta"], np.linalg.solve(2 * A, -b), rtol=1e-8, atol=1e-8)


def test_normal_equations_match_pinv_on_a_non_quadratic_score():
    """The run's solver (centred normal equations) against the plain pseudo-inverse."""
    rng = np.random.default_rng(3)
    steps = np.array([0.54, 0.54, 0.64])
    points, winners = _cube_neighbourhoods(rng, 3, 50, steps, np.array([-2.0, -2.0, 0.5]))
    centre, width = np.array([0.3, -0.1, 1.9]), np.array([3.0, 4.0, 1.2])
    z = (points - centre) / width
    e = np.exp(-0.5 * np.sum(z ** 2, axis=-1))
    g = (-z / width) * e[..., None]
    a = qr.solve(points, e, g, center=winners, method="normal")["theta"]
    b = qr.solve(points, e, g, center=winners, method="pinv")["theta"]
    assert np.allclose(a, b, rtol=1e-9, atol=1e-9)


def test_centring_improves_conditioning():
    for d in (3, 4):
        offsets = np.array(list(product((-1, 0, 1), repeat=d))) * 0.5
        absolute = offsets + np.arange(1, d + 1) * 4.0
        assert np.linalg.cond(qr.design_rows(offsets[None])[0]) < np.linalg.cond(qr.design_rows(absolute[None])[0]) / 100


def test_values_only_recovers_an_exact_quadratic_and_ignores_masked_points():
    """gradients=None (a model without derivatives): the 3^d values alone determine the quadratic."""
    rng = np.random.default_rng(3)
    for d in range(2, 6):
        A, b, c = _random_quadratic(rng, d)
        points, winners = _cube_neighbourhoods(rng, d, 6, rng.uniform(0.2, 2.0, d), rng.uniform(-5, 5, d))
        e, _ = _eval(A, b, c, points)
        mask = np.ones(e.shape, dtype=bool)
        mask[:, 0] = False
        e[:, 0] = np.nan
        for center, method in ((winners, "normal"), (None, "pinv")):
            out = qr.solve(points, e, None, mask, center=center, method=method)
            assert np.allclose(out["theta"], np.linalg.solve(2 * A, -b), rtol=1e-6, atol=1e-6), (d, method)

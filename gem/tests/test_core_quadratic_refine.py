"""Tier-a (CPU) tests of gem.core.quadratic_refine, the d-generic fine fit.

Pins:
* the d = 3 design rows are bit-identical to GEM's hard-coded ``_fill_M_rows``;
* the whole d = 3 refine (GEM's per-point pinv table -> coefficients -> pinv(2A)(-b)) is reproduced on
  GEM's own grid and neighbourhoods;
* any d: an exact quadratic is recovered exactly from cube and star stencils, with masked neighbours,
  in absolute and centred coordinates; centring changes the conditioning, not the answer.

    python -m pytest gem/tests/test_core_quadratic_refine.py -q
"""
import numpy as np

from gem.core import quadratic_refine as qr
from gem.core.axis_grid import AxisGrid


def _random_quadratic(rng, d):
    Q = np.linalg.qr(rng.standard_normal((d, d)))[0]
    A = -(Q * rng.uniform(0.5, 3.0, d)) @ Q.T            # negative definite: a maximum
    return A, rng.standard_normal(d), rng.standard_normal()


def _eval(A, b, c, X):
    return np.einsum("...i,ij,...j->...", X, A, X) + X @ b + c, 2.0 * X @ A + b


def test_term_layout_matches_gem_for_d3():
    quad, lin, n = qr.term_layout(3)
    assert quad == ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)) and lin == (0, 1, 2) and n == 10
    assert [qr.num_coefficients(d) for d in range(1, 7)] == [3, 6, 10, 15, 21, 28]


def test_design_rows_bit_identical_to_gem_fill_M_rows():
    from gem.space.coefficient_matrix import NUM_LINEAR_EQUATIONS, NUM_UNKNOWN_COEFFICIENTS, _fill_M_rows

    rng = np.random.default_rng(0)
    pts = rng.uniform(-13.5, 13.5, (27, 3))
    pts[:, 2] = rng.uniform(0.5, 5, 27)
    M_gem = np.zeros((27 * NUM_LINEAR_EQUATIONS, NUM_UNKNOWN_COEFFICIENTS))
    for i, p in enumerate(pts):
        _fill_M_rows(M_gem, i, p)
    assert np.array_equal(qr.design_rows(pts[None])[0], M_gem)


def test_reproduces_gem_d3_refine_on_gem_grid():
    """GEM's precomputed pinv per grid point + coefficient reconstruction, against core.solve."""
    from gem.fitting.hpc_coefficient_matrix import CoefficientMatrix
    from gem.space.PRFSpace import PRFSpace
    from gem.space.coefficient_matrix import CoefficientMatix

    r, n = 13.5, 15
    xx = np.linspace(-r, r, n)
    x_mesh, y_mesh = np.meshgrid(xx, xx)
    sigmas = np.linspace(0.5, 5, 5)
    ps = PRFSpace(np.column_stack((y_mesh.ravel(), x_mesh.ravel())), PRFSpace.make_extra_dimensions(sigmas))
    ps.convert_spatial_to_multidim()
    ps.keep_validated_sampling_points(lambda P: np.where(P[:, 0] ** 2 + P[:, 1] ** 2 < r ** 2)[0])
    ps.compute_multidim_points_neighbours()
    mpinv = CoefficientMatix.Wrapper_Grids2MpInv_numba(ps.multi_dim_points_cpu, ps.multi_dim_points_vf_neighbours)

    # a smooth non-quadratic score: a Gaussian bump in parameter space
    centre, width = np.array([2.3, -1.7, 2.1]), np.array([4.0, 5.0, 1.5])
    def score(X):
        z = (X - centre) / width
        e = np.exp(-0.5 * np.sum(z ** 2, axis=-1))
        return e, (-z / width) * e[..., None]

    grid = AxisGrid.from_predicate({"x": xx, "y": xx, "sigma": sigmas}, lambda P: P[:, 0] ** 2 + P[:, 1] ** 2 < r ** 2)
    winners = np.arange(0, grid.num_valid, 7)
    gem_theta = []
    for w in winners:
        nb = np.asarray(ps.multi_dim_points_vf_neighbours[w])                 # GEM's order
        e, g = score(nb)
        vec = np.concatenate([e[:, None], g], axis=1).ravel()
        coef = mpinv[w] @ vec                                                 # GEM's stored pinv(M)
        A, B, _ = CoefficientMatrix.create_cofficients_matrices_A_B_and_C_vectorized(coef[None])
        gem_theta.append(np.einsum("fij,fj->fi", np.linalg.pinv(2 * A), -B)[0])

    compact, _, points = grid.neighbours(winners, "cube")
    e, g = score(points)
    mask = compact >= 0
    ours_abs = qr.solve(points, e, g, mask)["theta"]
    ours_cen = qr.solve(points, e, g, mask, center=grid.points(winners))["theta"]
    gem_theta = np.array(gem_theta)
    assert np.allclose(ours_abs, gem_theta, rtol=1e-8, atol=1e-8)
    assert np.allclose(ours_cen, gem_theta, rtol=1e-6, atol=1e-6)


def test_exact_quadratic_recovered_for_any_d_and_stencil():
    rng = np.random.default_rng(1)
    for d in range(2, 7):
        A, b, c = _random_quadratic(rng, d)
        truth = np.linalg.solve(2 * A, -b)
        axes = {f"p{i}": np.linspace(-3, 3, 7) * rng.uniform(0.2, 2) + rng.uniform(-5, 5) for i in range(d)}
        grid = AxisGrid(axes)
        winners = rng.choice(grid.num_valid, 12, replace=False)
        for kind in ("cube", "star"):
            compact, _, points = grid.neighbours(winners, kind)
            e, g = _eval(A, b, c, points)
            mask = compact >= 0
            for center in (None, grid.points(winners)):
                out = qr.solve(points, e, g, mask, center=center)
                assert np.allclose(out["theta"], truth, rtol=1e-6, atol=1e-6), (d, kind, center is None)
                assert out["is_maximum"].all()
                assert np.allclose(out["value"], _eval(A, b, c, truth)[0], rtol=1e-6, atol=1e-6)


def test_masked_neighbours_are_ignored_even_with_garbage_values():
    rng = np.random.default_rng(2)
    d = 4
    A, b, c = _random_quadratic(rng, d)
    grid = AxisGrid({f"p{i}": np.linspace(-1, 1, 5) for i in range(d)})
    compact, _, points = grid.neighbours(rng.choice(grid.num_valid, 5, replace=False), "star")
    e, g = _eval(A, b, c, points)
    mask = compact >= 0
    mask[:, -2:] = False
    e[:, -2:], g[:, -2:] = np.nan, 1e9
    out = qr.solve(points, e, g, mask)
    assert np.allclose(out["theta"], np.linalg.solve(2 * A, -b), rtol=1e-8, atol=1e-8)


def test_star_stencil_is_full_rank_and_centring_improves_conditioning():
    for d in range(2, 9):
        grid = AxisGrid({f"p{i}": np.linspace(0, 1, 5) * (i + 1) + 3 * i for i in range(d)})
        w = grid.to_compact(grid.flat_index(np.full(d, 2)))
        _, offsets, points = grid.neighbours([w], "star")
        M_abs, M_cen = qr.design_rows(points)[0], qr.design_rows(offsets)[0]
        assert np.linalg.matrix_rank(M_cen) == qr.num_coefficients(d), d
        if d >= 3:
            assert np.linalg.cond(M_cen) < np.linalg.cond(M_abs), d


def test_damping_shortens_the_step_and_clip_step():
    rng = np.random.default_rng(3)
    A, b, c = _random_quadratic(rng, 3)
    grid = AxisGrid({f"p{i}": np.linspace(-1, 1, 5) for i in range(3)})
    w = grid.to_compact(grid.flat_index(np.array([2, 2, 2])))
    compact, _, points = grid.neighbours([w], "cube")
    e, g = _eval(A, b, c, points)
    free = qr.solve(points, e, g, compact >= 0)["theta"]
    damped = qr.solve(points, e, g, compact >= 0, damping=5.0)["theta"]
    assert np.linalg.norm(damped) < np.linalg.norm(free)

    start = np.zeros((2, 3))
    clipped, was = qr.clip_step(start, np.ones((2, 3)), np.array([0.25, 3.0]))
    assert np.allclose(clipped, [[0.25] * 3, [1.0] * 3]) and was.tolist() == [True, False]

"""Tier-a (CPU) tests of the on-demand fine fit (PRFSpace.neighbour_columns + RefineFit).

Until 2026-11 GEM precomputed every grid point's neighbourhood and design-matrix pseudo-inverse at setup.
Both are now computed for the winners only. Pinned here:

* the neighbourhood equals its definition (9 nearest xy grid points x -1/0/+1 along each extra dimension,
  validated points only) for GEM's grid, for two extra dimensions, and for an irregular custom xy grid;
* the refined parameters equal the pre-2026-11 formula (pseudo-inverse of the design matrix in absolute
  coordinates over the valid neighbours, then pinv(2A)(-b)) on GEM's grid.

    python -m pytest gem/tests/test_refine_on_demand.py -q
"""
from itertools import product

import numpy as np

from gem.core import quadratic_refine as qr
from gem.fitting.hpc_refine_fit import RefineFit
from gem.space.PRFSpace import PRFSpace


def _space(points_xy, extra, valid=None):
    ps = PRFSpace(points_xy, PRFSpace.make_extra_dimensions(*extra))
    ps.convert_spatial_to_multidim()
    if valid is not None:
        ps.keep_validated_sampling_points(lambda P: np.where(valid(P))[0])
    return ps


def _gem_grid(n=21, r=13.5, sigmas=np.linspace(0.5, 5, 5)):
    xx = np.linspace(-r, r, n)
    x_mesh, y_mesh = np.meshgrid(xx, xx)
    return _space(np.column_stack((y_mesh.ravel(), x_mesh.ravel())), [sigmas],
                  valid=lambda P: P[:, 0] ** 2 + P[:, 1] ** 2 < r ** 2)


def _brute_force_neighbours(ps, w, extra, k=9):
    """Definition: k nearest xy points (by distance) x every extra index within +-1, validated only."""
    pts = ps.multi_dim_points_cpu
    xy = ps.points_xy
    p = pts[w]
    d2 = np.sum((xy - p[:2]) ** 2, axis=1)
    near_xy = xy[np.argsort(d2, kind="stable")[:k]]
    idx = [int(np.argmin(np.abs(np.asarray(e) - p[2 + j]))) for j, e in enumerate(extra)]
    out = set()
    for q_xy in near_xy:
        for off in product((-1, 0, 1), repeat=len(extra)):
            ii = [i + o for i, o in zip(idx, off)]
            if any(i < 0 or i >= len(e) for i, e in zip(ii, extra)):
                continue
            q = np.concatenate([q_xy, [e[i] for e, i in zip(extra, ii)]])
            hit = np.flatnonzero(np.all(np.isclose(pts, q), axis=1))
            out.update(hit.tolist())
    return out


def _check_against_definition(ps, extra, winners):
    cols = ps.neighbour_columns(winners)
    for row, w in zip(cols, winners):
        assert set(row[row >= 0].tolist()) == _brute_force_neighbours(ps, w, extra), w


def test_neighbours_on_gem_grid_match_the_definition():
    ps = _gem_grid()
    _check_against_definition(ps, [np.linspace(0.5, 5, 5)], np.arange(0, len(ps.multi_dim_points_cpu), 7))


def test_neighbours_with_two_extra_dimensions_use_the_grid_order():
    """Two extra dimensions (e.g. DoG sigma1, sigma2): the old precompute flattened them in the wrong order."""
    xx = np.linspace(-4, 4, 7)
    x_mesh, y_mesh = np.meshgrid(xx, xx)
    extra = [np.array([0.5, 1.0, 2.0, 3.0]), np.array([2.0, 4.0, 8.0])]
    ps = _space(np.column_stack((y_mesh.ravel(), x_mesh.ravel())), extra, valid=lambda P: P[:, 3] > P[:, 2])
    _check_against_definition(ps, extra, np.arange(len(ps.multi_dim_points_cpu)))


def test_neighbours_on_an_irregular_custom_xy_grid():
    rng = np.random.default_rng(0)
    extra = [np.linspace(0.5, 4, 4)]
    ps = _space(rng.uniform(-10, 10, (150, 2)), extra)
    _check_against_definition(ps, extra, np.arange(0, len(ps.multi_dim_points_cpu), 3))


def test_refine_matches_the_pre_change_formula_on_gem_grid():
    ps = _gem_grid(n=15)
    pts = ps.multi_dim_points_cpu
    centre, width = np.array([2.3, -1.7, 2.1]), np.array([4.0, 5.0, 1.5])

    def score(X):                       # a smooth, non-quadratic score with its gradient
        z = (X - centre) / width
        e = np.exp(-0.5 * np.sum(z ** 2, axis=-1))
        return e, (-z / width) * e[..., None]

    winners = np.arange(0, len(pts), 5)
    cols = RefineFit.get_neighbour_columns(ps, winners)
    e, g = score(pts[np.where(cols >= 0, cols, 0)])
    vecs = np.concatenate([e[..., None], g], axis=-1)
    new = RefineFit.get_refined_fit_results(ps, winners, vecs, cols)

    old = []
    for w, row in zip(winners, cols):
        nb = pts[row[row >= 0]]
        ew, gw = score(nb)
        M = qr.design_rows(nb[None])[0]
        coef = np.linalg.pinv(M) @ np.concatenate([ew[:, None], gw], axis=1).ravel()
        A, b, _ = qr.coefficients_to_abc(coef, 3)
        old.append(np.linalg.pinv(2 * A) @ -b)
    assert np.allclose(new, np.array(old), rtol=1e-6, atol=1e-6)

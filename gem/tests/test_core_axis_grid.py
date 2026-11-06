"""Tier-a (CPU) tests of gem.core.axis_grid.

The key pin: for GEM's (x, y, sigma) grid with the disc validity rule, the index-arithmetic ``cube``
stencil gives exactly the neighbour sets GEM's KD-tree search (PRFSpace.compute_multidim_points_neighbours)
gives today, for every valid point -- so computing neighbours on demand changes nothing about which
neighbours the fine fit uses.

    python -m pytest gem/tests/test_core_axis_grid.py -q
"""
import numpy as np

from gem.core.axis_grid import AxisGrid


def _disc(r):
    return lambda P: P[:, 0] ** 2 + P[:, 1] ** 2 < r ** 2


def test_cube_stencil_equals_gem_kdtree_neighbourhoods():
    from gem.space.PRFSpace import PRFSpace

    r, n = 13.5, 21
    xx = np.linspace(-r, r, n)
    x_mesh, y_mesh = np.meshgrid(xx, xx)
    points_xy = np.column_stack((y_mesh.ravel(), x_mesh.ravel()))
    sigmas = np.linspace(0.5, 5, 5)
    ps = PRFSpace(points_xy, additional_dimensions=PRFSpace.make_extra_dimensions(sigmas))
    ps.convert_spatial_to_multidim()
    ps.keep_validated_sampling_points(lambda P: np.where(P[:, 0] ** 2 + P[:, 1] ** 2 < r ** 2)[0])
    ps.compute_multidim_points_neighbours()

    grid = AxisGrid.from_predicate({"mu_x": xx, "mu_y": xx, "sigma": sigmas}, _disc(r))
    assert np.array_equal(grid.points(), ps.multi_dim_points_cpu)

    compact, _, points = grid.neighbours(np.arange(grid.num_valid), "cube")
    for k, full in enumerate(ps.multi_dim_points_neighbours_flat_indices):
        mapped = np.ravel(ps.get_full_2_validated_indices(np.asarray(full).ravel().astype(np.int64), invalid_key_value=-1))
        gem = {int(v) for v in mapped if v is not None and int(v) >= 0}
        mine = set(compact[k][compact[k] >= 0].tolist())
        assert gem == mine, (k, sorted(gem ^ mine))
        assert np.allclose(np.sort(np.asarray(ps.multi_dim_points_vf_neighbours[k]), axis=0),
                           np.sort(points[k][compact[k] >= 0], axis=0))


def test_index_round_trips_and_validity():
    grid = AxisGrid.from_predicate({"a": np.arange(4.0), "b": np.arange(5.0), "c": np.geomspace(1, 8, 3)},
                                   lambda P: P[:, 0] + P[:, 1] < 6)
    full = np.arange(grid.size)
    assert np.array_equal(grid.flat_index(grid.multi_index(full)), full)
    assert np.array_equal(grid.to_full(np.arange(grid.num_valid)), np.flatnonzero(grid.valid))
    assert np.array_equal(grid.to_compact(grid.to_full(np.arange(grid.num_valid))), np.arange(grid.num_valid))
    assert np.all(grid.to_compact(np.flatnonzero(~grid.valid)) == -1)
    assert np.all(grid.points()[:, 0] + grid.points()[:, 1] < 6)


def test_stencil_sizes_and_centre_first():
    axes = {f"p{i}": np.arange(5.0) for i in range(6)}
    for d in range(2, 7):
        grid = AxisGrid({k: v for k, v in list(axes.items())[:d]})
        cube, star = grid.stencil_offsets("cube"), grid.stencil_offsets("star")
        assert len(cube) == 3 ** d
        assert len(star) == (9 if d == 2 else 9 + 2 * (d - 2))
        assert not cube[0].any() and not star[0].any()
        assert len({tuple(o) for o in star}) == len(star)


def test_out_of_range_and_invalid_neighbours_are_minus_one():
    grid = AxisGrid.from_predicate({"x": np.arange(3.0), "y": np.arange(3.0)}, lambda P: ~((P[:, 0] == 1) & (P[:, 1] == 2)))
    corner = grid.to_compact(grid.flat_index(np.array([0, 0])))
    compact, offsets, _ = grid.neighbours([corner], "cube")
    assert (compact >= 0).sum() == 4            # (0,0), (0,1), (1,0), (1,1)
    assert np.allclose(offsets[0][compact[0] >= 0].min(axis=0), 0)


def test_periodic_axis_wraps_and_offsets_are_short():
    theta = np.arange(6) * np.pi / 6
    grid = AxisGrid({"x": np.arange(3.0), "theta": theta}, periodic={"theta": np.pi})
    w = grid.to_compact(grid.flat_index(np.array([1, 0])))           # theta = 0
    compact, offsets, points = grid.neighbours([w], "cube")
    assert np.all(compact >= 0)                                      # theta neighbours wrap, none missing
    assert np.allclose(np.sort(np.unique(np.round(offsets[0][:, 1], 12))), [-np.pi / 6, 0, np.pi / 6])
    assert np.isclose(points[0][:, 1].min(), -np.pi / 6)             # unwrapped next to the winner

"""Tier-a (CPU) tests of the refine trust region (gem.core.quadratic_refine.trust_region_clip and its use
in GEMpRFAnalysis.apply_trust_region), plus the config option that controls it.

Why it exists: a CPU study on the frozen baseline data (2026-11-06, with a prototype that reproduced GEM's
estimates to 1e-6 grid steps; summary in .claude/multiparam-models-findings.md) and the GPU A/B that
followed found that shortening the quadratic step to at most one grid step per parameter -- except outward
from the grid's edge -- lowers the error at the aperture edge and at low CNR and reverts fewer fits,
without hurting interior fits.

    python -m pytest gem/tests/test_refine_trust_region.py -q
"""
import os
import shutil

import numpy as np

from gem.core.quadratic_refine import trust_region_clip

STEPS = np.array([0.5, 0.5, 0.6])


def test_short_steps_are_untouched_and_long_steps_scaled_along_their_direction():
    start = np.zeros((3, 3))
    theta = np.array([[0.2, -0.3, 0.1],          # inside the box
                      [1.5, 0.0, 0.0],           # 3 steps in x -> scaled by 1/3
                      [0.25, 0.25, 1.8]])        # 3 steps in sigma -> scaled by 1/3
    out, clipped = trust_region_clip(start, theta, STEPS, radius=1.0)
    assert clipped.tolist() == [False, True, True]
    assert np.array_equal(out[0], theta[0])
    assert np.allclose(out[1], theta[1] / 3) and np.allclose(out[2], theta[2] / 3)
    assert np.isclose(np.max(np.abs(out[1:]) / STEPS, axis=1), 1.0).all()


def test_radius_scales_the_box_and_zero_disables():
    start, theta = np.zeros((1, 3)), np.array([[1.5, 0.0, 0.0]])
    assert np.allclose(trust_region_clip(start, theta, STEPS, radius=2.0)[0], [[1.0, 0, 0]])
    out, clipped = trust_region_clip(start, theta, STEPS, radius=0.0)
    assert out is theta and not clipped.any()


def test_fixed_axes_and_nan_rows():
    start = np.zeros((2, 3))
    theta = np.array([[0.1, 0.1, 5.0], [np.nan, 0.0, 0.0]])
    out, _ = trust_region_clip(start, theta, np.array([0.5, 0.5, 0.0]), radius=1.0)
    assert np.array_equal(out[0], theta[0])           # step 0 = fixed parameter: not constrained
    assert np.isnan(out[1]).any()                      # NaN stays NaN -> reverted by the grid fallback


def test_gem_wrapper_uses_the_config_value():
    from gem.run.run_gem_prf_analysis import GEMpRFAnalysis

    class Cfg:
        refine_trust_region_steps = 1.0

    coarse = np.array([[1.0, 2.0, 1.0]])
    refined = np.array([[1.0 + 4 * 0.5, 2.0, 1.0]])
    out = GEMpRFAnalysis.apply_trust_region(refined.copy(), coarse, STEPS, Cfg)
    assert np.allclose(out, [[1.5, 2.0, 1.0]])
    Cfg.refine_trust_region_steps = 0.0
    assert np.array_equal(GEMpRFAnalysis.apply_trust_region(refined.copy(), coarse, STEPS, Cfg), refined)


def test_config_option_default_and_override():
    from gem.configs.config_manager import ConfigurationWrapper as cfg
    from sim import fixtures

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "temp", "trust_region_config")
    shutil.rmtree(out, ignore_errors=True)
    try:
        fixtures.main([out, "--suite", "quick", "--only", "on_grid"])
        cfg.load_configuration(run_type=None, config_filepath=os.path.join(out, "config.xml"))
        assert cfg.refine_trust_region_steps == 1.0                 # template value
        fixtures.main([out, "--suite", "quick", "--only", "on_grid", "--trust-region", "0"])
        cfg.load_configuration(run_type=None, config_filepath=os.path.join(out, "config.xml"))
        assert cfg.refine_trust_region_steps == 0.0

        # an older config without the attribute gets the default
        path = os.path.join(out, "config.xml")
        with open(path) as f:
            text = f.read()
        with open(path, "w") as f:
            f.write(text.replace(' trust_region_steps="0"', ""))
        cfg.load_configuration(run_type=None, config_filepath=path)
        assert cfg.refine_trust_region_steps == 1.0
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_steps_outward_from_the_grid_edge_are_not_limited():
    """A winner on the outermost grid value has no neighbour beyond it: a truth outside the grid range
    (e.g. sigma 8 on a grid ending at 5) can only be approached by extrapolating outward. The GPU A/B of
    2026-11-06 showed that clipping there made that case worse; inward steps stay limited."""
    lo, hi = np.array([-13.5, -13.5, 0.5]), np.array([13.5, 13.5, 5.0])
    start = np.array([[0.0, 0.0, 5.0],      # at sigma max
                      [0.0, 0.0, 5.0],
                      [0.0, 0.0, 0.5]])     # at sigma min
    theta = np.array([[0.0, 0.0, 6.5],      # outward: kept
                      [0.0, 0.0, 3.0],      # inward: clipped to one step
                      [0.0, 0.0, -1.0]])    # outward below the minimum: kept (abs() downstream)
    out, clipped = trust_region_clip(start, theta, STEPS, 1.0, grid_min=lo, grid_max=hi)
    assert np.allclose(out[0], theta[0]) and np.allclose(out[2], theta[2])
    assert np.allclose(out[1], [0.0, 0.0, 5.0 - 0.6]) and clipped.tolist() == [False, True, False]
    # a mixed step: outward in sigma (free) and 2 steps inward in x (limited) -> scaled by 1/2
    out, _ = trust_region_clip(np.array([[13.5, 0.0, 5.0]]), np.array([[12.5, 0.0, 7.0]]), STEPS, 1.0, lo, hi)
    assert np.allclose(out, [[13.0, 0.0, 6.0]])


def test_steps_on_a_non_uniform_axis_are_the_local_grid_steps():
    """A log-spaced axis (DoG surround): one step is the distance to the neighbouring grid value in the step's
    direction, not the median spacing; uniform axes keep ``steps`` exactly."""
    from gem.core.quadratic_refine import local_steps
    xy, sur = np.linspace(-2.0, 2.0, 5), np.geomspace(1.0, 16.0, 5)          # 1, 2, 4, 8, 16
    axes, steps = [xy, xy, sur], np.array([1.0, 1.0, np.median(np.diff(sur))])
    start = np.array([[0.0, 0.0, 8.0], [0.0, 0.0, 8.0], [0.0, 0.0, 1.0]])
    theta = np.array([[0.0, 0.0, 30.0], [0.0, 0.0, 2.0], [0.0, 0.0, 0.5]])
    assert np.allclose(local_steps(axes, start, theta, steps), [[1, 1, 8], [1, 1, 4], [1, 1, 1]])
    out, _ = trust_region_clip(start, theta, steps, 1.0, axes=axes)
    assert np.allclose(out[:, 2], [16.0, 4.0, 0.5])         # 8 -> 30 clipped to 16 (step 8), 8 -> 2 to 4 (step 4)
    assert np.array_equal(trust_region_clip(start, theta, [1.0, 1.0, 3.0], 1.0, axes=[xy, xy, xy])[0],
                          trust_region_clip(start, theta, [1.0, 1.0, 3.0], 1.0)[0])

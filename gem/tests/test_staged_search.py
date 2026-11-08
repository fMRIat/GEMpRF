"""Tests of GEM's staged search (gem.fitting.staged_fit): the candidate windows (CPU) and, on the GPU, that noise-free
truths on grid points inside the stimulus are found exactly with a window of 2 steps, with and without the fine fit. How close larger
windows come to the full search on noisy data is the window study (`.claude/multiparam-models-findings.md` section 16).

    python -m pytest gem/tests/test_staged_search.py -q --basetemp=gem/tests/temp/pytest
"""
import os
import shutil

import numpy as np
import pytest

from gem.space.PRFSpace import PRFSpace
from sim import evaluate, fixtures

HERE = os.path.dirname(os.path.abspath(__file__))


def _space():
    xx = np.linspace(-4, 4, 9)
    xm, ym = np.meshgrid(xx, xx)
    sp = PRFSpace(np.column_stack((xm.ravel(), ym.ravel())),
                  PRFSpace.make_extra_dimensions(np.linspace(0.5, 2, 4), np.array([1., 2, 3]), np.array([-1., 0, 1])))
    sp.convert_spatial_to_multidim()
    sp.keep_validated_sampling_points(lambda P: np.where((np.hypot(P[:, 0], P[:, 1]) < 4) & (P[:, 4] != 1))[0])
    sp.keep_points(np.arange(len(sp.multi_dim_points_cpu)) % 5 != 0)      # a coverage-style cut on top
    return sp


def test_window_columns_are_every_valid_point_in_the_window():
    sp, rng = _space(), np.random.default_rng(0)
    D, xy, sizes = sp.multi_dim_points_cpu, sp.points_xy, np.linspace(0.5, 2, 4)
    xy_rows, first = rng.integers(0, len(xy), 40), rng.integers(0, 4, 40)
    for window in (1, 2, 3):
        cols = sp.window_columns(xy_rows, first, window)
        for v in range(len(xy_rows)):
            brute = np.flatnonzero((np.abs(D[:, 0] - xy[xy_rows[v], 0]) <= window + 1e-9)
                                   & (np.abs(D[:, 1] - xy[xy_rows[v], 1]) <= window + 1e-9)
                                   & (np.abs(np.searchsorted(sizes, D[:, 2]) - first[v]) <= window))
            assert np.array_equal(np.sort(cols[v][cols[v] >= 0]), brute), (window, v)


def test_staged_search_config():
    from gem.configs.config_manager import ConfigurationWrapper as cfg

    out = os.path.join(HERE, "temp", "staged_fixture_config")
    shutil.rmtree(out, ignore_errors=True)
    try:
        fixtures.main([out, "--model", "elliptical_gaussian", "--suite", "quick", "--only", "on_grid", "--staged", "3"])
        cfg.load_configuration(run_type=None, config_filepath=os.path.join(out, "config.xml"))
        assert cfg.staged_search == {"enable": True, "window_steps": 3}
        fixtures.main([out, "--model", "elliptical_gaussian", "--suite", "quick", "--only", "on_grid"])
        cfg.load_configuration(run_type=None, config_filepath=os.path.join(out, "config.xml"))
        assert cfg.staged_search["enable"] is False
    finally:
        shutil.rmtree(out, ignore_errors=True)


def _run(out, model, extra):
    cupy = pytest.importorskip("cupy")
    try:
        cupy.cuda.runtime.getDeviceCount()
    except Exception as exc:
        pytest.skip(f"no usable GPU: {exc}")
    import gem

    shutil.rmtree(out, ignore_errors=True)
    fixtures.main([out, "--model", model, "--suite", "quick", "--seed", "3", "--gpus", os.environ.get("GEM_SIM_GPUS", "0")] + extra)
    gem.run(config_filepath=os.path.join(out, "config.xml"))
    return out


@pytest.mark.parametrize("model", ["elliptical_gaussian", "css", "dn"])
@pytest.mark.parametrize("refine", [False, True])
def test_window_of_two_steps_finds_on_grid_truths(model, refine):
    extra = (["--derivatives", "on_demand"] if model == "dn" else []) + ([] if refine else ["--no-refine"])
    out = _run(os.path.join(HERE, "temp", f"staged_{model}_w2_{'refine' if refine else 'grid'}"), model,
               extra + ["--staged", "2", "--only", "on_grid"])
    report = evaluate.evaluate(out)
    m = next(v for k, v in report.items() if k.endswith("cnr-inf_noise-white"))
    for name, v in m["interior"]["params"].items():
        assert v["max_abs"] <= 1e-5 * max(1.0, v["step"]), (model, refine, name, v)
    # At the aperture edge the Gaussian seed can land more than 2 steps from the model's truth (position and size trade
    # off there), so staged search misses some edge truths that the full search finds (GPU 2026-11-08, window 2:
    # elliptical 11/50, CSS 16/50, DN 38/50). Reported, not asserted: the window study measures it.
    print(f"{model} edge, within half a step: {m['edge']['within_half_step']:.2f}")


def test_an_empty_window_widens_to_the_nearest_valid_points():
    """The Gaussian seed grid is not cut like the model's grid (stimulus coverage, validity): a seed in a hole of the
    model's grid gets a wider window instead of an error (GPU 2026-11-08, CSS and DN at windows 1-2)."""
    from types import SimpleNamespace
    from gem.fitting.staged_fit import StagedFit

    model_space = _space()
    D = model_space.multi_dim_points_cpu
    model_space.keep_points(~((np.abs(D[:, 0]) <= 2) & (np.abs(D[:, 1]) <= 2)))       # a 5 x 5 hole of positions
    seed_space = PRFSpace(model_space.points_xy, PRFSpace.make_extra_dimensions(np.linspace(0.5, 2, 4)))
    seed_space.convert_spatial_to_multidim()
    fit = StagedFit(SimpleNamespace(neighbour_vectors=None, not_better=None, r2=None),
                    SimpleNamespace(space=seed_space, num_signals=0), model_space, 1)
    S = seed_space.multi_dim_points_cpu
    cols = fit.candidates(np.flatnonzero((S[:, 0] == 0) & (S[:, 1] == 0)))
    assert (cols >= 0).any(axis=1).all()
    assert np.abs(model_space.multi_dim_points_cpu[cols[cols >= 0]][:, :2]).max(axis=1).min() == 3.0


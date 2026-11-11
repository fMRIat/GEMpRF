"""Tests of GEM's staged search (gem.fitting.staged_fit): the candidate windows (CPU) and, on the GPU, that noise-free
truths on grid points inside the stimulus are found exactly with a window of 2 steps, with and without the fine fit. How close larger
windows come to the full search on noisy data is the window study (`.claude/multiparam-models-findings.md` section 16).

    python -m pytest gem/tests/test_staged_search.py -q --basetemp=gem/tests/temp/pytest
"""
import glob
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
        assert cfg.staged_search == {"enable": True, "window_steps": 3, "host_cache": "auto"}
        for mode in ("float32", "off"):
            fixtures.main([out, "--model", "elliptical_gaussian", "--suite", "quick", "--only", "on_grid", "--staged", "3", "--host-cache", mode])
            cfg.load_configuration(run_type=None, config_filepath=os.path.join(out, "config.xml"))
            assert cfg.staged_search["host_cache"] == mode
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


@pytest.mark.parametrize("model", ["elliptical_gaussian", "dn"])
def test_host_cache_gives_the_estimates_of_per_batch_synthesis(model):
    """The cached signals are the per-batch ones, synthesized once (HostCachedSignals). In float64 the estimates agree
    up to the rounding of the synthesis GEMMs over different column groupings (GPU 2026-11-08: bit-identical). In
    float32 only the grid winner is picked from the rounded signals; the fine fit reads float64 ones (fine fit on float32
    signals: DN noise-free truths moved by up to 0.04 deg). A near-tie can still flip the winner along DN's poorly
    determined normalization axes (GPU 2026-11-08: 1 of 100 vertices in two datasets, sigma_n or the gain one grid
    step apart, R^2 within 2.1e-6, x, y, size identical): x, y, size are asserted exact, R^2 to 1e-5, the rest
    printed. One- and two-amplitude fits (DN: two segments). DN with derivatives in the fine fit: from the neighbour
    scores alone (derivatives="auto" for DN) a winner one step away along sigma_n fits the quadratic over another
    neighbourhood, which moved x by 0.015 deg (GPU 2026-11-11)."""
    from sim.evaluate import read_estimates

    derivatives = ["--derivatives", "on_demand"] if model == "dn" else []
    runs = {}
    for mode in ("auto", "float32", "off"):
        out = _run(os.path.join(HERE, "temp", f"staged_{model}_cache-{mode}"), model,
                   ["--staged", "2", "--only", "on_grid", "--host-cache", mode] + derivatives)
        runs[mode] = {os.path.basename(f): read_estimates(f) for f in sorted(glob.glob(os.path.join(out, "results", "*_estimates.h5")))}
    assert runs["auto"].keys() == runs["off"].keys() == runs["float32"].keys() and runs["off"]
    exact, worst = ("Centerx0", "Centery0", "sigmaMajor", "sigmaMinor"), {}
    for mode in ("auto", "float32"):
        for name, cached in runs[mode].items():
            for key in sorted(set(cached) & set(runs["off"][name]) - {"_fallback_legend", "_duration_sec"}):
                a, b = (np.asarray(r[name][key], dtype=float) for r in (runs[mode], runs["off"]))
                if a.shape != b.shape:                                   # e.g. a near-tie changed which vertices revert
                    worst[mode, name, key] = (np.inf, max(a.size, b.size), max(a.size, b.size))
                    continue
                d = np.abs(a - b)
                worst[mode, name, key] = (float(np.nanmax(d)) if d.size else 0.0, int(np.count_nonzero(d > 1e-6)), d.size)
    for (mode, name, key), (dmax, n_over, n) in sorted(worst.items()):
        if dmax > 0:
            print(f"{model} {mode:7s} {name[:-len('_estimates.h5')]:55s} {key:18s} max |diff| {dmax:.2e}, {n_over}/{n} over 1e-6")
    for (mode, _, key), (dmax, _, _) in worst.items():
        if mode == "auto" or key in exact:
            assert dmax <= 1e-6, (mode, key, dmax)
        elif key == "R2":
            assert dmax <= 1e-5, (mode, key, dmax)


@pytest.mark.parametrize("name", ["elliptical_gaussian", "css", "dn"])
def test_a_coverage_cut_seed_always_has_a_model_point_at_its_own_position_and_size(name):
    """build_staged_fit cuts the Gaussian seed grid by stimulus coverage like the model's grid, so the model keeps a
    point at every seed's (x, y, size): window 0 is never empty. Without the cut it is (coimbra24 2026-11-08: seeds
    below the bars widened an elliptical batch's window to 24 steps, 49^4 candidates per vertex, 34.9 GB)."""
    from types import SimpleNamespace
    from gem.model.prf_css_model import PRFCSSModel
    from gem.model.prf_dn_model import PRFDNModel
    from gem.model.prf_elliptical_model import PRFEllipticalModel
    from gem.model.prf_gaussian_model import PRFGaussianModel
    from gem.run.run_gem_prf_analysis import GEMpRFAnalysis

    c = np.linspace(-10, 10, 81)                                  # a bar stimulus that leaves top and bottom empty
    yy = np.meshgrid(c, c, indexing="ij")[0]
    stimulus = SimpleNamespace(resampled_data=np.repeat((np.abs(yy) <= 4)[:, :, None], 3, axis=2).astype(float),
                               x_range_cpu=c, y_range_cpu=c)
    cfg = SimpleNamespace(default_spatial_grid={"min_coverage": 0.1},
                          default_sigmas={"min_sigma": 0.2, "max_sigma": 5, "num_sigmas": 8},
                          default_ellipticities={"num_ellipticities": 5, "max_aspect_ratio": 3},
                          default_exponents={"min_exponent": 0.05, "max_exponent": 1, "num_exponents": 5},
                          default_surround_sigmas={"min_sigma": 1, "max_sigma": 30, "num_sigmas": 6},
                          default_normalization_gains={"min_gain": 5, "max_gain": 2000, "num_gains": 4})
    model = object.__new__({"elliptical_gaussian": PRFEllipticalModel, "css": PRFCSSModel, "dn": PRFDNModel}[name])
    model.__dict__.update(_radius=10.0, _max_eps=float(np.log(3)), _fixed_log_n=None)    # __init__ compiles CUDA
    gaussian = object.__new__(PRFGaussianModel)
    gaussian._PRFGaussianModel__visual_field_radius = 10.0

    xx = np.linspace(-10, 10, 41)
    xy = np.column_stack([m.ravel() for m in np.meshgrid(xx, xx)])
    model_space = PRFSpace(xy, model.grid_axes(cfg))
    model_space.convert_spatial_to_multidim()
    model_space.keep_validated_sampling_points(model.get_validated_sampling_points_indices)
    GEMpRFAnalysis.cut_low_coverage_grid_points(cfg, model_space, model, stimulus)

    def empty_windows(cut):
        seed = PRFSpace(xy, PRFSpace.make_extra_dimensions(np.asarray(model_space.extra_dimensions[0])))
        seed.convert_spatial_to_multidim()
        seed.keep_validated_sampling_points(gaussian.get_validated_sampling_points_indices)
        if cut:
            GEMpRFAnalysis.cut_low_coverage_grid_points(cfg, seed, gaussian, stimulus)
        xy_rows, size_idx = np.divmod(seed.validated_full_indices, len(seed.extra_dimensions[0]))
        return int((~(model_space.window_columns(xy_rows, size_idx, 0) >= 0).any(axis=1)).sum())

    assert empty_windows(cut=False) > 0
    assert empty_windows(cut=True) == 0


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
    fit = StagedFit(SimpleNamespace(neighbour_vectors=None, not_better=None, r2=None, bytes_per_vertex=0),
                    SimpleNamespace(space=seed_space, num_signals=0, bytes_per_vertex=0), model_space, 1)
    S = seed_space.multi_dim_points_cpu
    cols = fit.candidates(np.flatnonzero((S[:, 0] == 0) & (S[:, 1] == 0)))
    assert (cols >= 0).any(axis=1).all()
    assert np.abs(model_space.multi_dim_points_cpu[cols[cols >= 0]][:, :2]).max(axis=1).min() == 3.0


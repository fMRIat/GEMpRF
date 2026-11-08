"""Tier-b (GPU) recovery of simulated elliptical Gaussian pRFs through GEM.

Truths with measured aspect ratios (below 2, Lerma-Usabiaga et al. 2021, scenarios.ELLIPSE_ASPECT_RATIO), uniform
orientation.

* convention check: refine off, noise-free truths on grid points are returned exactly with R^2 = 1 (GEM's elliptical
  kernels equal the independent reference ellipse);
* noise-free recovery of interior pRFs: position to sub-step accuracy; size and ellipticity, scored in the fit
  coordinates (evaluate.FIT_COORDINATES: no wrap-around in theta), are reported and tracked by the baseline;
* Theta and sigmaMinor are written with the estimates;
* no regression against ``testdata/sim_baselines/elliptical_gaussian_quick_metrics.json`` once recorded
  (GEM_SIM_RECORD_BASELINE=1).

    python -m pytest gem/tests/test_sim_recovery_elliptical.py -q -s
"""
import json
import os
import shutil

import numpy as np
import pytest

from sim import evaluate, fixtures
from test_sim_recovery_gaussian import _one

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "temp", "sim_recovery_elliptical")
BASELINE = os.path.join(HERE, "testdata", "sim_baselines", "elliptical_gaussian_quick_metrics.json")


def _run(out, extra):
    cupy = pytest.importorskip("cupy")
    try:
        cupy.cuda.runtime.getDeviceCount()
    except Exception as exc:
        pytest.skip(f"no usable GPU: {exc}")
    import gem

    shutil.rmtree(out, ignore_errors=True)
    fixtures.main([out, "--model", "elliptical_gaussian", "--suite", "quick", "--gpus", os.environ.get("GEM_SIM_GPUS", "0")] + extra)
    gem.run(config_filepath=os.path.join(out, "config.xml"))
    rep = evaluate.evaluate(out)
    evaluate.print_report(rep)
    return rep


@pytest.fixture(scope="module")
def report():
    rep = _run(OUT, ["--seed", "0"])
    if os.environ.get("GEM_SIM_RECORD_BASELINE") == "1":
        os.makedirs(os.path.dirname(BASELINE), exist_ok=True)
        with open(BASELINE, "w") as f:
            json.dump(rep, f, indent=1)
    return rep


@pytest.fixture(scope="module")
def grid_only_report():
    return _run(OUT + "_gridonly", ["--seed", "1", "--only", "on_grid", "--no-refine"])


def test_gem_elliptical_matches_the_independent_reference(grid_only_report):
    m = _one(grid_only_report, "on_grid", np.inf)
    for name, v in m["params"].items():
        assert v["max_abs"] <= 1e-5 * max(1.0, v["step"]), (name, v)
    assert m["r2"]["min"] > 1 - 1e-6, m["r2"]


def test_noise_free_off_grid_interior_position(report):
    m = _one(report, "off_grid", np.inf)["interior"]
    assert m["n"] >= 20, m
    for name in ("mu_x", "mu_y"):
        assert m["params"][name]["rmse_steps"] < 0.3, (name, m["params"][name])
    for name in ("size", "ellipticity_1", "ellipticity_2"):
        print(f"{name}, noise-free interior:", m["params"][name])


def test_theta_and_sigma_minor_are_written(report):
    name = "sim-ellipticalgaussian_set-offgrid_cnr-inf_noise-white"
    est = evaluate.read_estimates(os.path.join(OUT, "results", f"{name}_estimates.h5"))
    assert np.any(est["Theta"] != 0) and np.all(est["sigmaMinor"] > 0)


def test_no_regression_against_frozen_baseline(report):
    if not os.path.exists(BASELINE):
        pytest.skip(f"no frozen baseline at {BASELINE} (record one with GEM_SIM_RECORD_BASELINE=1)")
    with open(BASELINE) as f:
        problems = evaluate.compare(report, json.load(f))
    assert not problems, "\n".join(problems)


def test_all_estimates_are_feasible_and_consistent(report):
    """Every estimate of every dataset: finite, positive sizes, minor <= major, theta in [0, pi), R2 in [0, 1] (or a
    documented failure flag), coverage in [0, 1], and the written R2 equal to the best fit at the written parameters."""
    problems = evaluate.validity_problems(report)
    assert not problems, "\n".join(problems)

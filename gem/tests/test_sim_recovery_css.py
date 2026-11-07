"""Tier-b (GPU) recovery of simulated compressive-spatial-summation (CSS) pRFs through GEM.

Truths in the measured range (Kay et al. 2013, scenarios.CSS_*).

* convention check: refine off, noise-free truths on CSS grid points are returned exactly with R^2 = 1 (GEM's
  pre-HRF signal path equals the independent reference CSS);
* noise-free recovery of interior pRFs: position to sub-step accuracy; errors are scored in the coordinates GEM fits
  in (evaluate.FIT_COORDINATES): Kay's size sigma / sqrt(n) and log n are reported, and tracked by the baseline
  comparison. A bar stimulus hardly determines n: with x, y, sigma optimised exactly, doubling n changes 1 - R^2 of
  noise-free data by ~1e-5 (CPU study, `.claude/multiparam-models-findings.md` section 10);
* fixed_exponent: n is written as the fixed value, and noise-free on-grid truths with that n are found exactly;
* no regression against ``testdata/sim_baselines/css_quick_metrics.json`` once recorded (GEM_SIM_RECORD_BASELINE=1).

    python -m pytest gem/tests/test_sim_recovery_css.py -q -s
"""
import json
import os
import shutil

import numpy as np
import pytest

from sim import evaluate, fixtures
from test_model_css import _set_fixed_exponent
from test_sim_recovery_gaussian import _one

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "temp", "sim_recovery_css")
BASELINE = os.path.join(HERE, "testdata", "sim_baselines", "css_quick_metrics.json")
FIXED_N = float(np.geomspace(0.05, 1.0, 8)[3])          # a grid exponent (0.18), so some on-grid truths have it


def _run(out, extra, fixed_exponent=None):
    cupy = pytest.importorskip("cupy")
    try:
        cupy.cuda.runtime.getDeviceCount()
    except Exception as exc:
        pytest.skip(f"no usable GPU: {exc}")
    import gem

    shutil.rmtree(out, ignore_errors=True)
    fixtures.main([out, "--model", "css", "--suite", "quick", "--gpus", os.environ.get("GEM_SIM_GPUS", "0")] + extra)
    if fixed_exponent is not None:
        _set_fixed_exponent(os.path.join(out, "config.xml"), repr(fixed_exponent))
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


@pytest.fixture(scope="module")
def fixed_report():
    return _run(OUT + "_fixed", ["--seed", "2", "--only", "on_grid"], fixed_exponent=FIXED_N)


def test_fixed_exponent(fixed_report):
    name = "sim-css_set-ongrid_cnr-inf_noise-white"
    P = np.load(os.path.join(OUT + "_fixed", f"{name}_truth.npz"))["params"]
    est = evaluate.read_estimates(os.path.join(OUT + "_fixed", "results", f"{name}_estimates.h5"))
    assert np.allclose(est["exponent"][:len(P)], FIXED_N, rtol=1e-6)
    hit = np.isclose(P[:, 3], FIXED_N)
    assert hit.sum() >= 5, hit.sum()
    for k, field in enumerate(("Centerx0", "Centery0", "sigmaMajor")):
        assert np.max(np.abs(est[field][:len(P)][hit] - P[hit, k])) < 1e-4, field
    problems = evaluate.validity_problems(fixed_report)
    assert not problems, "\n".join(problems)


def test_gem_css_matches_the_independent_reference(grid_only_report):
    m = _one(grid_only_report, "on_grid", np.inf)
    for name, v in m["params"].items():
        assert v["max_abs"] <= 1e-5 * max(1.0, v["step"]), (name, v)
    assert m["r2"]["min"] > 1 - 1e-6, m["r2"]


def test_noise_free_off_grid_interior_position(report):
    m = _one(report, "off_grid", np.inf)["interior"]
    assert m["n"] >= 20, m
    for name in ("mu_x", "mu_y"):
        assert m["params"][name]["rmse_steps"] < 0.3, (name, m["params"][name])
    for name in ("size", "log_n"):
        print(f"{name}, noise-free interior:", m["params"][name])


def test_css_outputs_are_written(report):
    m = _one(report, "off_grid", np.inf)
    assert "coverage" in m, "stimulus_coverage missing"


def test_no_regression_against_frozen_baseline(report):
    if not os.path.exists(BASELINE):
        pytest.skip(f"no frozen baseline at {BASELINE} (record one with GEM_SIM_RECORD_BASELINE=1)")
    with open(BASELINE) as f:
        problems = evaluate.compare(report, json.load(f))
    assert not problems, "\n".join(problems)


def test_all_estimates_are_feasible_and_consistent(report):
    """Every estimate of every dataset: finite, positive sizes, R2 in [0, 1] (or a documented failure flag),
    coverage in [0, 1], and the written R2 equal to the best fit at the written parameters."""
    problems = evaluate.validity_problems(report)
    assert not problems, "\n".join(problems)

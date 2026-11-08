"""Tier-b (GPU) recovery of simulated divisive-normalization (DN) pRFs through GEM.

Truths from measured DoG and CSS values through prfmodel's init_div_norm_from_dog_css (scenarios.DN_*). The DN grid
is too large for precomputed derivative signals, so the fixtures use refine_fitting/@derivatives="on_demand".

* convention check: refine off, noise-free truths on DN grid points are returned exactly with R^2 = 1 (GEM's two
  pre-HRF regressors equal the independent reference DN);
* noise-free recovery of interior pRFs: position to within 0.4 grid steps (see the test); the other parameters (scored in the fit
  coordinates, evaluate.FIT_COORDINATES) are reported and tracked by the baseline comparison;
* no regression against ``testdata/sim_baselines/dn_quick_metrics.json`` once recorded (GEM_SIM_RECORD_BASELINE=1).

    python -m pytest gem/tests/test_sim_recovery_dn.py -q -s
"""
import json
import os
import shutil

import numpy as np
import pytest

from sim import evaluate, fixtures
from test_sim_recovery_gaussian import _one

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "temp", "sim_recovery_dn")
BASELINE = os.path.join(HERE, "testdata", "sim_baselines", "dn_quick_metrics.json")


def _run(out, extra):
    cupy = pytest.importorskip("cupy")
    try:
        cupy.cuda.runtime.getDeviceCount()
    except Exception as exc:
        pytest.skip(f"no usable GPU: {exc}")
    import gem

    shutil.rmtree(out, ignore_errors=True)
    fixtures.main([out, "--model", "dn", "--suite", "quick", "--derivatives", "on_demand",
                   "--gpus", os.environ.get("GEM_SIM_GPUS", "0")] + extra)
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


def test_gem_dn_matches_the_independent_reference(grid_only_report):
    m = _one(grid_only_report, "on_grid", np.inf)
    for name, v in m["params"].items():
        assert v["max_abs"] <= 1e-5 * max(1.0, v["step"]), (name, v)
    assert m["r2"]["min"] > 1 - 1e-6, m["r2"]


def test_noise_free_off_grid_interior_position(report):
    """Position within 0.4 grid steps (DoG and CSS: 0.3). Measured 0.29-0.34 steps (GPU, 2026-11-07, quick and
    standard sets). GEM's single quadratic step in five dimensions stops short of the optimum (1 - R^2 ~1.1e-3 at the
    estimates against 2.4e-7 at the truth). CPU studies that reproduce GEM's estimates found no remedy: values only
    0.27, other coordinates 0.28-0.29, twice as many sigma_n and/or C grid values 0.33-0.34 (12 vertices: current grid
    0.32). C itself is barely identifiable on this bar stimulus (`.claude/multiparam-models-findings.md` section 14)."""
    m = _one(report, "off_grid", np.inf)["interior"]
    assert m["n"] >= 20, m
    for name in ("mu_x", "mu_y"):
        assert m["params"][name]["rmse_steps"] < 0.4, (name, m["params"][name])
    for name in ("sigma_activation", "sigma_normalization", "log_normalization_gain"):
        print(f"{name}, noise-free interior:", m["params"][name])


def test_dn_outputs_are_written(report):
    m = _one(report, "off_grid", np.inf)
    assert "coverage" in m, "stimulus_coverage missing"


def test_no_regression_against_frozen_baseline(report):
    if not os.path.exists(BASELINE):
        pytest.skip(f"no frozen baseline at {BASELINE} (record one with GEM_SIM_RECORD_BASELINE=1)")
    with open(BASELINE) as f:
        problems = evaluate.compare(report, json.load(f))
    assert not problems, "\n".join(problems)


def test_all_estimates_are_feasible_and_consistent(report):
    """Every estimate of every dataset: finite, positive sizes, normalization wider than activation, positive gain,
    subtracted baseline, R2 in [0, 1] (or a documented failure flag), coverage in [0, 1], and the written R2 equal
    to the best fit at the written parameters."""
    problems = evaluate.validity_problems(report)
    assert not problems, "\n".join(problems)

"""Tier-b (GPU) recovery of simulated difference-of-Gaussians pRFs through GEM.

* convention check: refine off, noise-free truths on DoG grid points are returned exactly with R^2 = 1 (GEM's
  DoG, built from its Gaussian basis, equals the independent reference DoG);
* noise-free recovery of interior pRFs: position and centre size to sub-step accuracy. The surround size is
  only reported: it is weakly identifiable (the score changes by <0.1% when it halves or doubles), and its
  accuracy is tracked by the baseline comparison;
* no regression against ``testdata/sim_baselines/dog_quick_metrics.json`` once recorded (GEM_SIM_RECORD_BASELINE=1).

    python -m pytest gem/tests/test_sim_recovery_dog.py -q -s
"""
import json
import os
import shutil

import numpy as np
import pytest

from sim import evaluate, fixtures
from test_sim_recovery_gaussian import _one

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "temp", "sim_recovery_dog")
BASELINE = os.path.join(HERE, "testdata", "sim_baselines", "dog_quick_metrics.json")


def _run(out, extra):
    cupy = pytest.importorskip("cupy")
    try:
        cupy.cuda.runtime.getDeviceCount()
    except Exception as exc:
        pytest.skip(f"no usable GPU: {exc}")
    import gem

    shutil.rmtree(out, ignore_errors=True)
    fixtures.main([out, "--model", "dog", "--suite", "quick", "--gpus", os.environ.get("GEM_SIM_GPUS", "0")] + extra)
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


def test_gem_dog_matches_the_independent_reference(grid_only_report):
    m = _one(grid_only_report, "on_grid", np.inf)
    for name, v in m["params"].items():
        assert v["max_abs"] <= 1e-5 * max(1.0, v["step"]), (name, v)
    assert m["r2"]["min"] > 1 - 1e-6, m["r2"]


def test_noise_free_off_grid_interior_position_and_centre_size(report):
    """Position to sub-step accuracy. The centre size trades against the surround size, so the grid winner can land
    off along that ridge and one quadratic step recovers it only partly (CPU prototype: the same error with 8 or 16
    centre sizes and with trust regions of 1 or 2 steps). First GPU run, measured truths (scenarios.DOG_*):
    0.18 / 0.17 / 0.38 steps (0.10 / 0.09 / 0.25 deg); with local trust-region steps on the surround axis
    0.13 / 0.11 / 0.37 steps (findings section 11)."""
    m = _one(report, "off_grid", np.inf)["interior"]
    assert m["n"] >= 20, m
    for name, limit in (("mu_x", 0.3), ("mu_y", 0.3), ("sigma_center", 0.75)):
        assert m["params"][name]["rmse_steps"] < limit, (name, m["params"][name])
    print("surround size, noise-free interior:", m["params"]["sigma_surround"])


def test_dog_outputs_are_written(report):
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

"""Tier-b (GPU) recovery of simulated 1-D Gaussian pRFs (mu, sigma on a one-row stimulus) through GEM.

Same checks as test_sim_recovery_gaussian.py for the 2-D model: a convention check (refine off, noise-free
on-grid truths are returned exactly), noise-free recovery of interior pRFs, a working coverage measure, and
no regression against ``testdata/sim_baselines/gaussian_1d_quick_metrics.json`` once recorded
(``GEM_SIM_RECORD_BASELINE=1``).

    python -m pytest gem/tests/test_sim_recovery_gaussian_1d.py -q -s
"""
import json
import os
import shutil

import numpy as np
import pytest

from sim import evaluate, fixtures
from test_sim_recovery_gaussian import _one

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "temp", "sim_recovery_gaussian_1d")
BASELINE = os.path.join(HERE, "testdata", "sim_baselines", "gaussian_1d_quick_metrics.json")


def _run(out, extra):
    cupy = pytest.importorskip("cupy")
    try:
        cupy.cuda.runtime.getDeviceCount()
    except Exception as exc:
        pytest.skip(f"no usable GPU: {exc}")
    import gem

    shutil.rmtree(out, ignore_errors=True)
    fixtures.main([out, "--model", "gaussian_1d", "--suite", "quick",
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


def test_gem_1d_signals_match_the_independent_reference(grid_only_report):
    m = _one(grid_only_report, "on_grid", np.inf)
    for name, v in m["params"].items():
        assert v["max_abs"] <= 1e-5 * max(1.0, v["step"]), (name, v)
    assert m["r2"]["min"] > 1 - 1e-6, m["r2"]


def test_noise_free_on_grid_is_recovered(report):
    m = _one(report, "on_grid", np.inf)
    assert m["within_half_step"] >= 0.98, m
    assert m["r2"]["median"] > 0.999, m["r2"]


def test_noise_free_off_grid_interior_is_recovered_to_sub_step_accuracy(report):
    m = _one(report, "off_grid", np.inf)["interior"]
    assert m["n"] >= 20, m
    assert m["within_half_step"] >= 0.97, m
    for name, v in m["params"].items():
        assert v["rmse_steps"] < 0.25, (name, v)


def test_stimulus_coverage_is_written(report):
    m = _one(report, "off_grid", np.inf)
    assert "coverage" in m and 0 < m["coverage"]["frac_low"] < 1, m.get("coverage")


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

"""Concatenated runs (config BIDS/@run_type="concatenated", gem.signals.runs): a block's runs fitted together, each run
with its own stimulus and orthogonalization matrix, their signals and data stacked in time, one amplitude for all. GPU.

* a block of the same run twice gives the run's individual estimates: the stacked scores are sqrt(2) times the run's for
  every grid point, so the winners, the fine fit and the fallback are the same, and R^2 of the stacked fit is too --
  every model, the full and the staged search, one process and two workers, float32 search, derivatives in host
  memory (to the float32 rounding of the written estimates, as test_placement_and_precision);
* a block of three tasks seeing the same pRFs -- the stimulus, the stimulus played backwards and the stimulus's first
  140 of 200 frames (each its own stimulus, O, length and noise): noise-free on-grid truths are found exactly, with
  R^2 = 1, and with noise the block is at least as accurate as the mean of the single runs, RMSE per parameter and
  within half a step (sim.evaluate.compare: 2 standard errors of the difference to a mean of three runs). Not each
  run: the runs differ in stimulus, not only in noise, and where the error is mostly systematic one run can be lucky
  (2026-11-11, CSS off-grid at CNR 2.5, log_n RMSE in steps: block 2.86, runs 2.90 / 2.29 / 2.84, noise-free 2.69).
  Not the fallbacks, which rise with the data's quality (the block, with three runs' data: Gaussian on-grid 24
  vs 11-14 of 100, within half a step 0.75 vs 0.38-0.54). Every model, full search. (Each run normalized on its own, with one shared amplitude, missed DoG's
  noise-free truths by up to 0.14 deg here, 2026-11-11: the shorter run carries less signal.)

The block's BIDS tree links the simulated runs (sim.fixtures) as one subject per dataset.

    python -m pytest gem/tests/test_concatenated_runs.py -q -s
"""
import glob
import json
import os
import shutil
import xml.etree.ElementTree as ET

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
GPUS = os.environ.get("GEM_SIM_GPUS", "0")


@pytest.fixture(autouse=True)
def gpu():
    cupy = pytest.importorskip("cupy")
    try:
        cupy.cuda.runtime.getDeviceCount()
    except Exception as exc:
        pytest.skip(f"no usable GPU: {exc}")


def _sim(name, model, extra):
    from sim import fixtures
    out = os.path.join(HERE, "temp", name)
    shutil.rmtree(out, ignore_errors=True)
    fixtures.main([out, "--model", model, "--suite", "quick", "--seed", "0", "--gpus", GPUS.split(",")[0]] + extra)
    return out


def _datasets(out):
    with open(os.path.join(out, "manifest.json")) as f:
        return [d["name"] for d in json.load(f)["datasets"]]


def _individual(out):
    """{dataset: estimates} of the sim run's own (individual) fit."""
    import gem
    from sim.evaluate import read_estimates
    gem.run(config_filepath=os.path.join(out, "config.xml"))
    return {name: read_estimates(os.path.join(out, "results", f"{name}_estimates.h5")) for name in _datasets(out)}


def _concatenated(name, runs, workers="1", gpus=None):
    """Fit the blocks of ``runs`` [(sim dir, task, run)] -- dataset k of every run in block k -- and return {dataset:
    estimates} (the datasets named as in the first run)."""
    import gem
    from sim.evaluate import read_estimates
    base = os.path.join(HERE, "temp", name)
    shutil.rmtree(base, ignore_errors=True)
    names = _datasets(runs[0][0])
    stimuli = os.path.join(base, "stimuli")
    os.makedirs(stimuli)
    for out, task, run in runs:
        assert _datasets(out) == names
        stimulus = os.path.join(stimuli, f"task-{task}_apertures.nii.gz")
        if not os.path.exists(stimulus):                          # one per task (the same run twice: one task)
            os.symlink(glob.glob(os.path.join(out, "*_apertures.nii.gz"))[0], stimulus)
        for k, dataset in enumerate(names):
            func = os.path.join(base, "derivatives", "prfprepare", "analysis-01", f"sub-{k:02d}", "ses-01", "func")
            os.makedirs(func, exist_ok=True)
            os.symlink(os.path.join(out, f"{dataset}_bold.nii.gz"),
                       os.path.join(func, f"sub-{k:02d}_ses-01_task-{task}_run-{run}_hemi-L_bold.nii.gz"))

    cfg = os.path.join(base, "config.xml")
    tree = ET.parse(os.path.join(runs[0][0], "config.xml"))
    root = tree.getroot()
    bids = root.find(".//input_datasrc/BIDS")
    bids.set("enable", "True")
    bids.set("run_type", "concatenated")
    for tag, text in (("basepath", base), ("append_to_basepath", "derivatives, prfprepare"), ("results_anaylsis_id", "concat"),
                      ("analysis", "01"), ("sub", "all"), ("hemi", "all"), ("space", "all"), ("input_file_extension", ".nii.gz")):
        bids.find(tag).text = text
    concatenated = bids.find("concatenated")
    for item in concatenated.findall("concatenate_item"):
        concatenated.remove(item)
    for _, task, run in runs:
        item = ET.SubElement(concatenated, "concatenate_item")
        for tag, text in (("ses", "01"), ("task", task), ("run", run)):
            ET.SubElement(item, tag).text = text
    root.find(".//stimulus/directory").text = stimuli
    gpu = root.find(".//gpu")
    gpu.set("workers", workers)
    for g in gpu.find("additional_available_gpus").findall("gpu"):
        gpu.find("additional_available_gpus").remove(g)
    for g in (gpus or GPUS).split(",")[1:]:
        ET.SubElement(gpu.find("additional_available_gpus"), "gpu").text = g
    tree.write(cfg)
    gem.run(config_filepath=cfg)

    results = sorted(glob.glob(os.path.join(base, "derivatives", "prfanalyze-gem", "analysis-concat", "sub-*", "ses-01", "*_estimates.h5")))
    assert len(results) == len(names), results
    return {names[int(os.path.basename(p).split("_")[0][4:])]: read_estimates(p) for p in results}


def _assert_same(a, b):
    assert a.keys() == b.keys()
    for dataset, x in a.items():
        for field in sorted(set(x) - {"_duration_sec", "_fallback_legend"}):
            u, v = np.asarray(x[field]), np.asarray(b[dataset][field])
            if u.dtype.kind in "fc":
                assert np.allclose(u, v, rtol=1e-5, atol=1e-6, equal_nan=True), (dataset, field, np.nanmax(np.abs(u - v)))
            else:
                assert np.array_equal(u, v), (dataset, field)


@pytest.mark.parametrize("model, extra, workers", [
    ("gaussian_2d", [], "1"),
    ("gaussian_2d", [], "2"),
    ("css", [], "1"),
    ("dog", [], "1"),
    ("dn", [], "1"),
    ("elliptical_gaussian", ["--staged", "2"], "1"),
    ("gaussian_2d", ["--precision", "float32"], "1"),
    ("dog", ["--derivatives", "host"], "1"),
])
def test_a_block_of_the_same_run_twice_gives_the_individual_estimates(model, extra, workers):
    if workers == "2" and len(GPUS.split(",")) < 2:
        pytest.skip("two workers need two GPUs in GEM_SIM_GPUS")
    tag = "_".join([model] + [a.strip("-") for a in extra])
    out = _sim(f"concat_twice_{tag}", model, extra)
    individual = _individual(out)
    concatenated = _concatenated(f"concat_twice_{tag}_bids_{workers}", [(out, "bar", "01"), (out, "bar", "02")],
                                 workers=workers, gpus=GPUS if workers == "2" else GPUS.split(",")[0])
    _assert_same(individual, concatenated)


@pytest.mark.parametrize("model", ["gaussian_2d", "css", "dog", "dn", "elliptical_gaussian"])
def test_a_block_of_three_tasks_recovers_the_prfs_at_least_as_well_as_each_run(model):
    from sim import evaluate
    outs = {task: _sim(f"concat_{task}_{model}", model, extra) for task, extra in (
        ("fwd", []), ("bwd", ["--reverse", "--noise-seed", "1"]), ("short", ["--frames", "140", "--noise-seed", "2"]))}
    forward = outs["fwd"]
    for name in _datasets(forward):
        truths = [np.load(os.path.join(out, f"{name}_truth.npz"))["params"] for out in outs.values()]
        assert all(np.array_equal(truths[0], t) for t in truths[1:]), name   # the same pRFs in every run
    singles = []
    for out in outs.values():
        _individual(out)
        singles.append(evaluate.evaluate(out))
    concatenated = _concatenated(f"concat_three_tasks_{model}", [(out, task, "01") for task, out in outs.items()])
    report = {}
    for name, est in concatenated.items():
        truth = dict(np.load(os.path.join(forward, f"{name}_truth.npz")))
        report[name] = evaluate.dataset_metrics(truth, est)
        report[name].update(set=str(truth["set"]), cnr=float(truth["cnr"]), noise=str(truth["noise"]), model=model)
    evaluate.print_report(report)

    exact = next(name for name, m in report.items() if m["set"] == "on_grid" and not np.isfinite(m["cnr"]))
    for p, v in report[exact]["params"].items():
        assert v["rmse_steps"] < 1e-4, (p, v)
    assert report[exact]["r2"]["min"] > 1 - 1e-6, report[exact]["r2"]
    noisy = {name: m for name, m in report.items() if np.isfinite(m["cnr"])}
    problems = evaluate.compare(noisy, evaluate.mean_report(singles), baseline_runs=len(singles), fallbacks=False)
    assert not problems, "\n".join(problems)

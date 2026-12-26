"""Each BOLD file's own stimulus (prfprepare >= 9.0): which file is taken, how the workers share inputs of different
stimuli, and (GPU) that a run over several stimuli gives what a run over each alone gives.

GEM_SIM_GPUS: the GPUs to use, as in test_concatenated_runs.
"""
import glob
import json
import os
import shutil
import sys
import xml.etree.ElementTree as ET
from types import SimpleNamespace

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from gem.data.bids_handler import GemBidsHandler  # noqa: E402
from gem.utils import host_store as hs  # noqa: E402
from gem.utils import workers  # noqa: E402

GPUS = os.environ.get("GEM_SIM_GPUS", "0")
OWN = "sub-01_ses-02_task-bar_run-03_apertures.nii.gz"
ENTITIES = {"sub": "01", "ses": "02", "task": "bar", "run": "03", "hemi": "L"}


def _touch(*parts):
    path = os.path.join(*map(str, parts))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").close()
    return path


def test_own_then_shared_then_configured_stimulus(tmp_path):
    analysis, configured = tmp_path / "analysis-01", tmp_path / "configured"
    func = str(analysis / "sub-01" / "ses-02" / "func")

    def find():
        return GemBidsHandler.find_stimulus_info(func, ENTITIES, str(configured))

    with pytest.raises(FileNotFoundError, match="task bar"):           # no directory at all
        find()
    _touch(configured, "task-wedge_apertures.nii.gz")
    with pytest.raises(FileNotFoundError, match="task bar"):           # another task's only
        find()
    old = _touch(configured, "task-bar_apertures.nii.gz")
    assert find().filepath == old
    _touch(analysis, "stimuli", "task-wedge_apertures.nii.gz")
    assert find().filepath == old
    shared = _touch(analysis, "stimuli", "task-bar_apertures.nii.gz")
    assert find().filepath == shared and find().label == "bar"
    _touch(analysis, "sub-01", "ses-02", "stimuli", OWN.replace("run-03", "run-01"))
    assert find().filepath == shared                                   # another run's
    own = _touch(analysis, "sub-01", "ses-02", "stimuli", OWN)
    info = find()
    assert info.filepath == own and info.stimulus_task == "bar" and info.label == "sub-01_ses-02_task-bar_run-03"


def test_output_of_earlier_prfprepare_uses_the_configured_directory(tmp_path):
    old = _touch(tmp_path, "analysis-01", "sub-01", "stimuli", "task-bar_apertures.nii.gz")
    func = str(tmp_path / "analysis-01" / "sub-01" / "ses-02" / "func")
    assert GemBidsHandler.find_stimulus_info(func, ENTITIES, os.path.dirname(old)).filepath == old


def test_workers_take_whole_groups(monkeypatch, tmp_path):
    groups = dict(a=1, b=5, c=2, d=2)
    items = [(f"{g}{i}", g) for i in range(5) for g in groups if i < groups[g]]
    (tmp_path / workers.INPUTS).write_text(json.dumps([name for name, _ in items if name != "b0"]))     # b0: done
    monkeypatch.setenv(workers.ENV_SHARED, str(tmp_path))
    shares = []
    for k in range(3):
        monkeypatch.setenv(workers.ENV_WORKER, f"{k}/3")
        shares.append(workers.share(items, key=lambda i: i[0], group=lambda i: i[1]))
    assert sorted(sum(shares, [])) == sorted(i for i in items if i[0] != "b0")
    assert [len(s) for s in shares] == [3, 3, 3]
    assert sum(len({g for _, g in s}) for s in shares) <= len(groups) + 2   # at most one group split per boundary


def test_store_of_one_worker_waits_for_no_other(monkeypatch, tmp_path):
    """Filled together, a store of signals the other worker never builds would be waited for for ever."""
    monkeypatch.setenv(workers.ENV_SHARED, str(tmp_path))
    monkeypatch.setenv(workers.ENV_WORKER, "1/2")
    shares = []

    def fill(array, *share):
        shares.append(share)
        array[:] = 1

    monkeypatch.setattr(hs, "available_host_memory", lambda: 8 * 100 * 2 / hs.MEMORY_SHARE + 1)
    assert hs.host_store("s", (10, 10), (np.float64,), fill, together=False).sum() == 100
    assert shares == [(0, 1)] and not os.listdir(tmp_path)
    with pytest.raises(SystemExit) as leave:                           # fits once on the host, not once per worker
        hs.host_store("s", (10, 11), (np.float64,), fill, together=False)
    assert leave.value.code == workers.SINGLE
    assert hs.host_store("s", (100, 100), (np.float64,), fill, together=False) is None


def test_visual_field_that_contradicts_the_stimulus_is_refused(tmp_path):
    pytest.importorskip("cupy")
    from gem.data.gem_stimulus_file_info import StimulusFileInfo
    from gem.run.run_gem_prf_analysis import GEMpRFAnalysis
    info = StimulusFileInfo(str(tmp_path), "task-bar_apertures.nii.gz", "bar")
    check = lambda vf: GEMpRFAnalysis.check_visual_field(SimpleNamespace(stimulus={"visual_field": vf}), info)  # noqa: E731
    check("5")                                                         # nothing noted
    (tmp_path / "task-bar_apertures.json").write_text(json.dumps({"BorderPixels": 20, "VisualFieldRadius": 6.0}))
    check("6.02")
    with pytest.raises(ValueError, match="visual_field is 5"):
        check("5")


# ---- GPU ----

@pytest.fixture
def gpu():
    cp = pytest.importorskip("cupy")
    try:
        cp.zeros(1)
    except Exception as exc:
        pytest.skip(f"no usable GPU: {exc}")


def _run(name, sims, stimulus_of, run_type="individual", gpus=None, **gpu_attributes):
    """Fit dataset k of simulation ``sims[s]`` as sub-0k/run-0s, its stimulus put where ``stimulus_of(s)`` says ("own",
    "shared", "configured"); concatenated: the runs of a subject as one block. {result name: estimates}."""
    import gem
    from sim.evaluate import read_estimates
    base = os.path.join(HERE, "temp", name)
    shutil.rmtree(base, ignore_errors=True)
    analysis = os.path.join(base, "derivatives", "prfprepare", "analysis-01")
    configured = os.path.join(base, "stimuli")
    os.makedirs(configured)
    with open(os.path.join(sims[0], "manifest.json")) as f:
        names = [d["name"] for d in json.load(f)["datasets"]][:3]
    for s, out in enumerate(sims):
        stimulus = glob.glob(os.path.join(out, "*_apertures.nii.gz"))[0]
        for k, dataset in enumerate(names):
            ses, stem = os.path.join(analysis, f"sub-{k:02d}", "ses-01"), f"sub-{k:02d}_ses-01_task-bar_run-{s:02d}"
            os.makedirs(os.path.join(ses, "func"), exist_ok=True)
            os.symlink(os.path.join(out, f"{dataset}_bold.nii.gz"), os.path.join(ses, "func", f"{stem}_hemi-L_bold.nii.gz"))
            target = {"own": os.path.join(ses, "stimuli", f"{stem}_apertures.nii.gz"),
                      "shared": os.path.join(analysis, "stimuli", "task-bar_apertures.nii.gz"),
                      "configured": os.path.join(configured, "task-bar_apertures.nii.gz")}[stimulus_of(s)]
            if not os.path.exists(target):
                os.makedirs(os.path.dirname(target), exist_ok=True)
                os.symlink(stimulus, target)

    tree = ET.parse(os.path.join(sims[0], "config.xml"))
    root = tree.getroot()
    bids = root.find(".//input_datasrc/BIDS")
    bids.set("enable", "True")
    bids.set("run_type", run_type)
    for tag, text in (("basepath", base), ("append_to_basepath", "derivatives, prfprepare"), ("results_anaylsis_id", "out"),
                      ("analysis", "01"), ("sub", "all"), ("hemi", "all"), ("space", "all"), ("input_file_extension", ".nii.gz"),
                      ("individual/task", "bar"), ("individual/ses", "all"), ("individual/run", "all")):
        bids.find(tag).text = text
    concatenated = bids.find("concatenated")
    for item in concatenated.findall("concatenate_item"):
        concatenated.remove(item)
    for s in range(len(sims)):
        item = ET.SubElement(concatenated, "concatenate_item")
        for tag, text in (("ses", "01"), ("task", "bar"), ("run", f"{s:02d}")):
            ET.SubElement(item, tag).text = text
    root.find(".//stimulus/directory").text = configured
    gpu_node = root.find(".//gpu")
    for key, value in gpu_attributes.items():
        gpu_node.set(key, value)
    additional = gpu_node.find("additional_available_gpus")
    for g in additional.findall("gpu"):
        additional.remove(g)
    for g in (gpus or GPUS.split(",")[0]).split(",")[1:]:
        ET.SubElement(additional, "gpu").text = g
    tree.write(os.path.join(base, "config.xml"))
    gem.run(config_filepath=os.path.join(base, "config.xml"))
    found = glob.glob(os.path.join(base, "derivatives", "prfanalyze-gem", "analysis-out", "sub-*", "ses-01", "*_estimates.h5"))
    return {os.path.basename(p): read_estimates(p) for p in found}


def _sims(model):
    from sim import fixtures
    outs = []
    for tag, extra in (("fwd", []), ("bwd", ["--reverse", "--noise-seed", "1"])):
        out = os.path.join(HERE, "temp", f"per_run_{tag}_{model}")
        shutil.rmtree(out, ignore_errors=True)
        fixtures.main([out, "--model", model, "--suite", "quick", "--seed", "0", "--gpus", GPUS.split(",")[0]] + extra)
        outs.append(out)
    return outs


def _same(a, b, name):
    for field in ("x", "y", "sigma", "r2"):
        key = next(k for k in a if k.lower().startswith({"x": "centerx", "y": "centery", "sigma": "sigmamajor", "r2": "r2"}[field]))
        assert np.allclose(a[key], b[key], rtol=1e-5, atol=1e-6, equal_nan=True), (name, key)


@pytest.mark.parametrize("several_workers", [False, True])
@pytest.mark.parametrize("model", ["gaussian_2d", "css"])
def test_runs_with_own_stimuli_are_fitted_with_them(gpu, model, several_workers):
    if several_workers and len(GPUS.split(",")) < 2:
        pytest.skip("two workers need two GPUs in GEM_SIM_GPUS")
    fwd, bwd = _sims(model)
    alone = {s: _run(f"per_run_alone{s}_{model}", [out], lambda _: "configured") for s, out in enumerate((fwd, bwd))}
    both = _run(f"per_run_both_{model}", [fwd, bwd], lambda s: ("shared", "own")[s], gpus=GPUS if several_workers else None)
    assert len(both) == len(alone[0]) + len(alone[1])
    for name, estimates in both.items():
        s = int(name.split("run-")[1][:2])
        _same(estimates, alone[s][name.replace(f"run-{s:02d}", "run-00")], name)


def test_a_fit_leaves_no_signals_on_the_gpu_for_the_next_stimulus(gpu, monkeypatch):
    """DoG's and DN's fits are in reference cycles; kept until some garbage collection, they add up over the stimuli."""
    import cupy as cp
    from gem.run.run_gem_prf_analysis import GEMpRFAnalysis
    sims, real, live = _sims("dog"), GEMpRFAnalysis.build_fit.__func__, []

    def build_fit(cls, *args, **kwargs):
        with cp.cuda.Device(int(GPUS.split(",")[0])):
            live.append(cp.get_default_memory_pool().used_bytes())
        return real(cls, *args, **kwargs)

    monkeypatch.setattr(GEMpRFAnalysis, "build_fit", classmethod(build_fit))
    _run("per_run_memory", sims, lambda s: ("shared", "own")[s])
    assert len(live) == 4 and max(live) < live[0] + 50e6, live          # the shared stimulus and three of single runs


def test_concatenated_runs_with_own_stimuli(gpu):
    """Run 0 with the shared stimulus and run 1 with its own: the noise-free data are fitted exactly by both together."""
    fwd, bwd = _sims("gaussian_2d")
    results = _run("per_run_concat", [fwd, bwd], lambda s: ("shared", "own")[s], run_type="concatenated")
    best = max(float(np.nanmin(est[next(k for k in est if k.lower() == "r2")])) for est in results.values())
    assert len(results) == 3 and best > 1 - 1e-6, best

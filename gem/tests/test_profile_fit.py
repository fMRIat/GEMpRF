"""The profiling tool (gem/tests/sim/profile_fit.py) only measures: with its timing and transfer wrappers patched in,
GEM writes the same estimates as without, for a full-grid one-amplitude fit (CSS, derivatives on demand), a full-grid
two-amplitude fit (DoG) and a staged one (elliptical). GPU; each case in a fresh process, as the patches are global.

    python -m pytest gem/tests/test_profile_fit.py -q --basetemp=gem/tests/temp/pytest
"""
import glob
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

from sim import fixtures
from sim.evaluate import read_estimates

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))


@pytest.mark.parametrize("model,extra", [("css", ["--derivatives", "on_demand"]), ("dog", []),
                                         ("elliptical_gaussian", ["--staged", "2"])])
def test_profiling_does_not_change_the_estimates(model, extra):
    cupy = pytest.importorskip("cupy")
    try:
        cupy.cuda.runtime.getDeviceCount()
    except Exception as exc:
        pytest.skip(f"no usable GPU: {exc}")
    runs = {}
    for mode in ("plain", "instrumented"):
        out = os.path.join(HERE, "temp", f"profile_{model}_{mode}")
        shutil.rmtree(out, ignore_errors=True)
        fixtures.main([out, "--model", model, "--suite", "quick", "--seed", "3", "--only", "on_grid",
                       "--gpus", os.environ.get("GEM_SIM_GPUS", "0")] + extra)
        command = ([sys.executable, "-c", f"import gem; gem.run(config_filepath={os.path.join(out, 'config.xml')!r})"]
                   if mode == "plain" else [sys.executable, "-m", "gem.tests.sim.profile_fit", os.path.join(out, "config.xml")])
        log = subprocess.run(command, cwd=REPO, capture_output=True, text=True)
        assert log.returncode == 0, log.stdout[-3000:] + log.stderr[-3000:]
        runs[mode] = {os.path.basename(f): read_estimates(f) for f in sorted(glob.glob(os.path.join(out, "results", "*_estimates.h5")))}
    assert runs["plain"] and runs["plain"].keys() == runs["instrumented"].keys()
    for name, plain in runs["plain"].items():
        for key in set(plain) - {"_duration_sec", "_fallback_legend"}:
            assert np.array_equal(plain[key], runs["instrumented"][name][key], equal_nan=True), (model, name, key)
    report = open(os.path.join(HERE, "temp", f"profile_{model}_instrumented", "profile_config_instrumented.txt")).read()
    assert "grid search" in report and "transfers:" in report

"""Tier-b (GPU): derivative signals computed on demand give the same estimates as precomputed ones.

refine_fitting/@derivatives="on_demand" (gem.fitting.derivatives.OnDemandDerivatives) synthesizes the derivative
signals per batch at the winners' neighbours instead of for the whole grid at setup; "host"
(HostCachedDerivatives) synthesizes the whole grid once into host memory. The values are the same expressions on the
same points; only how the signals are chunked, and so the summation order, differs. The estimates (written as
float32) must therefore agree to float32 rounding: rtol 1e-5, atol 1e-6 deg. Run for one-amplitude models (2-D
Gaussian; CSS, nonlinear before the HRF) and a two-amplitude model (DoG).

    python -m pytest gem/tests/test_derivatives_on_demand.py -q -s
"""
import glob
import os
import shutil

import numpy as np
import pytest

from sim import evaluate, fixtures

HERE = os.path.dirname(os.path.abspath(__file__))


def _run(model, derivatives):
    cupy = pytest.importorskip("cupy")
    try:
        cupy.cuda.runtime.getDeviceCount()
    except Exception as exc:
        pytest.skip(f"no usable GPU: {exc}")
    import gem

    out = os.path.join(HERE, "temp", f"derivatives_{model}_{derivatives}")
    shutil.rmtree(out, ignore_errors=True)
    fixtures.main([out, "--model", model, "--suite", "quick", "--seed", "0", "--derivatives", derivatives,
                   "--gpus", os.environ.get("GEM_SIM_GPUS", "0")])
    gem.run(config_filepath=os.path.join(out, "config.xml"))
    return {os.path.basename(f): evaluate.read_estimates(f) for f in sorted(glob.glob(os.path.join(out, "results", "*_estimates.h5")))}


@pytest.mark.parametrize("source", ["on_demand", "host"])
@pytest.mark.parametrize("model", ["gaussian_2d", "dog", "css"])
def test_on_demand_derivatives_give_the_precomputed_estimates(model, source):
    precomputed, other = _run(model, "precomputed"), _run(model, source)
    assert precomputed.keys() == other.keys() and precomputed
    fields = list(evaluate.ESTIMATE_FIELDS[model].values()) + ["R2"]
    for name in precomputed:
        for field in fields:
            a, b = precomputed[name][field], other[name][field]
            assert np.allclose(a, b, rtol=1e-5, atol=1e-6, equal_nan=True), (source, name, field, np.nanmax(np.abs(a - b)))

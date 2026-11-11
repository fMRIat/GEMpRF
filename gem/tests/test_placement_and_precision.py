"""Where the full search's signals and derivatives go (GEMpRFAnalysis.fits_on_gpus, derivative_mode), and the float32
grid search (config grid_search/@precision).

CPU: the placement rule (at the peak the raw and the orthonormalized signals sit side by side; GPU_SHARE of the
smallest free memory) and the derivatives' choice. GPU:

* the float32 search's winner is the float64 best up to the rounding of float32 dot products: two scores each off by
  at most gamma_n |y| |s| (n = T + 2 with the rounding of y and s to float32, gamma_n = n u / (1 - n u), u = 2^-24), so
  the winner's float64 score is within 2 gamma_n |y| of the best -- a bound from the arithmetic, not from the data;
* signals in host memory (forced: they "do not fit" on the GPUs) give the estimates of signals on the GPUs, to the
  float32 rounding of the written estimates as test_derivatives_on_demand: only the synthesis is chunked differently;
* the float32 search recovers the simulated pRFs as well as the float64 one, by the recovery suites' regression
  comparison (sim.evaluate.compare: 2 standard errors), with valid estimates (written R^2 = best fit at them).

    python -m pytest gem/tests/test_placement_and_precision.py -q -s
"""
import glob
import os
import shutil

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


def test_signals_fit_on_the_gpus_by_their_peak(monkeypatch):
    from gem.run import run_gem_prf_analysis as run

    free = [31.7e9, 20e9]                                             # a free V100, and one partly used
    monkeypatch.setattr(run.gpu_utils, "device_available_mem_bytes", lambda device_id: free[device_id])
    for gpus, num_bytes, fits in ((1, 11.7e9, True),                  # coimbra24 CSS signals on one V100 (2026-11-10)
                                  (1, 5 * 11.7e9, False),             # ... with its 4 derivatives
                                  (2, 63e9, False),                   # elliptical's full grid on two
                                  (2, 16e9, True)):                   # 16 GB per GPU at the peak, 17 GB allowed on the second
        monkeypatch.setattr(run.SignalSynthesizer, "get_available_gpus", lambda total, cfg, n=gpus: (list(range(n)), n))
        assert run.GEMpRFAnalysis.fits_on_gpus(None, num_bytes) == fits, (gpus, num_bytes)


def test_derivatives_go_where_they_fit():
    from gem.run.run_gem_prf_analysis import GEMpRFAnalysis

    mode = GEMpRFAnalysis.derivative_mode
    never = lambda: pytest.fail("the derivatives' fit is not asked for here")   # noqa: E731
    assert mode("auto", True, lambda: True) == "precomputed"
    assert mode("auto", True, lambda: False) == "host"                # host memory, else on demand
    assert mode("auto", False, never) == "host"                       # signals in host memory: derivatives too
    assert mode("precomputed", True, never) == "precomputed"          # as asked
    assert mode("precomputed", False, never) == "host"
    for asked in ("host", "on_demand", "none"):
        assert mode(asked, True, never) == asked


def test_auto_derivatives_by_model():
    """derivatives="auto": none for CSS and DN (their sim recovery is as good or better from the neighbour scores
    alone), derivatives for the other models; an explicit mode applies to every model, "none" and a disabled fine fit
    to none."""
    from types import SimpleNamespace
    from gem.model.registry import MODELS
    from gem.run.run_gem_prf_analysis import GEMpRFAnalysis

    uses = lambda mode, model, enabled=True: GEMpRFAnalysis.uses_derivatives(       # noqa: E731
        SimpleNamespace(refine_derivatives=mode, refine_fitting_enabled=enabled), model)
    assert {name for name, model in MODELS.items() if not uses("auto", model)} == {"css", "dn"}
    for model in MODELS.values():
        assert uses("precomputed", model) and uses("host", model) and uses("on_demand", model), model
        assert not uses("none", model) and not uses("precomputed", model, enabled=False), model


def _gpu():
    cupy = pytest.importorskip("cupy")
    try:
        cupy.cuda.runtime.getDeviceCount()
    except Exception as exc:
        pytest.skip(f"no usable GPU: {exc}")
    from gem.utils.gem_gpu_manager import GemGpuManager
    if GemGpuManager.get_instance() is None:
        GemGpuManager(default_gpu_id=0)
    return cupy


def test_float32_search_winner_is_the_float64_best_up_to_rounding():
    cp = _gpu()
    from gem.fitting.grid_search import one_amplitude_search

    rng = np.random.default_rng(0)
    T, V, N = 300, 500, 20000
    Y, S = rng.standard_normal((T, V)), rng.standard_normal((T, N))
    S[:, 1000:1100] = S[:, :100] + 1e-6 * rng.standard_normal((T, 100))   # near-ties below float32's resolution
    S /= np.linalg.norm(S, axis=0)
    fetch = lambda cols: cp.asarray(S[:, cols])                       # noqa: E731
    win32, _ = one_amplitude_search(cp.asarray(Y), fetch, N, np.float32)
    win64, _ = one_amplitude_search(cp.asarray(Y), fetch, N, np.float64)
    e, w32 = Y.T @ S, cp.asnumpy(win32)
    n, u = T + 2, 2.0 ** -24
    bound = 2 * n * u / (1 - n * u) * np.linalg.norm(Y, axis=0)       # |s| = 1
    assert np.all(e.max(axis=1) - e[np.arange(V), w32] <= bound)
    assert np.array_equal(cp.asnumpy(win64), np.argmax(e, axis=1))
    print(f"float32 winners other than float64's: {np.count_nonzero(w32 != cp.asnumpy(win64))} of {V}")


def _sim(model, name, extra):
    import gem
    from sim import fixtures

    out = os.path.join(HERE, "temp", name)
    shutil.rmtree(out, ignore_errors=True)
    fixtures.main([out, "--model", model, "--suite", "quick", "--seed", "0",
                   "--gpus", os.environ.get("GEM_SIM_GPUS", "0")] + extra)
    gem.run(config_filepath=os.path.join(out, "config.xml"))
    return out


def _estimates(out):
    from sim.evaluate import read_estimates
    return {os.path.basename(f): read_estimates(f) for f in sorted(glob.glob(os.path.join(out, "results", "*_estimates.h5")))}


@pytest.mark.parametrize("model", ["gaussian_2d", "css", "dog"])
def test_signals_in_host_memory_give_the_estimates_of_signals_on_the_gpus(model, monkeypatch, capsys):
    _gpu()
    from gem.run.run_gem_prf_analysis import GEMpRFAnalysis

    on_gpus = _estimates(_sim(model, f"placement_{model}_gpus", ["--derivatives", "host"]))
    monkeypatch.setattr(GEMpRFAnalysis, "fits_on_gpus", classmethod(lambda cls, cfg, num_bytes: False))
    capsys.readouterr()
    in_host = _estimates(_sim(model, f"placement_{model}_host", ["--derivatives", "host"]))
    assert "in host memory, read from there by the grid search" in capsys.readouterr().out
    assert on_gpus and on_gpus.keys() == in_host.keys()
    for name, a in on_gpus.items():
        for field in sorted(set(a) - {"_duration_sec"}):
            x, y = np.asarray(a[field]), np.asarray(in_host[name][field])
            if x.dtype.kind not in "fc":                              # names and other non-numeric fields
                assert np.array_equal(x, y), (name, field)
                continue
            assert np.allclose(x, y, rtol=1e-5, atol=1e-6, equal_nan=True), (name, field, np.nanmax(np.abs(x - y)))


@pytest.mark.parametrize("model", [
    "gaussian_2d",
    # GPU 2026-11-11: CSS's signals along the exponent are closer than float32's rounding, so on noise-free data the
    # float32 winner misses the exact grid point (on-grid: log_n RMSE 0.23 instead of 1.5e-8, 88% within half a step
    # instead of 100%; off-grid edge 0.26 instead of 0.28 within half a step); the noisy sets are as float64's
    pytest.param("css", marks=pytest.mark.xfail(strict=True, reason="float32 cannot separate CSS exponents on noise-free data")),
    "dog"])
def test_float32_search_recovers_the_prfs_as_the_float64_one(model):
    _gpu()
    from sim import evaluate

    out64, out32 = (_sim(model, f"precision_{model}_{p}", ["--precision", p]) for p in ("float64", "float32"))
    report64, report32 = evaluate.evaluate(out64), evaluate.evaluate(out32)
    evaluate.print_report(report32)
    problems = evaluate.compare(report32, report64)
    print(*problems, sep="\n")
    assert not problems
    assert not evaluate.validity_problems(report32)
    a, b = _estimates(out64), _estimates(out32)
    differ = sum(int(np.count_nonzero(~np.isclose(a[f]["Centerx0"], b[f]["Centerx0"], rtol=1e-5, atol=1e-6))) for f in a)
    print(f"{model}: {differ} of {sum(len(a[f]['Centerx0']) for f in a)} estimates moved by the float32 search")

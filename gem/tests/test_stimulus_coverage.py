"""Tier-a (CPU) tests of the per-vertex ``stimulus_coverage`` output (gem.core.coverage).

The separable computation is checked against the direct pixel sum, against analytic cases, and the value
is checked to reach the HDF5 result through ResultFileWriter's ``extra_params``.

    python -m pytest gem/tests/test_stimulus_coverage.py -q --basetemp=gem/tests/temp/pytest
"""
import os

import h5py
import numpy as np

from gem.core.coverage import stimulus_coverage


def _grid(n=101, r=10.0):
    c = np.linspace(-r, r, n)
    return c, c.copy()


def test_separable_equals_direct_pixel_sum():
    x, y = _grid()
    yy, xx = np.meshgrid(y, x, indexing="ij")
    rng = np.random.default_rng(0)
    mask = (xx ** 2 + yy ** 2 < 81) & (rng.random(xx.shape) > 0.2)
    params = np.c_[rng.uniform(-12, 12, (50, 2)), rng.uniform(0.3, 6, 50)]
    direct = []
    for mx, my, s in params:
        w = np.exp(-((xx - mx) ** 2 + (yy - my) ** 2) / (2 * s ** 2))
        direct.append(np.clip((w * mask).sum() * (x[1] - x[0]) * (y[1] - y[0]) / (2 * np.pi * s ** 2), 0, 1))
    assert np.allclose(stimulus_coverage(params, x, y, mask, chunk=7), direct, rtol=1e-10, atol=1e-12)


def test_analytic_cases():
    x, y = _grid(201)
    yy, xx = np.meshgrid(y, x, indexing="ij")
    full = np.ones_like(xx, dtype=bool)
    right = xx >= 0
    cov = stimulus_coverage(np.array([[0.0, 0.0, 1.0], [0.0, 3.0, 1.0], [30.0, 0.0, 1.0], [0.0, 0.0, -1.0]]),
                            x, y, right)
    assert abs(cov[0] - 0.5) < 0.02 and abs(cov[1] - 0.5) < 0.02    # centre on the edge of a half plane
    assert cov[2] < 1e-12                                            # far outside
    assert np.isclose(cov[3], cov[0])                                # sigma's sign is ignored
    assert abs(stimulus_coverage(np.array([[0.0, 0.0, 1.0]]), x, y, full)[0] - 1.0) < 1e-3
    assert np.isnan(stimulus_coverage(np.array([[np.nan, 0.0, 1.0]]), x, y, full)[0])


def test_gem_helper_unions_concatenated_stimuli_and_never_raises():
    from gem.run.run_gem_prf_analysis import GEMpRFAnalysis

    class Stim:
        def __init__(self, frames):
            self.resampled_data = frames
            self.x_range_cpu = np.linspace(-10, 10, frames.shape[1])
            self.y_range_cpu = np.linspace(-10, 10, frames.shape[0])

    left = np.zeros((51, 51, 4)); left[:, :25, 1] = 1
    right = np.zeros((51, 51, 4)); right[:, 25:, 2] = 1
    p = np.array([[0.0, 0.0, 1.0]])
    one = GEMpRFAnalysis.compute_stimulus_coverage(p, Stim(left))[0]
    both = GEMpRFAnalysis.compute_stimulus_coverage(p, [Stim(left), Stim(right)])[0]
    assert 0.3 < one < 0.7 and both > 0.99
    assert GEMpRFAnalysis.compute_stimulus_coverage(p, object()) is None


def test_written_to_hdf5_parameters_group(tmp_path):
    from gem.tools.result_file_writer import ResultFileWriter
    from test_result_records import _stub_cfg

    path = os.path.join(tmp_path, "est.h5")
    params = np.array([[1.0, 2.0, 1.5], [0.0, 0.0, 2.0]])
    ResultFileWriter.write_h5(path, params, np.array([0.5, 0.9]), _stub_cfg(), ["/in.nii.gz"], "/stim", "individual",
                              1.0, extra_params={"stimulus_coverage": np.array([0.25, 1.0])})
    with h5py.File(path, "r") as f:
        assert np.allclose(f["parameters/stimulus_coverage"][()], [0.25, 1.0])
        assert np.allclose(f["parameters/Centerx0"][()], [1.0, 0.0])


def test_coverage_on_the_gpu_is_the_host_coverage():
    """The grid cut computes the coverage of every grid point on the GPU (GEMpRFAnalysis.compute_stimulus_coverage);
    it must equal the host computation up to rounding, so the cut keeps the same points (a point exactly at the
    threshold aside). GPU."""
    import pytest
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception as exc:
        pytest.skip(f"no usable GPU: {exc}")
    x, y = np.linspace(-20.7, 20.7, 301), np.linspace(-20.7, 20.7, 301)
    yy, xx = np.meshgrid(y, x, indexing="ij")
    mask = xx ** 2 + yy ** 2 < 81
    rng = np.random.default_rng(1)
    params = np.c_[rng.uniform(-20, 20, (20000, 2)), rng.uniform(0.2, 8, 20000)]
    host = stimulus_coverage(params, x, y, mask)
    gpu = cp.asnumpy(stimulus_coverage(cp.asarray(params), cp.asarray(x), cp.asarray(y), cp.asarray(mask), chunk=4096))
    np.testing.assert_allclose(gpu, host, rtol=1e-12, atol=1e-14)

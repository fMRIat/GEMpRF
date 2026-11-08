"""Tests of the elliptical Gaussian model: its kernel formula (gem/kernels/elliptical_gaussian_kernel.cu, mirrored
here in NumPy) against the independent reference (rotated (u, v) form) and its finite differences, the fit
coordinates, validity and config (CPU); the compiled CUDA kernels against the mirror (GPU, skipped without one).

    python -m pytest gem/tests/test_model_elliptical.py -q --basetemp=gem/tests/temp/pytest
"""
import os
import shutil

import numpy as np
import pytest

from gem.model.prf_elliptical_model import PRFEllipticalModel
from sim import fixtures, reference as ref


def ellipse_term(which, dx, dy, s, e1, e2):
    """NumPy mirror of ellipse_term() in elliptical_gaussian_kernel.cu (which: 0 value, 1-5 d/dx, y, s, e1, e2)."""
    eps2 = e1 * e1 + e2 * e2
    eps = np.sqrt(eps2)
    f = np.cosh(eps)
    small = eps < 1e-4
    safe = np.where(small, 1.0, eps)
    g = np.where(small, 1.0 + eps2 / 6.0, np.sinh(safe) / safe)
    h = np.where(small, 1.0 / 3.0 + eps2 / 30.0, (safe * np.cosh(safe) - np.sinh(safe)) / (safe * safe * safe))
    inv_s2 = 1.0 / (s * s)
    r2 = dx * dx + dy * dy
    qE = e1 * (dx * dx - dy * dy) + 2.0 * e2 * dx * dy
    Q = inv_s2 * (f * r2 - g * qE)
    G = np.exp(-0.5 * Q)
    return [G,
            G * inv_s2 * (f * dx - g * (e1 * dx + e2 * dy)),
            G * inv_s2 * (f * dy - g * (e2 * dx - e1 * dy)),
            G * Q / s,
            -0.5 * G * inv_s2 * (g * e1 * r2 - h * e1 * qE - g * (dx * dx - dy * dy)),
            -0.5 * G * inv_s2 * (g * e2 * r2 - h * e2 * qE - 2.0 * g * dx * dy)][which]


def _model(max_aspect_ratio=3.0):
    m = object.__new__(PRFEllipticalModel)            # skip __init__: it compiles the CUDA modules
    m._radius, m._max_eps = 4.0, float(np.log(max_aspect_ratio))
    return m


THETAS = [np.array([0.5, -1.0, 1.4, 0.3, -0.2]),          # x, y, size, e1, e2: aspect ratio 1.43
          np.array([-2.0, 0.7, 0.9, 0.0, 0.6]),           # theta = pi/4, aspect ratio 1.82
          np.array([1.0, 1.0, 1.1, 2e-6, -1e-6]),         # nearly round: the series branch
          np.array([0.0, 0.0, 1.3, 0.0, 0.0])]            # round


def test_kernel_formula_matches_the_reference_and_its_derivatives():
    stim = fixtures.load_stimulus("3n2", 0)
    x, y = stim.pixel_coordinates()
    reference = lambda th: ref.elliptical_weights(x, y, ref.elliptical_from_size_e(th[None]))[0]     # noqa: E731
    for th in THETAS:
        mine = lambda k: ellipse_term(k, x - th[0], y - th[1], *th[2:])                             # noqa: E731
        assert np.allclose(mine(0), reference(th), rtol=1e-12, atol=1e-14)
        h = 1e-6
        for k in range(5):
            st = h * np.eye(5)[k]
            fd = (reference(th + st) - reference(th - st)) / (2 * h)
            assert np.allclose(mine(k + 1), fd, rtol=1e-5, atol=1e-7 * max(np.abs(fd).max(), 1e-3)), (th, k)


def test_fit_coordinates_outputs_and_validity():
    m = _model()
    P = np.array([[0.5, -1.0, 2.0, 1.0, 0.3], [1.0, 2.0, 1.5, 1.5, 0.0], [0, 0, 2.0, 1.2, 0.98 * np.pi]])
    K = ref.elliptical_size_e(P)
    assert np.allclose(m.to_output(K), P) and np.allclose(ref.elliptical_size_e(ref.elliptical_from_size_e(K)), K)
    assert np.array_equal(m.to_output_xy_sigma(K), m.to_output(K)[:, :3])
    grid = np.array([[0, 0, 1, 0, 0], [5, 0, 1, 0, 0], [0, 0, 1, np.log(3), 0], [0, 0, 1, np.log(3), 0.1]])
    assert m.get_validated_sampling_points_indices(grid).tolist() == [0, 2]
    assert m.output_grid_steps([0.5, 0.5, 0.6, 0.37, 0.37]).tolist() == [0.5, 0.5, 0.6]


def test_grid_and_config():
    from gem.configs.config_manager import ConfigurationWrapper as cfg
    from gem.model import registry

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "temp", "elliptical_fixture_config")
    shutil.rmtree(out, ignore_errors=True)
    try:
        fixtures.main([out, "--model", "elliptical_gaussian", "--suite", "quick", "--only", "on_grid"])
        cfg.load_configuration(run_type=None, config_filepath=os.path.join(out, "config.xml"))
        assert registry.model_class(cfg) is PRFEllipticalModel
        assert cfg.default_ellipticities == {"num_ellipticities": 7, "max_aspect_ratio": 3.0}
        size, e1, e2 = _model().grid_axes(cfg)
        assert np.array_equal(size, np.linspace(0.5, 5.0, 8)) and np.allclose(e1, np.linspace(-np.log(3), np.log(3), 7))
        P = np.load(os.path.join(out, "sim-ellipticalgaussian_set-ongrid_cnr-inf_noise-white_truth.npz"))["params"]
        assert np.all(P[:, 2] / P[:, 3] <= 2.0 + 1e-9) and np.all((P[:, 4] >= 0) & (P[:, 4] < np.pi))
        K = ref.elliptical_size_e(P)                          # on-grid truths lie on the grid in fit coordinates
        for k, axis in ((2, size), (3, e1), (4, e2)):
            assert np.abs(K[:, k][:, None] - axis[None]).min(1).max() < 1e-9, k
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_cuda_kernels_match_the_formula():
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception as exc:
        pytest.skip(f"no usable GPU: {exc}")
    from gem.utils.hpc_cupy_utils import HpcUtils as gpu_utils

    module = gpu_utils.get_raw_module('elliptical_gaussian_kernel')
    xs, ys = np.linspace(-10, 10, 41), np.linspace(-10, 10, 37)
    points = np.stack(THETAS)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    for which, name in enumerate(("value", "dx", "dy", "ds", "de1", "de2")):
        out = cp.zeros(len(points) * xx.size)
        module.get_function(f"egc_{name}_kernel")((2, len(points)), (1024,), (
            out, cp.asarray(points.ravel()), cp.asarray(xs), cp.asarray(ys), np.int32(5), np.int32(len(ys)),
            np.int32(len(xs)), np.int32(len(points))))
        expected = np.stack([ellipse_term(which, xx.ravel() - p[0], yy.ravel() - p[1], *p[2:]) for p in points])
        assert np.allclose(cp.asnumpy(out).reshape(len(points), -1), expected, rtol=1e-12, atol=1e-14), name

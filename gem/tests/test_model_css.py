"""Tier-a (CPU) tests of the CSS model: GEM's pre-HRF signal path (PRFCSSModel.neural_response, then
SignalSynthesizer.hrf_convolve) against the independent reference and its finite differences.

    python -m pytest gem/tests/test_model_css.py -q --basetemp=gem/tests/temp/pytest
"""
import os
import shutil

import numpy as np

from gem.model.prf_css_model import PRFCSSModel
from gem.signals.signal_synthesizer import SignalSynthesizer
from sim import fixtures, reference as ref


def _model(fixed_exponent=None):
    m = object.__new__(PRFCSSModel)                  # skip __init__: it compiles the CUDA module
    m._radius = 4.0
    m._fixed_log_n = None if fixed_exponent is None else float(np.log(fixed_exponent))
    return m


def _gem_signal(theta, stim, derivative_wrt=None, model=None):
    """GEM's CSS timecourse (or derivative) at Kay coordinates ``theta``, with the kernels' Gaussian written out."""
    model = model or _model()
    x, y = stim.pixel_coordinates()
    S = stim.flat_frames()
    mx, my, s = model.kernel_points(theta[None])[0]
    dx, dy = x - mx, y - my
    w = np.exp(-(dx ** 2 + dy ** 2) / (2 * s ** 2))
    dw = [w * dx / s ** 2, w * dy / s ** 2, w * (dx ** 2 + dy ** 2) / s ** 3]          # gaussian_kernel.cu
    du = None if derivative_wrt is None else [(dw[PRFCSSModel.du_kernel[0][derivative_wrt]] @ S)[None]]
    neural = model.neural_response([(w @ S)[None]], du, theta[None], derivative_wrt)
    return SignalSynthesizer.hrf_convolve(neural, ref.hrf_curve(stim))[0]


def test_signal_and_derivatives_match_the_reference():
    """In Kay's coordinates (x, y, size, log n); the reference is in the model's (x, y, sigma, n)."""
    stim = fixtures.load_stimulus("3n2", 0)
    theta = ref.css_size_log_n([2.0, -1.5, 0.6, 0.3])[0]
    reference = lambda th: ref.predict("css", ref.css_from_size_log_n(th), [[1.0]], stim)[0]          # noqa: E731
    assert np.allclose(_gem_signal(theta, stim), reference(theta), rtol=1e-9, atol=1e-12)
    h = 1e-6
    for k in range(4):
        st = h * np.eye(4)[k]
        fd = (reference(theta + st) - reference(theta - st)) / (2 * h)
        assert np.allclose(_gem_signal(theta, stim, k), fd, rtol=1e-5, atol=1e-7 * np.abs(fd).max()), k


def test_fixed_exponent_model_has_three_parameters():
    """fixed_exponent: (x, y, size) with n held; signal and derivatives equal the free model's at that n."""
    stim = fixtures.load_stimulus("3n2", 0)
    free, fixed = _model(), _model(0.3)
    theta = ref.css_size_log_n([2.0, -1.5, 0.6, 0.3])[0]
    assert fixed.num_dimensions == 3 and np.allclose(fixed.to_output(theta[None, :3]), [[2.0, -1.5, 0.6, 0.3]])
    for k in (None, 0, 1, 2):
        assert np.allclose(_gem_signal(theta[:3], stim, k, fixed), _gem_signal(theta, stim, k, free), rtol=1e-12), k


def test_blank_frames_give_zero_response_and_derivatives():
    u = np.array([[0.0, 2.0, 0.0, 0.5]])
    params = np.array([[0.0, 0.0, 1.0, np.log(0.3)]])
    for k in (None, 0, 3):
        out = _model().neural_response([u], [np.ones_like(u)], params, k)
        assert np.all(np.isfinite(out)) and out[0, 0] == 0 and out[0, 2] == 0


def test_hrf_convolution_is_the_reference_causal_convolution():
    rng = np.random.default_rng(0)
    tc, h = rng.standard_normal((3, 50)), rng.standard_normal(12)
    assert np.allclose(SignalSynthesizer.hrf_convolve(tc, h), ref.convolve_causal(tc, h), atol=1e-12)


def test_kay_coordinates_and_validity():
    m = _model()
    P = np.array([[0, 0, 1, np.log(0.25)], [5, 0, 1, 0.0], [1, 1, 2, -3.0]])
    assert m.get_validated_sampling_points_indices(P).tolist() == [0, 2]          # every log n is a valid exponent
    assert np.allclose(m.kernel_points(P[:1]), [[0, 0, 0.5]]) and np.allclose(m.to_output(P[:1]), [[0, 0, 0.5, 0.25]])
    assert np.array_equal(m.to_output_xy_sigma(P), m.kernel_points(P))
    assert np.allclose(ref.css_size_log_n(ref.css_from_size_log_n(P)), P)
    assert not m.infeasible(P).any() and m.output_grid_steps([0.5, 0.5, 0.4, 0.43]).tolist() == [0.5, 0.5, 0.4]


def test_refine_steps_past_the_grid_edge_are_limited_in_log_n_only():
    """From the grid's corner, x, y and size may step outward without limit, log n by at most one step."""
    from types import SimpleNamespace
    from gem.core.quadratic_refine import trust_region_clip
    from gem.run.run_gem_prf_analysis import GEMpRFAnalysis

    grid = np.array([[-1.0, -1.0, 0.2, -3.0], [1.0, 1.0, 3.0, 0.0]])
    lo, hi, _ = GEMpRFAnalysis.grid_bounds(SimpleNamespace(multi_dim_points_cpu=grid, get_grid_axes=list), _model())
    steps = np.array([0.5, 0.5, 0.4, 0.43])
    start = grid[1:]
    for k in range(4):
        clipped, _ = trust_region_clip(start, start + 3 * steps * np.eye(4)[k], steps, 1.0, lo, hi)
        assert np.isclose(clipped[0, k] - start[0, k], (1 if k == 3 else 3) * steps[k]), k


def test_css_fixtures_write_a_css_config():
    from gem.configs.config_manager import ConfigurationWrapper as cfg

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "temp", "css_fixture_config")
    shutil.rmtree(out, ignore_errors=True)
    try:
        fixtures.main([out, "--model", "css", "--suite", "quick", "--only", "on_grid"])
        cfg.load_configuration(run_type=None, config_filepath=os.path.join(out, "config.xml"))
        assert cfg.pRF_model_details["model"] == "css"
        assert cfg.default_exponents == {"num_exponents": 8, "min_exponent": 0.05, "max_exponent": 1.0, "fixed_exponent": None}
        truth = np.load(os.path.join(out, "sim-css_set-ongrid_cnr-inf_noise-white_truth.npz"))
        P = truth["params"]
        assert np.all((P[:, 3] >= 0.05) & (P[:, 3] <= 0.4)), "truths outside the measured exponent range"
        _set_fixed_exponent(os.path.join(out, "config.xml"), "0.25")
        cfg.load_configuration(run_type=None, config_filepath=os.path.join(out, "config.xml"))
        assert cfg.default_exponents["fixed_exponent"] == 0.25
    finally:
        shutil.rmtree(out, ignore_errors=True)


def _set_fixed_exponent(config_path, value):
    import xml.etree.ElementTree as ET
    tree = ET.parse(config_path)
    tree.getroot().find(".//default_exponents").set("fixed_exponent", value)
    tree.write(config_path)

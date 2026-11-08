"""Tier-a (CPU) tests of the divisive-normalization (DN) model: GEM's pre-HRF signal path for both regressors
(PRFDNModel.neural_response, then SignalSynthesizer.hrf_convolve) against the independent reference
(reference.dn_regressors) and its finite differences, plus the model's grid, views and outputs.

    python -m pytest gem/tests/test_model_dn.py -q --basetemp=gem/tests/temp/pytest
"""
import os
import shutil
from types import SimpleNamespace

import numpy as np

from gem.model import registry
from gem.model.prf_dn_model import PRFDNModel
from gem.signals.signal_synthesizer import SignalSynthesizer
from sim import fixtures, reference as ref, scenarios as sc


def _model():
    m = object.__new__(PRFDNModel)                  # skip __init__: it compiles the CUDA module
    m._radius = 4.0
    m._regressor = None
    return m


def _gaussian(x, y, S, mx, my, s):
    """G . S and the kernels' derivatives dG/d(x, y, sigma) . S (gaussian_kernel.cu, written out)."""
    dx, dy = x - mx, y - my
    w = np.exp(-(dx ** 2 + dy ** 2) / (2 * s ** 2))
    return (w @ S)[None], [(g @ S)[None] for g in (w * dx / s ** 2, w * dy / s ** 2, w * (dx ** 2 + dy ** 2) / s ** 3)]


def _gem_signal(theta, stim, regressor, derivative_wrt=None):
    """GEM's DN regressor (or derivative) at fit coordinates theta = (x, y, sigma_a, sigma_n, log C)."""
    x, y = stim.pixel_coordinates()
    S = stim.flat_frames()
    model = _model()
    gauss = [_gaussian(x, y, S, *pts[0]) for pts in model.kernel_point_sets(theta[None])]
    us = [u for u, _ in gauss]
    dus = None if derivative_wrt is None else [
        None if k[derivative_wrt] is None else du[k[derivative_wrt]] for (_, du), k in zip(gauss, PRFDNModel.du_kernel)]
    neural = model.regressor(regressor).neural_response(us, dus, theta[None], derivative_wrt, ref.pixel_area(stim))
    return SignalSynthesizer.hrf_convolve(neural, ref.hrf_curve(stim))[0]


def test_both_regressors_and_all_derivatives_match_the_reference():
    stim = fixtures.load_stimulus("3n2", 0)
    params = np.array([2.0, -1.5, 1.2, 7.0, 40.0])                       # x, y, sigma_a, sigma_n, C
    theta = np.r_[params[:4], np.log(params[4])]
    reference = lambda th, j: ref.dn_regressors(np.r_[th[:4], np.exp(th[4])][None], stim)[j][0]   # noqa: E731
    h = 1e-6
    for j in (0, 1):
        assert np.allclose(_gem_signal(theta, stim, j), reference(theta, j), rtol=1e-9, atol=1e-14), j
        for k in range(5):
            st = h * np.eye(5)[k]
            fd = (reference(theta + st, j) - reference(theta - st, j)) / (2 * h)
            assert np.allclose(_gem_signal(theta, stim, j, k), fd, rtol=1e-5, atol=1e-7 * np.abs(fd).max()), (j, k)


def test_regressor_views_share_the_model_and_select_their_regressor():
    m = _model()
    views = [v for v, _ in m.signal_models("space")]
    assert [v._regressor for v in views] == [0, 1] and m._regressor is None
    space = SimpleNamespace(multi_dim_points_cpu=np.zeros((6, 5)))
    c1, c2 = PRFDNModel.regressor_columns(space, None)
    assert c1.tolist() == list(range(6)) and c2.tolist() == list(range(6, 12))
    P = np.arange(10.0).reshape(2, 5)
    assert [k for k, _ in PRFDNModel.regressor_points(P)] == [0, 1]


def test_validity_outputs_and_declarations():
    m = _model()
    P = np.array([[0, 0, 1, 5, 0.0], [5, 0, 1, 5, 0.0], [0, 0, 2, 2, 0.0], [1, 1, 1, 3, -2.0]])
    assert m.get_validated_sampling_points_indices(P).tolist() == [0, 3]
    assert m.infeasible(P).tolist() == [False, False, True, False]
    assert np.allclose(m.to_output(P[:1]), [[0, 0, 1, 5, 1.0]]) and m.to_output_xy_sigma(P).shape == (4, 3)
    assert len(m.fit_columns) == len(m.output_columns) == len(m.fallback_axis_bits) == m.num_dimensions == 5
    assert m.linear_amplitudes == 2 and m.second_sign == -1 and registry.MODELS["dn"] is PRFDNModel
    cfg = SimpleNamespace(default_sigmas={"min_sigma": "0.5", "max_sigma": "5", "num_sigmas": "8"},
                          default_surround_sigmas={"min_sigma": 2.0, "max_sigma": 32.0, "num_sigmas": 9},
                          default_normalization_gains={"num_gains": 7, "min_gain": 5.0, "max_gain": 2000.0})
    a, n, g = m.grid_axes(cfg)
    assert np.array_equal(a, np.linspace(0.5, 5, 8)) and np.array_equal(n, np.geomspace(2, 32, 9))
    assert np.array_equal(g, np.log(np.geomspace(5, 2000, 7)))


def test_dn_fixtures_write_a_dn_config_with_measured_truths():
    from gem.configs.config_manager import ConfigurationWrapper as cfg

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "temp", "dn_fixture_config")
    shutil.rmtree(out, ignore_errors=True)
    try:
        fixtures.main([out, "--model", "dn", "--suite", "quick", "--only", "on_grid"])
        cfg.load_configuration(run_type=None, config_filepath=os.path.join(out, "config.xml"))
        assert cfg.pRF_model_details["model"] == "dn"
        assert cfg.default_normalization_gains == {"num_gains": 7, "min_gain": 5.0, "max_gain": 2000.0}
        assert cfg.default_surround_sigmas == {"num_sigmas": 9, "min_sigma": 2.0, "max_sigma": 32.0}
        P = np.load(os.path.join(out, "sim-dn_set-ongrid_cnr-inf_noise-white_truth.npz"))["params"]
        kappa = P[:, 4] * sc.peak_normalization_drive(P, fixtures.load_stimulus("3n2", 0))
        assert np.all((kappa >= sc.DN_COMPRESSION[0]) & (kappa <= sc.DN_COMPRESSION[1]))
        assert np.all((P[:, 3] >= 5 * P[:, 2]) & (P[:, 3] <= 10 * P[:, 2]))
    finally:
        shutil.rmtree(out, ignore_errors=True)

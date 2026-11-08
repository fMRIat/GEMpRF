"""Tier-a (CPU) tests of the model registry and the models' grid hooks: each model's grid centres and axes are the
ones the per-model branches of init_setup / GEMpRFAnalysis built before the registry (2026-11-07).

    python -m pytest gem/tests/test_model_registry.py -q --basetemp=gem/tests/temp/pytest
"""
from types import SimpleNamespace

import numpy as np
import pytest

from gem.model import registry


def _cfg(model, **over):
    cfg = SimpleNamespace(
        pRF_model_details={"model": model},
        default_spatial_grid={"visual_field_radius": "13.5", "num_horizontal_prfs": "51", "num_vertical_prfs": "41"},
        default_sigmas={"min_sigma": "0.5", "max_sigma": "5", "num_sigmas": "8"},
        default_surround_sigmas={"min_sigma": 1.0, "max_sigma": 16.0, "num_sigmas": 16},
        default_exponents={"num_exponents": 8, "min_exponent": 0.05, "max_exponent": 1.0, "fixed_exponent": None},
        optional_analysis_params={"enable": False})
    for k, v in over.items():
        setattr(cfg, k, v)
    return cfg


def _model(cls, **attrs):
    m = object.__new__(cls)                          # skip __init__: it compiles the CUDA module
    for k, v in attrs.items():
        setattr(m, k, v)
    return m


def test_every_config_name_maps_to_its_class_and_unknown_names_fail():
    assert set(registry.MODELS) >= {"2d_gaussian", "1d_gaussian", "dog", "css"}
    for name, cls in registry.MODELS.items():
        assert registry.model_class(_cfg(name)) is cls and cls.config_name == name
    with pytest.raises(ValueError, match="available"):
        registry.model_class(_cfg("ellipse"))


def test_grid_centres_are_the_former_ones():
    cfg = _cfg("2d_gaussian")
    xx, yy = np.linspace(-13.5, 13.5, 51), np.linspace(-13.5, 13.5, 41)
    x_mesh, y_mesh = np.meshgrid(xx, yy)
    former = np.column_stack((y_mesh.ravel(), x_mesh.ravel()))[:, [1, 0]]      # get_prf_spatial_points, then (col, row)
    assert np.array_equal(registry.MODELS["2d_gaussian"].spatial_points(cfg), former)
    assert np.array_equal(registry.MODELS["1d_gaussian"].spatial_points(cfg), xx[:, None])


def test_grid_axes_are_the_former_ones():
    cfg = _cfg("dog")
    sig = np.linspace(0.5, 5.0, 8)
    (gauss,) = _model(registry.MODELS["2d_gaussian"]).grid_axes(cfg)
    assert np.array_equal(gauss, sig)
    centre, surround = _model(registry.MODELS["dog"]).grid_axes(cfg)
    assert np.array_equal(centre, sig) and np.array_equal(surround, np.geomspace(1.0, 16.0, 16))
    size, log_n = _model(registry.MODELS["css"], _fixed_log_n=None).grid_axes(cfg)
    assert np.array_equal(size, sig) and np.array_equal(log_n, np.log(np.geomspace(0.05, 1.0, 8)))
    assert len(_model(registry.MODELS["css"], _fixed_log_n=np.log(0.2)).grid_axes(cfg)) == 1


def test_fit_declarations():
    dog, gauss = registry.MODELS["dog"], registry.MODELS["2d_gaussian"]
    assert gauss.linear_amplitudes == 1 and gauss.has_derivatives
    assert dog.linear_amplitudes == 2 and dog.second_sign == -1 and dog.amplitude_ratio_output == "surround_amplitude_ratio"
    assert all(len(lay) == 4 for lay in dog.regressor_derivatives)
    params = np.arange(8.0).reshape(2, 4)
    (k1, p1), (k2, p2) = dog.regressor_points(params)
    assert k1 == k2 == 0 and np.array_equal(p1, params[:, [0, 1, 2]]) and np.array_equal(p2, params[:, [0, 1, 3]])

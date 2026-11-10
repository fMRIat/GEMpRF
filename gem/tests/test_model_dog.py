"""Tier-a (CPU) tests of the DoG model's grid and its mapping onto the Gaussian basis (no CUDA module built).

    python -m pytest gem/tests/test_model_dog.py -q --basetemp=gem/tests/temp/pytest
"""
import os
import shutil

import numpy as np

from gem.model.prf_DoG_model import PRFDoGModel
from gem.space.PRFSpace import PRFSpace


def _model(radius=4.0):
    m = object.__new__(PRFDoGModel)                 # skip __init__: it compiles the CUDA module
    m._radius = radius
    return m


def _spaces():
    xx = np.linspace(-4, 4, 9)
    x_mesh, y_mesh = np.meshgrid(xx, xx)
    pts = np.column_stack((x_mesh.ravel(), y_mesh.ravel()))
    centre, surround = np.array([0.5, 1.0, 2.0]), np.array([1.0, 3.0, 6.0, 9.0])
    m = _model()
    dog_space = PRFSpace(pts, PRFSpace.make_extra_dimensions(centre, surround))
    dog_space.convert_spatial_to_multidim()
    dog_space.keep_validated_sampling_points(m.get_validated_sampling_points_indices)
    sigmas = np.unique(np.r_[centre, surround])
    basis = PRFSpace(pts, PRFSpace.make_extra_dimensions(sigmas))
    basis.convert_spatial_to_multidim()
    basis.keep_validated_sampling_points(lambda P: np.where(P[:, 0] ** 2 + P[:, 1] ** 2 < 16)[0])
    return dog_space, basis


def test_validity_keeps_the_surround_wider_than_the_centre():
    dog_space, _ = _spaces()
    P = dog_space.multi_dim_points_cpu
    assert np.all(P[:, 3] > P[:, 2]) and np.all(np.hypot(P[:, 0], P[:, 1]) < 4)
    assert _model().to_output_xy_sigma(P).shape == (len(P), 3)


def test_each_dog_point_maps_to_its_centre_and_surround_basis_columns():
    dog_space, basis = _spaces()
    D, B = dog_space.multi_dim_points_cpu, basis.multi_dim_points_cpu
    c, s = PRFDoGModel.regressor_columns(dog_space, [basis])
    assert np.array_equal(B[c], D[:, [0, 1, 2]]) and np.array_equal(B[s], D[:, [0, 1, 3]])
    # also after a cut of the DoG grid
    dog_space.keep_points(np.arange(len(D)) % 3 != 0)
    c, s = PRFDoGModel.regressor_columns(dog_space, [basis])
    D = dog_space.multi_dim_points_cpu
    assert np.array_equal(B[c], D[:, [0, 1, 2]]) and np.array_equal(B[s], D[:, [0, 1, 3]])


def test_the_surround_size_is_nan_where_there_is_no_surround():
    """With a surround amplitude of 0 the surround size has no effect on the fit: written as NaN, the rest unchanged."""
    from gem.run.run_gem_prf_analysis import GEMpRFAnalysis
    params = np.array([[1.0, 2.0, 0.5, 4.0], [0.0, 1.0, 1.0, 6.0], [3.0, 0.0, 2.0, 9.0]])
    ratio = np.array([-0.1, 0.0, -0.0])
    out = GEMpRFAnalysis.undefined_to_nan(_model(), params, {"surround_amplitude_ratio": ratio})
    assert np.array_equal(out[:, :3], params[:, :3])
    assert out[0, 3] == 4.0 and np.isnan(out[1:, 3]).all()
    assert params[1, 3] == 6.0                                              # the input is not modified


def test_dog_fixtures_write_a_dog_config():
    from gem.configs.config_manager import ConfigurationWrapper as cfg
    from sim import fixtures

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "temp", "dog_fixture_config")
    shutil.rmtree(out, ignore_errors=True)
    try:
        fixtures.main([out, "--model", "dog", "--suite", "quick", "--only", "on_grid"])
        cfg.load_configuration(run_type=None, config_filepath=os.path.join(out, "config.xml"))
        assert cfg.pRF_model_details["model"] == "dog"
        assert cfg.default_surround_sigmas == {"num_sigmas": 16, "min_sigma": 1.0, "max_sigma": 16.0}
        assert cfg.default_sigmas["num_sigmas"] == 8
    finally:
        shutil.rmtree(out, ignore_errors=True)

"""Tier-a (CPU) tests of the 1-D Gaussian model's column handling (no CUDA module is built here).

The 1-D model runs through the 2-D Gaussian CUDA kernels as (mu, 0, sigma) on a one-row stimulus; these
tests pin the mappings between its (mu, sigma) columns and the kernels, the grid fallback and the
results files.

    python -m pytest gem/tests/test_model_gaussian_1d.py -q
"""
import numpy as np

from gem.model.prf_gaussian_1d_model import PRFGaussian1DModel
from gem.model.selected_prf_model import SelectedPRFModel


def _model(radius=10.0):
    m = object.__new__(PRFGaussian1DModel)          # skip __init__: it compiles the CUDA module
    m._axis_radius = radius
    return m


def test_columns_map_to_kernel_and_output_as_mu_zero_sigma():
    m = _model()
    p = np.array([[1.5, 0.7], [-3.0, 2.0]])
    assert np.array_equal(m.kernel_points(p), [[1.5, 0.0, 0.7], [-3.0, 0.0, 2.0]])
    assert np.array_equal(m.to_output_xy_sigma(p), m.kernel_points(p))
    assert m.num_dimensions == 2 and m.model_type == SelectedPRFModel.GAUSSIAN_1D
    assert m.output_columns == ("Centerx0", "sigmaMajor") and m.size_columns == (1,)


def test_validity_is_the_open_interval():
    m = _model(13.5)
    pts = np.array([[-13.5, 1.0], [-13.0, 1.0], [0.0, 1.0], [13.5, 2.0]])
    assert m.get_validated_sampling_points_indices(pts).tolist() == [1, 2]


def test_grid_fallback_uses_the_model_columns():
    from gem.run.run_gem_prf_analysis import GEMpRFAnalysis

    m = _model()
    steps = np.array([0.5, 0.6])
    coarse = np.array([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]])
    refined = np.array([[0.2, -1.2],          # negative sigma -> stored as a magnitude
                        [9.0, 1.0],           # 18 steps in mu -> x_too_far
                        [0.0, 9.0]])          # 13 steps in sigma -> sigma_too_far
    out, stats, records = GEMpRFAnalysis.apply_grid_fallback(refined.copy(), coarse, steps, prf_model=m)
    assert np.allclose(out[0], [0.2, 1.2]) and np.allclose(out[1:], coarse[1:])
    assert stats["x_too_far"] == 1 and stats["sigma_too_far"] == 1 and stats["y_too_far"] == 0
    bits = GEMpRFAnalysis.FALLBACK_REASON_BITS
    assert records["reason"].tolist() == [0, bits["x_too_far"], bits["sigma_too_far"]]
    packed = GEMpRFAnalysis._finalize_fallback_records([np.array([1])], [records["reason"][1:2]],
                                                       [records["refined_pre"][1:2]], num_params=2,
                                                       param_columns=m.output_columns)
    assert packed["param_columns"] == "Centerx0,sigmaMajor" and packed["refined_params"].shape == (1, 2)

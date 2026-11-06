"""1-D Gaussian pRF: a position and a size on a one-dimensional stimulus axis (e.g. numerosity, tonotopy).

Parameters (mu, sigma). The stimulus is a single row (height 1, see Stimulus): the model runs through the
2-D Gaussian CUDA kernels unchanged, with every point read as (mu, 0, sigma) on a row at y = 0, so the y
term vanishes. Its derivatives are the 2-D kernels' d/dx and d/dsigma.

Results are written in the standard fields: Centerx0 = mu, Centery0 = 0, sigmaMajor = sigma.
"""
import numpy as np
import cupy as cp

from gem.model.prf_gaussian_model import PRFGaussianModel
from gem.model.selected_prf_model import SelectedPRFModel


class PRFGaussian1DModel(PRFGaussianModel):
    num_spatial_dimensions = 1
    size_columns = (1,)
    fallback_axis_bits = ("x_too_far", "sigma_too_far")
    output_columns = ("Centerx0", "sigmaMajor")

    def __init__(self, visual_field_radius) -> None:
        super().__init__(visual_field_radius)
        self._axis_radius = visual_field_radius

    @property
    def model_type(self) -> SelectedPRFModel:
        return SelectedPRFModel.GAUSSIAN_1D

    @property
    def num_dimensions(self) -> int:
        return 2

    @property
    def model_parameters_list(self) -> list:
        return ["x0", "sigma"]

    @property
    def derivatives_kernels_list(self) -> list:
        dx, _dy, dsigma = self._derivative_kernels_list
        return [dx, dsigma]

    def get_validated_sampling_points_indices(self, multidim_points: np.ndarray) -> np.ndarray:
        """Keep positions strictly inside the grid radius (the 1-D analogue of the 2-D disc)."""
        return np.where(np.abs(multidim_points[:, 0]) < self._axis_radius)[0]

    def kernel_points(self, points):
        xp = cp.get_array_module(points)
        return xp.stack([points[:, 0], xp.zeros_like(points[:, 0]), points[:, 1]], axis=1)

    def to_output_xy_sigma(self, params):
        return self.kernel_points(params)

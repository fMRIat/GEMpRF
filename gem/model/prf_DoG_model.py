"""Difference-of-Gaussians pRF (Zuiderbaan et al. 2012): an excitatory centre minus a suppressive surround.

Parameters (x, y, sigma_centre, sigma_surround), on a grid of centre sigmas (default_sigmas) and surround sigmas
(default_surround_sigmas) with sigma_surround > sigma_centre. Both amplitudes are linear and fitted per vertex
(gem.core.two_amplitudes); the model needs no CUDA of its own: it is evaluated from the Gaussian basis (gem.fitting.dog_fit).

Results: Centerx0, Centery0, sigmaMajor = centre sigma, plus sigma2 (surround sigma) and the surround/centre
amplitude ratio.
"""
import numpy as np

from gem.model.prf_gaussian_model import PRFGaussianModel
from gem.model.selected_prf_model import SelectedPRFModel
from gem.space.PRFSpace import PRFSpace


class PRFDoGModel(PRFGaussianModel):
    size_columns = (2, 3)
    fallback_axis_bits = ("x_too_far", "y_too_far", "sigma_too_far", "sigma_too_far")
    output_columns = ("Centerx0", "Centery0", "sigmaMajor", "sigma2")

    def __init__(self, visual_field_radius) -> None:
        super().__init__(visual_field_radius)
        self._radius = visual_field_radius

    @property
    def model_type(self) -> SelectedPRFModel:
        return SelectedPRFModel.DoG

    @property
    def num_dimensions(self) -> int:
        return 4

    @property
    def model_parameters_list(self) -> list:
        return ["x0", "y0", "sigma", "sigma_surround"]

    def get_validated_sampling_points_indices(self, multidim_points: np.ndarray) -> np.ndarray:
        """Centres inside the grid disc, and a surround wider than the centre."""
        p = multidim_points
        return np.where((p[:, 0] ** 2 + p[:, 1] ** 2 < self._radius ** 2) & (p[:, 3] > p[:, 2]))[0]

    def to_output_xy_sigma(self, params):
        return params[:, :3]

    def infeasible(self, params):
        """No longer a DoG: the surround is not wider than the centre."""
        return np.abs(params[:, 3]) <= np.abs(params[:, 2])

    def basis(self, prf_space):
        """The Gaussian model and grid the DoG is built from: same positions, every centre and surround sigma."""
        sigmas = np.unique(np.concatenate([np.asarray(d) for d in prf_space.extra_dimensions]))
        basis_space = PRFSpace(prf_space.points_xy, PRFSpace.make_extra_dimensions(sigmas))
        basis_space.convert_spatial_to_multidim()
        gaussian = PRFGaussianModel(visual_field_radius=self._radius)
        basis_space.keep_validated_sampling_points(gaussian.get_validated_sampling_points_indices)
        return gaussian, basis_space

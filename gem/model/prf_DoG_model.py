"""Difference-of-Gaussians pRF (Zuiderbaan et al. 2012): an excitatory centre minus a suppressive surround.

Parameters (x, y, sigma_centre, sigma_surround), on a grid of centre sigmas (default_sigmas) and surround sigmas
(default_surround_sigmas) with sigma_surround > sigma_centre. Both amplitudes are linear and fitted per vertex
(gem.core.two_amplitudes); the model needs no CUDA of its own: it is evaluated from the Gaussian basis
(gem.fitting.two_amplitude_fit).

Results: Centerx0, Centery0, sigmaMajor = centre sigma, plus sigma2 (surround sigma) and the surround/centre
amplitude ratio.
"""
import numpy as np

from gem.model.prf_gaussian_model import PRFGaussianModel, default_sigmas
from gem.model.selected_prf_model import SelectedPRFModel
from gem.space.PRFSpace import PRFSpace


class PRFDoGModel(PRFGaussianModel):
    config_name = "dog"
    linear_amplitudes = 2
    second_sign = -1                                   # the surround is suppressive
    amplitude_ratio_output = "surround_amplitude_ratio"
    #: without a surround the surround size has no effect: any value fits the same (coimbra24 2026-11-10: 689 vertices
    #: whose written sigma_surround moved within a grid step with unchanged R^2)
    second_amplitude_columns = (3,)
    #: per regressor (centre, surround): the signal models' derivative (x, y, sigma) behind each parameter
    #: (x, y, sigma_c, sigma_s); None where the parameter does not move that regressor
    regressor_derivatives = ((0, 1, 2, None), (0, 1, None, 2))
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

    def grid_axes(self, cfg):
        """Centre sigmas from default_sigmas, surround sigmas log-spaced from default_surround_sigmas."""
        sur = cfg.default_surround_sigmas
        return PRFSpace.make_extra_dimensions(default_sigmas(cfg), np.geomspace(sur['min_sigma'], sur['max_sigma'], sur['num_sigmas']))

    def get_validated_sampling_points_indices(self, multidim_points: np.ndarray) -> np.ndarray:
        """Centres inside the grid disc, and a surround wider than the centre."""
        p = multidim_points
        return np.where((p[:, 0] ** 2 + p[:, 1] ** 2 < self._radius ** 2) & (p[:, 3] > p[:, 2]))[0]

    def to_output_xy_sigma(self, params):
        return params[:, :3]

    def infeasible(self, params):
        """No longer a DoG: the surround is not wider than the centre."""
        return np.abs(params[:, 3]) <= np.abs(params[:, 2])

    def signal_models(self, prf_space):
        """The Gaussian model and grid the DoG is built from: same positions, every centre and surround sigma."""
        sigmas = np.unique(np.concatenate([np.asarray(d) for d in prf_space.extra_dimensions]))
        basis_space = PRFSpace(prf_space.points_xy, PRFSpace.make_extra_dimensions(sigmas))
        basis_space.convert_spatial_to_multidim()
        gaussian = PRFGaussianModel(visual_field_radius=self._radius)
        basis_space.keep_validated_sampling_points(gaussian.get_validated_sampling_points_indices)
        return [(gaussian, basis_space)]

    @staticmethod
    def regressor_columns(dog_space, signal_spaces):
        """Basis column of each DoG point's centre and surround Gaussian (host int64 arrays)."""
        (basis_space,) = signal_spaces
        sig_c, sig_s = (np.asarray(d) for d in dog_space.extra_dimensions)
        sig_b = np.asarray(basis_space.extra_dimensions[0])
        xy, rest = np.divmod(dog_space.validated_full_indices, len(sig_c) * len(sig_s))
        i_c, i_s = np.divmod(rest, len(sig_s))
        valid_b = basis_space.validated_full_indices
        cols = [np.searchsorted(valid_b, xy * len(sig_b) + np.searchsorted(sig_b, s)) for s in (sig_c[i_c], sig_s[i_s])]
        return cols[0].astype(np.int64), cols[1].astype(np.int64)

    @staticmethod
    def regressor_points(params):
        """[(signal model index, points)] of the centre and the surround Gaussian at DoG parameters (V, 4)."""
        return [(0, params[:, [0, 1, 2]]), (0, params[:, [0, 1, 3]])]

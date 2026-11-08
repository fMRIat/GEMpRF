"""Elliptical Gaussian pRF (mrVista's "one oval Gaussian"): an anisotropic Gaussian with its major axis at angle theta.

GEM fits it in log-covariance coordinates (x, y, s, e1, e2): size s = sqrt(sigma_major * sigma_minor) and the
ellipticity vector (e1, e2) = eps (cos 2 theta, sin 2 theta), eps = ln(sigma_major / sigma_minor). The covariance is
s^2 exp(E), E = [[e1, e2], [e2, -e1]]. A round pRF is e = 0, so no parameter is periodic or undefined (in
(sigma_major, sigma_minor, theta), theta wraps and is undefined for a round pRF, where a quadratic step is ill-posed).
The grid is default_sigmas (s) times a square of default_ellipticities values in (e1, e2), kept within the largest
aspect ratio. The kernels (value and five derivatives) are gem/kernels/elliptical_gaussian_kernel.cu; the model is
linear in the stimulus, so GEM's HRF-convolved stimulus and one-amplitude fit apply unchanged.

Measured pRFs in early visual cortex are close to round: aspect ratios below ~2 (Lerma-Usabiaga, Winawer & Wandell
2021, J Neurosci 41:3410), and ratios of ~1.5 cannot be told from a circle.

Results: Centerx0, Centery0, sigmaMajor, sigmaMinor, Theta (major-axis angle from the x axis, radians in [0, pi)).
"""
import numpy as np

from gem.model.prf_gaussian_model import PRFGaussianModel, default_sigmas
from gem.model.selected_prf_model import SelectedPRFModel
from gem.space.PRFSpace import PRFSpace
from gem.utils.hpc_cupy_utils import HpcUtils as gpu_utils


class PRFEllipticalModel(PRFGaussianModel):
    config_name = "elliptical_gaussian"
    stageable = True
    kernel_num_dimensions = 5
    size_columns = (2,)
    unbounded_columns = (0, 1, 2)                     # the ellipticity at most one step past the largest aspect ratio
    fallback_axis_bits = ("x_too_far", "y_too_far", "sigma_too_far", "ellipticity_too_far", "ellipticity_too_far")
    output_columns = ("Centerx0", "Centery0", "sigmaMajor", "sigmaMinor", "Theta")
    fit_columns = ("Centerx0", "Centery0", "size", "ellipticity_1", "ellipticity_2")

    def __init__(self, visual_field_radius, max_aspect_ratio=3.0) -> None:
        super().__init__(visual_field_radius)
        self._radius = visual_field_radius
        self._max_eps = float(np.log(max_aspect_ratio))
        module = gpu_utils.get_raw_module('elliptical_gaussian_kernel')
        self._value_kernel = module.get_function("egc_value_kernel")
        self._derivative_kernels = [module.get_function(f"egc_{k}_kernel") for k in ("dx", "dy", "ds", "de1", "de2")]

    @classmethod
    def from_config(cls, cfg, spatial_points_xy):
        return cls(visual_field_radius=np.max(spatial_points_xy), max_aspect_ratio=cfg.default_ellipticities["max_aspect_ratio"])

    @property
    def model_type(self) -> SelectedPRFModel:
        return SelectedPRFModel.ELLIPTICAL

    @property
    def num_dimensions(self) -> int:
        return 5

    @property
    def model_parameters_list(self) -> list:
        return ["x0", "y0", "size", "ellipticity_1", "ellipticity_2"]

    @property
    def model_curves_kernel(self):
        return self._value_kernel

    @property
    def derivatives_kernels_list(self) -> list:
        return self._derivative_kernels

    def grid_axes(self, cfg):
        """Sizes from default_sigmas; e1 and e2 each num_ellipticities values in [-ln r_max, ln r_max]."""
        e = np.linspace(-self._max_eps, self._max_eps, int(cfg.default_ellipticities["num_ellipticities"]))
        return PRFSpace.make_extra_dimensions(default_sigmas(cfg), e, e.copy())

    def get_validated_sampling_points_indices(self, multidim_points: np.ndarray) -> np.ndarray:
        """Centres inside the grid disc, aspect ratio up to the largest one."""
        p = multidim_points
        return np.where((p[:, 0] ** 2 + p[:, 1] ** 2 < self._radius ** 2)
                        & (p[:, 3] ** 2 + p[:, 4] ** 2 <= self._max_eps ** 2 * (1 + 1e-9)))[0]

    def to_output(self, params):
        eps = np.hypot(params[:, 3], params[:, 4])
        theta = np.mod(0.5 * np.arctan2(params[:, 4], params[:, 3]), np.pi)
        return np.c_[params[:, :2], params[:, 2] * np.exp(eps / 2), params[:, 2] * np.exp(-eps / 2), theta]

    def to_output_xy_sigma(self, params):
        return self.to_output(np.asarray(params))[:, :3]

    def output_grid_steps(self, steps):
        return np.asarray(steps)[:3]                                     # x, y, size

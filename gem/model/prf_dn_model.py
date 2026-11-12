"""Divisive normalization pRF (Aqil, Knapen & Dumoulin 2021, PNAS 118:e2108713118), as prfmodel's DivNorm model.

prfmodel / Aqil: R = (a u_a + b) / (c u_n + d) - b / d, with the drives u_a, u_n of an activation and a normalization
Gaussian that share the centre (sigma_n >= sigma_a), before the HRF. Divided by d (A = a/d, B = b/d, C = c/d):

    R = A * u_a / (1 + C u_n) - B * C u_n / (1 + C u_n)

two regressors with linear amplitudes A > 0 and B >= 0 (GEM's two-amplitude fit, second amplitude subtracted as for
a DoG surround), and the nonlinear parameters (x, y, sigma_a, sigma_n, C), fitted as (x, y, sigma_a, sigma_n, log C).
The drives are the fraction of each Gaussian's volume on the stimulus, u = sum(G . S) * pixel area / (2 pi sigma^2):
dimensionless and independent of the stimulus resolution (prfmodel sums its volume-normalized Gaussian over the
pixels without the pixel area, so its c/d is GEM's C / pixel area). For C u_n << 1 the model is a DoG with surround
amplitude B C / A; C u_n = (1 - n) / n gives a CSS-like compression of exponent n at that drive (prfmodel's
init_div_norm_from_dog_css).

The model uses the Gaussian CUDA kernels on the stimulus before the HRF (two per point); the derivatives follow
from the chain rule (neural_response). The full grid search holds every grid point's two regressors on the GPU,
so it suits moderate grids (a staged search is not built yet).

Results: Centerx0, Centery0, sigmaMajor = sigma_a, sigma2 = sigma_n, normalization_gain = C (= c/d), and
baseline_ratio = -B / A (= -b/a; <= 0).
"""
import copy

import cupy as cp
import numpy as np

from gem.model.prf_gaussian_model import PRFGaussianModel, default_sigmas
from gem.model.selected_prf_model import SelectedPRFModel
from gem.space.PRFSpace import PRFSpace


class PRFDNModel(PRFGaussianModel):
    config_name = "dn"
    stageable = True
    # sim recovery, quick and standard suites (2026-11-11): from the neighbour scores alone as good as with derivatives
    # (noisy sets: 8 vs 5 errors beyond 2 SE, within chance), coimbra24 sub-002 341 -> 66 s per input, R2 unchanged
    auto_derivatives = False
    linear_amplitudes = 2
    second_sign = -1                                   # the normalization regressor is subtracted (B >= 0)
    amplitude_ratio_output = "baseline_ratio"
    #: each regressor's own derivatives, one per parameter (x, y, sigma_a, sigma_n, log C)
    regressor_derivatives = ((0, 1, 2, 3, 4), (0, 1, 2, 3, 4))
    size_columns = (2, 3)
    fallback_axis_bits = ("x_too_far", "y_too_far", "sigma_too_far", "sigma_too_far", "gain_too_far")
    output_columns = ("Centerx0", "Centery0", "sigmaMajor", "sigma2", "normalization_gain")
    fit_columns = ("Centerx0", "Centery0", "sigmaMajor", "sigma2", "log_normalization_gain")
    unbounded_columns = (0, 1, 2, 3)                   # log C: at most one step past the grid edge
    nonlinear_before_hrf = True
    num_kernel_sets = 2
    # the drives are the cost of a signal (coimbra24, 2026-11-11: ~11 us per regressor on a GPU, ~10 of them the two
    # Gaussians' curves and their products with the stimulus): both regressors of a grid point from one pair of drives
    shared_drives = True
    #: per Gaussian (activation, normalization) the Gaussian-kernel derivative (x, y, sigma) behind each parameter
    du_kernel = ((0, 1, 2, None, None), (0, 1, None, 2, None))

    def __init__(self, visual_field_radius) -> None:
        super().__init__(visual_field_radius)
        self._radius = visual_field_radius
        self._regressor = None

    @property
    def model_type(self) -> SelectedPRFModel:
        return SelectedPRFModel.DN

    @property
    def num_dimensions(self) -> int:
        return 5

    @property
    def model_parameters_list(self) -> list:
        return ["x0", "y0", "sigma_activation", "sigma_normalization", "log_normalization_gain"]

    def grid_axes(self, cfg):
        """sigma_a from default_sigmas, sigma_n log-spaced from default_surround_sigmas, log C from the log-spaced
        default_normalization_gains."""
        sur, gains = cfg.default_surround_sigmas, cfg.default_normalization_gains
        return PRFSpace.make_extra_dimensions(default_sigmas(cfg), np.geomspace(sur['min_sigma'], sur['max_sigma'], sur['num_sigmas']),
                                              np.log(np.geomspace(gains['min_gain'], gains['max_gain'], gains['num_gains'])))

    def get_validated_sampling_points_indices(self, multidim_points: np.ndarray) -> np.ndarray:
        """Centres inside the grid disc, and a normalization Gaussian wider than the activation Gaussian."""
        p = multidim_points
        return np.where((p[:, 0] ** 2 + p[:, 1] ** 2 < self._radius ** 2) & (p[:, 3] > p[:, 2]))[0]

    def infeasible(self, params):
        return np.abs(params[:, 3]) <= np.abs(params[:, 2])

    def kernel_point_sets(self, points):
        return [points[:, [0, 1, 2]], points[:, [0, 1, 3]]]

    def to_output_xy_sigma(self, params):
        return params[:, :3]

    def to_output(self, params):
        return np.c_[params[:, :4], np.exp(params[:, 4])]

    # -- the two regressors -------------------------------------------------------------------------------------
    def regressor(self, j):
        """The model as the signal model of regressor j (0: activation, 1: normalization)."""
        view = copy.copy(self)
        view._regressor = j
        return view

    def signal_models(self, prf_space):
        return [(self.regressor(0), prf_space), (self.regressor(1), prf_space)]

    @staticmethod
    def regressor_columns(dn_space, signal_spaces):
        n = len(dn_space.multi_dim_points_cpu)
        return np.arange(n, dtype=np.int64), np.arange(n, 2 * n, dtype=np.int64)

    @staticmethod
    def regressor_points(params):
        return [(0, params), (1, params)]

    def neural_response(self, us, dus, params, derivative_wrt, pixel_area):
        """Regressor ``self._regressor`` before the HRF, or its derivative with respect to parameter ``derivative_wrt``
        of (x, y, sigma_a, sigma_n, log C).

        us: the drives G . S of the activation and the normalization Gaussian (N, T); dus: their derivatives with
        respect to x, y or sigma (du_kernel), None where a parameter does not move that Gaussian. With the volume
        fraction u' = u * pixel_area / (2 pi sigma^2): du'/dsigma = (du/dsigma - 2 u / sigma) * pixel_area / (2 pi sigma^2);
        dC/dlog C = C; regressor 0 = u'_a / D, regressor 1 = C u'_n / D = 1 - 1 / D with D = 1 + C u'_n.
        """
        xp = cp.get_array_module(us[0])
        sigma = (params[:, 2:3], params[:, 3:4])
        scale = [pixel_area / (2 * np.pi * s ** 2) for s in sigma]
        u_a, u_n = (u * f for u, f in zip(us, scale))
        C = xp.exp(params[:, 4:5])
        D = 1.0 + C * u_n
        if derivative_wrt is None:
            return u_a / D if self._regressor == 0 else C * u_n / D
        k = int(derivative_wrt)
        du = []
        for j, (u, d, f) in enumerate(zip((u_a, u_n), dus, scale)):
            if d is None:
                du.append(0.0)
            else:
                du.append(d * f - (2.0 * u / sigma[j] if k == 2 + j else 0.0))
        dC = C if k == 4 else 0.0
        dD = C * du[1] + dC * u_n
        return du[0] / D - u_a * dD / D ** 2 if self._regressor == 0 else dD / D ** 2

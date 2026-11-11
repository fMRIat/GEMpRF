"""Compressive spatial summation pRF (Kay, Winawer, Mezer & Wandell 2013, J Neurophysiol 110:481).

BOLD = g * HRF * (G . S)^n: the stimulus summed over an isotropic Gaussian G (peak 1, sigma), raised to the
exponent n (compressive for n < 1), then convolved with the HRF. The gain g is linear and profiled out as for the
Gaussian. The model uses the Gaussian CUDA kernels on the stimulus before the HRF (SignalSynthesizer,
``nonlinear_before_hrf``); everything else is GEM's generic grid search and fine fit.

GEM fits it in Kay's coordinates (x, y, size, log n): size = sigma / sqrt(n) is Kay's pRF size (the SD of the
response to a point stimulus), on the default_sigmas axis, and log n on the log-spaced default_exponents. The data
determine the size well and the exponent hardly at all (a bar stimulus changes the fit by ~1e-5 of 1 - R^2 when n
doubles). In (sigma, n) the size is a curved ridge across the grid, which one quadratic step cannot follow; in
(size, log n) it is an axis (CPU study, `.claude/multiparam-models-findings.md` section 10).

The fine fit's step may run past the grid edge in x, y and size, but by at most one step in log n: far below the
grid (n ~0.005) the response depends on the Gaussian's tails near 1e-300 and means nothing.

With ``fixed_exponent`` (config: default_exponents/@fixed_exponent) n is not fitted: the model has the parameters
(x, y, size) and writes the fixed n.

Results: Centerx0, Centery0, sigmaMajor = sigma (the Gaussian's), exponent = n.
"""
import cupy as cp
import numpy as np

from gem.model.prf_gaussian_model import PRFGaussianModel, default_sigmas
from gem.space.PRFSpace import PRFSpace
from gem.model.selected_prf_model import SelectedPRFModel


class PRFCSSModel(PRFGaussianModel):
    config_name = "css"
    # sim recovery, quick and standard suites (2026-11-11): from the neighbour scores alone better than with derivatives
    # (noisy sets: 31 errors beyond 2 SE larger with derivatives, 0 without), and no 47 GB derivative store (coimbra24)
    auto_derivatives = False
    stageable = True
    fallback_axis_bits = ("x_too_far", "y_too_far", "sigma_too_far", "exponent_too_far")
    output_columns = ("Centerx0", "Centery0", "sigmaMajor", "exponent")
    fit_columns = ("Centerx0", "Centery0", "size", "log_exponent")
    unbounded_columns = (0, 1, 2)
    nonlinear_before_hrf = True
    #: per Gaussian (one), the Gaussian-kernel derivative (x, y, sigma) in each parameter's chain rule: size and log n
    #: both move sigma
    du_kernel = ((0, 1, 2, 2),)

    def __init__(self, visual_field_radius, fixed_exponent=None) -> None:
        super().__init__(visual_field_radius)
        self._radius = visual_field_radius
        self._fixed_log_n = None if fixed_exponent is None else float(np.log(fixed_exponent))
        if self._fixed_log_n is not None:
            self.fallback_axis_bits, self.fit_columns = self.fallback_axis_bits[:3], self.fit_columns[:3]

    @classmethod
    def from_config(cls, cfg, spatial_points_xy):
        return cls(visual_field_radius=np.max(spatial_points_xy), fixed_exponent=cfg.default_exponents.get("fixed_exponent"))

    def grid_axes(self, cfg):
        """Kay's sizes from default_sigmas and log n from the log-spaced default_exponents (none if n is fixed)."""
        ex = cfg.default_exponents
        log_n = () if self._fixed_log_n is not None else (np.log(np.geomspace(ex['min_exponent'], ex['max_exponent'], ex['num_exponents'])),)
        return PRFSpace.make_extra_dimensions(default_sigmas(cfg), *log_n)

    @property
    def model_type(self) -> SelectedPRFModel:
        return SelectedPRFModel.CSS

    @property
    def num_dimensions(self) -> int:
        return 4 if self._fixed_log_n is None else 3

    @property
    def model_parameters_list(self) -> list:
        return ["x0", "y0", "size", "log_exponent"][:self.num_dimensions]

    def _log_n(self, params, xp=np):
        """(N, 1) log n: the fitted column, or the fixed exponent."""
        return params[:, 3:4] if self._fixed_log_n is None else xp.full((len(params), 1), self._fixed_log_n)

    def get_validated_sampling_points_indices(self, multidim_points: np.ndarray) -> np.ndarray:
        p = multidim_points
        return np.where(p[:, 0] ** 2 + p[:, 1] ** 2 < self._radius ** 2)[0]

    def kernel_points(self, points):
        return np.c_[points[:, :2], points[:, 2:3] * np.exp(self._log_n(points) / 2)]

    def to_output(self, params):
        return np.c_[self.kernel_points(params), np.exp(self._log_n(params))]

    def to_output_xy_sigma(self, params):
        return self.kernel_points(params)

    def output_grid_steps(self, steps):
        return np.asarray(steps)[:3]                                     # x, y, size

    def neural_response(self, us, dus, params, derivative_wrt, pixel_area=None):
        """u^n, or its derivative with respect to parameter ``derivative_wrt`` of (x, y, size, log n).

        us = [u]: u = G . S (N, T) is >= 0; dus = [du]: its derivative with respect to x, y or sigma (``du_kernel``). With
        sigma = size * sqrt(n): dsigma/dsize = sqrt(n), dsigma/dlog n = sigma / 2, dn/dlog n = n. Where u is 0
        (a blank frame) the response and every derivative are 0.
        """
        (u,), du = us, (None if dus is None else dus[0])        # one Gaussian; u^n needs no pixel area (scale-free)
        xp = cp.get_array_module(u)
        n = xp.exp(self._log_n(params, xp))
        on = u > 0
        u_safe = xp.where(on, u, 1.0)
        un = u_safe ** n
        if derivative_wrt is None:
            out = un
        else:
            via_sigma = n * un / u_safe * du
            if derivative_wrt == 2:
                out = via_sigma * xp.sqrt(n)
            elif derivative_wrt == 3:
                out = n * un * xp.log(u_safe) + via_sigma * params[:, 2:3] * xp.sqrt(n) / 2
            else:
                out = via_sigma
        return xp.where(on, out, 0.0)

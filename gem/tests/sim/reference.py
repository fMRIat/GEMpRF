"""Independent NumPy reference for the 2-D Gaussian pRF forward model.

Nothing here imports `gem`. The conventions below are GEM's, re-implemented from their definitions, so
that a noise-free timecourse generated here is exactly representable by GEM's model (checked on the GPU by
test_sim_recovery_gaussian.test_gem_signals_match_the_independent_reference):

* Visual field: the stimulus array is (rows, cols, frames). Row ``r`` sits at
  ``y = linspace(-vf, vf, rows)[r]`` and column ``c`` at ``x = linspace(-vf, vf, cols)[c]``, with
  ``vf`` the stimulus radius in degrees (config ``stimulus/visual_field``). No flips. A 1-D stimulus is a
  single row, at y = 0.
* pRF weights are *not* area-normalised: an isotropic Gaussian has peak 1 (as GEM's CUDA kernel).
* HRF: SPM two-gamma sampled at ``arange(t_start, t_stop, TR)``, normalised to unit sum
  (config ``default_hrf``). Convolution is causal and truncated to the stimulus length.
* High temporal resolution: the signal is formed on the fine grid and sampled at
  ``linspace(0, T_hi, n_down, endpoint=False).astype(int) + round(mean(step) * slice_time_ref)``.
* Nuisance: ``2*nDCT + 1`` cosines ``cos(f * linspace(0, 2pi, T))`` for ``f = 0, 0.5, ..., nDCT``,
  orthonormalised by QR. GEM projects them out of model signals and data.

Models (parameter names follow prfmodel): ``gaussian_2d`` (mu_x, mu_y, sigma) and ``gaussian_1d``
(mu, sigma; a Gaussian along x on a one-row stimulus), each with a linear ``amplitude``, and ``dog``
(mu_x, mu_y, sigma_center, sigma_surround): amplitude_center * centre - amplitude_surround * surround, both peak-1
Gaussians, so a positive amplitude_surround is a suppressive surround, ``css`` (mu_x, mu_y, sigma, n; Kay et
al. 2013): amplitude * HRF * (G . S)^n, the exponent applied to the summed stimulus before the HRF, and ``dn``
(mu_x, mu_y, sigma_activation, sigma_normalization, normalization_gain; Aqil, Knapen & Dumoulin 2021, prfmodel's
DivNorm divided by its d): amplitude * u_a / (1 + C u_n) - baseline * C u_n / (1 + C u_n) before the HRF, with u
the fraction of each Gaussian's volume on the stimulus, sum(G . S) * pixel area / (2 pi sigma^2), and
``elliptical_gaussian`` (mu_x, mu_y, sigma_major, sigma_minor, theta): exp(-(u^2 / sigma_major^2 + v^2 / sigma_minor^2) / 2)
in coordinates (u, v) rotated by theta (the major axis' angle from the x axis).
"""
from dataclasses import dataclass, field

import numpy as np
from scipy import special

MODELS = {"gaussian_2d": (("mu_x", "mu_y", "sigma"), ("amplitude",)),
          "gaussian_1d": (("mu", "sigma"), ("amplitude",)),
          "dog": (("mu_x", "mu_y", "sigma_center", "sigma_surround"), ("amplitude_center", "amplitude_surround")),
          "css": (("mu_x", "mu_y", "sigma", "n"), ("amplitude",)),
          "dn": (("mu_x", "mu_y", "sigma_activation", "sigma_normalization", "normalization_gain"), ("amplitude", "baseline")),
          "elliptical_gaussian": (("mu_x", "mu_y", "sigma_major", "sigma_minor", "theta"), ("amplitude",))}


def parameter_names(model):
    return MODELS[model][0]


def linear_names(model):
    return MODELS[model][1]


def elliptical_size_e(params):
    """Elliptical (mu_x, mu_y, sigma_major, sigma_minor, theta) in GEM's fit coordinates (mu_x, mu_y, size, e1, e2):
    size = sqrt(sigma_major sigma_minor), (e1, e2) = ln(sigma_major / sigma_minor) (cos 2 theta, sin 2 theta)."""
    P = np.atleast_2d(np.asarray(params, dtype=np.float64))
    eps = np.log(P[:, 2] / P[:, 3])
    return np.c_[P[:, :2], np.sqrt(P[:, 2] * P[:, 3]), eps * np.cos(2 * P[:, 4]), eps * np.sin(2 * P[:, 4])]


def elliptical_from_size_e(coords):
    """Inverse of elliptical_size_e, theta in [0, pi)."""
    K = np.atleast_2d(np.asarray(coords, dtype=np.float64))
    eps = np.hypot(K[:, 3], K[:, 4])
    return np.c_[K[:, :2], K[:, 2] * np.exp(eps / 2), K[:, 2] * np.exp(-eps / 2),
                 np.mod(0.5 * np.arctan2(K[:, 4], K[:, 3]), np.pi)]


def css_size_log_n(params):
    """CSS (mu_x, mu_y, sigma, n) in Kay et al.'s coordinates (mu_x, mu_y, size = sigma / sqrt(n), log n)."""
    P = np.atleast_2d(np.asarray(params, dtype=np.float64))
    return np.c_[P[:, :2], P[:, 2] / np.sqrt(P[:, 3]), np.log(P[:, 3])]


def css_from_size_log_n(coords):
    """Inverse of css_size_log_n."""
    K = np.atleast_2d(np.asarray(coords, dtype=np.float64))
    n = np.exp(K[:, 3])
    return np.c_[K[:, :2], K[:, 2] * np.sqrt(n), n]


# --------------------------------------------------------------------------------------------------
# Stimulus and acquisition
# --------------------------------------------------------------------------------------------------

#: GEM's default HRF (analysis_config.xml, <default_hrf>)
DEFAULT_HRF = dict(t_start=0.0, t_stop=45.0, peak_delay=6.16, under_delay=12.0, peak_disp=0.85,
                   under_disp=0.82, peak_to_undershoot=2.15, normalize=True)


@dataclass
class RefStimulus:
    """A stimulus as GEM analyses it (already at analysis resolution): frames (rows, cols, T)."""

    frames: np.ndarray
    TR: float
    radius: float
    hrf: dict = field(default_factory=lambda: dict(DEFAULT_HRF))
    n_down: int = None
    slice_time_ref: float = None

    @property
    def num_frames_hi(self):
        return self.frames.shape[-1]

    @property
    def num_frames(self):
        return self.num_frames_hi if self.n_down is None else self.n_down

    def pixel_coordinates(self):
        """(x, y) per pixel, flattened in C order over (rows, cols)."""
        rows, cols = self.frames.shape[:2]
        ys = np.linspace(-self.radius, self.radius, rows) if rows > 1 else np.zeros(1)
        xs = np.linspace(-self.radius, self.radius, cols)
        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        return xx.ravel(), yy.ravel()

    def flat_frames(self):
        """(pixels, T) float64."""
        return np.asarray(self.frames, dtype=np.float64).reshape(-1, self.num_frames_hi)


def spm_hrf(t, peak_delay, under_delay, peak_disp, under_disp, peak_to_undershoot, normalize=True):
    """SPM two-gamma HRF, written from the gamma density (no scipy.stats)."""
    t = np.asarray(t, dtype=np.float64)

    def gamma_pdf(x, shape, scale):
        return np.exp((shape - 1) * np.log(x) - x / scale - special.gammaln(shape) - shape * np.log(scale))

    h = np.zeros_like(t)
    pos = t > 0
    h[pos] = (gamma_pdf(t[pos], peak_delay / peak_disp, peak_disp)
              - gamma_pdf(t[pos], under_delay / under_disp, under_disp) / peak_to_undershoot)
    return h / h.sum() if normalize else h


def hrf_curve(stim: RefStimulus):
    p = stim.hrf
    t = np.arange(p["t_start"], p["t_stop"], stim.TR)
    return spm_hrf(t, p["peak_delay"], p["under_delay"], p["peak_disp"], p["under_disp"],
                   p["peak_to_undershoot"], p["normalize"])


def convolve_causal(timecourses, h):
    """Causal convolution along the last axis, truncated to the input length (direct sum)."""
    timecourses = np.atleast_2d(timecourses)
    T = timecourses.shape[-1]
    out = np.zeros_like(timecourses, dtype=np.float64)
    for lag in range(min(len(h), T)):
        out[..., lag:] += h[lag] * timecourses[..., :T - lag]
    return out


def downsample_indices(num_frames_hi, n_down, slice_time_ref):
    idx = np.floor(np.arange(n_down) * (num_frames_hi / n_down)).astype(int)
    step = (np.diff(idx).mean() * slice_time_ref).round().astype(int)
    return idx + step


def sample_frames(timecourses, stim: RefStimulus):
    if stim.n_down is None:
        return timecourses
    return timecourses[..., downsample_indices(stim.num_frames_hi, stim.n_down, stim.slice_time_ref)]


def dct_basis(num_frames, nDCT):
    """Orthonormal nuisance basis (T, 2*nDCT+1), sign fixed so the first entry is positive."""
    tc = np.linspace(0.0, 2.0 * np.pi, num_frames)
    freqs = np.arange(0.0, nDCT + 0.5, 0.5)
    q, _ = np.linalg.qr(np.cos(np.outer(tc, freqs)))
    return q * np.sign(q[0, 0])


def project_out(timecourses, Q):
    """Remove the span of Q from (n, T) timecourses."""
    return timecourses - (timecourses @ Q) @ Q.T


# --------------------------------------------------------------------------------------------------
# Forward model
# --------------------------------------------------------------------------------------------------

def gaussian_weights(x, y, mu_x, mu_y, sigma):
    """(n, pixels) isotropic Gaussian, peak 1."""
    col = lambda v: np.atleast_1d(v)[:, None]  # noqa: E731
    return np.exp(-((x[None, :] - col(mu_x)) ** 2 + (y[None, :] - col(mu_y)) ** 2) / (2.0 * col(sigma) ** 2))


def neural_drive(weights, stim: RefStimulus):
    """(n, T_hi) = weights @ stimulus."""
    return weights @ stim.flat_frames()


def bold_signals(params, stim: RefStimulus, exponent=None):
    """(n, T) unit-amplitude BOLD timecourses for (n, 3) parameters mu_x, mu_y, sigma; with ``exponent`` (n,) the
    neural drive is raised to it before the HRF (CSS)."""
    params = np.atleast_2d(np.asarray(params, dtype=np.float64))
    x, y = stim.pixel_coordinates()
    neural = neural_drive(gaussian_weights(x, y, params[:, 0], params[:, 1], params[:, 2]), stim)
    if exponent is not None:
        neural = neural ** np.asarray(exponent, dtype=np.float64)[:, None]
    return sample_frames(convolve_causal(neural, hrf_curve(stim)), stim)


def as_2d_params(model, params):
    """(n, 3) mu_x, mu_y, sigma for either model (1-D: mu_y = 0, on the one-row stimulus)."""
    params = np.atleast_2d(np.asarray(params, dtype=np.float64))
    if model == "gaussian_2d":
        return params
    if model == "gaussian_1d":
        return np.c_[params[:, 0], np.zeros(len(params)), params[:, 1]]
    raise KeyError(model)


def pixel_area(stim: RefStimulus):
    """Area of one stimulus pixel (deg^2)."""
    rows, cols = stim.frames.shape[:2]
    return (2 * stim.radius / (cols - 1)) * (2 * stim.radius / (rows - 1))


def elliptical_weights(x, y, params):
    """(n, pixels) elliptical Gaussian, peak 1, for (n, 5) mu_x, mu_y, sigma_major, sigma_minor, theta."""
    P = np.atleast_2d(np.asarray(params, dtype=np.float64))
    col = lambda k: P[:, k][:, None]  # noqa: E731
    dx, dy = x[None, :] - col(0), y[None, :] - col(1)
    c, s = np.cos(col(4)), np.sin(col(4))
    u, v = dx * c + dy * s, -dx * s + dy * c
    return np.exp(-0.5 * ((u / col(2)) ** 2 + (v / col(3)) ** 2))


def volume_drive(params, stim: RefStimulus):
    """(n, T_hi) fraction of each Gaussian's volume on the stimulus, for (n, 3) mu_x, mu_y, sigma."""
    params = np.atleast_2d(np.asarray(params, dtype=np.float64))
    x, y = stim.pixel_coordinates()
    u = neural_drive(gaussian_weights(x, y, params[:, 0], params[:, 1], params[:, 2]), stim)
    return u * (pixel_area(stim) / (2 * np.pi * params[:, 2] ** 2))[:, None]


def dn_regressors(params, stim: RefStimulus):
    """The DN's two unit-amplitude BOLD regressors (n, T): u_a / (1 + C u_n) and C u_n / (1 + C u_n)."""
    params = np.atleast_2d(np.asarray(params, dtype=np.float64))
    u_a, u_n = volume_drive(params[:, [0, 1, 2]], stim), volume_drive(params[:, [0, 1, 3]], stim)
    Cu = params[:, 4:5] * u_n
    return tuple(sample_frames(convolve_causal(r, hrf_curve(stim)), stim) for r in (u_a / (1 + Cu), Cu / (1 + Cu)))


def predict(model, params, amplitudes, stim: RefStimulus):
    """(n, T) prediction (no baseline, no nuisance)."""
    amplitudes = np.atleast_2d(np.asarray(amplitudes, dtype=np.float64))
    if model == "dog":
        params = np.atleast_2d(np.asarray(params, dtype=np.float64))
        return (amplitudes[:, :1] * bold_signals(params[:, [0, 1, 2]], stim)
                - amplitudes[:, 1:2] * bold_signals(params[:, [0, 1, 3]], stim))
    if model == "css":
        params = np.atleast_2d(np.asarray(params, dtype=np.float64))
        return amplitudes[:, :1] * bold_signals(params[:, :3], stim, exponent=params[:, 3])
    if model == "elliptical_gaussian":
        x, y = stim.pixel_coordinates()
        neural = neural_drive(elliptical_weights(x, y, params), stim)
        return amplitudes[:, :1] * sample_frames(convolve_causal(neural, hrf_curve(stim)), stim)
    if model == "dn":
        r_a, r_n = dn_regressors(params, stim)
        return amplitudes[:, :1] * r_a - amplitudes[:, 1:2] * r_n
    return amplitudes[:, :1] * bold_signals(as_2d_params(model, params), stim)


# --------------------------------------------------------------------------------------------------
# Noise and data
# --------------------------------------------------------------------------------------------------

def ar1_noise(rng, n, T, rho):
    """(n, T) stationary AR(1) noise with unit variance."""
    e = np.empty((n, T))
    e[:, 0] = rng.standard_normal(n)
    w = rng.standard_normal((n, T)) * np.sqrt(1.0 - rho ** 2)
    for t in range(1, T):
        e[:, t] = rho * e[:, t - 1] + w[:, t]
    return e


@dataclass
class SimulatedData:
    model: str
    params: np.ndarray          # (n, d) true nonlinear parameters
    amplitudes: np.ndarray      # (n, k) true linear parameters after CNR scaling
    Y: np.ndarray               # (T, n) GEM orientation: one column per vertex
    clean: np.ndarray           # (T, n) noise-free signal part (prediction + baseline + drift)
    cnr: float
    noise: str
    seed: int


def simulate(model, params, amplitudes, stim: RefStimulus, *, cnr=np.inf, noise="white", rho=0.3,
             baseline=1000.0, drift_scale=0.0, nDCT=1, seed=0):
    """Simulate measured timecourses for ``params`` (n, d).

    CNR is the SD of the nuisance-projected prediction over the noise SD (noise SD is 1); the amplitudes
    are scaled to reach it. With ``cnr=inf`` the given amplitudes are kept and no noise is added. Drift is
    a random combination of the nuisance cosines, so a correct fit removes it exactly.
    """
    rng = np.random.default_rng(seed)
    params = np.atleast_2d(np.asarray(params, dtype=np.float64))
    amplitudes = np.atleast_2d(np.asarray(amplitudes, dtype=np.float64))
    if amplitudes.shape[0] == 1 and params.shape[0] > 1:
        amplitudes = np.repeat(amplitudes, params.shape[0], axis=0)
    n, T = params.shape[0], stim.num_frames
    Q = dct_basis(T, nDCT)

    pred = predict(model, params, amplitudes, stim)
    if np.isfinite(cnr):
        sd = np.sqrt(np.mean(project_out(pred, Q) ** 2, axis=1))
        scale = np.divide(cnr, sd, out=np.zeros_like(sd), where=sd > 0)
        pred = pred * scale[:, None]
        amplitudes = amplitudes * scale[:, None]

    drift = drift_scale * rng.standard_normal((n, Q.shape[1])) @ Q.T
    clean = pred + baseline + drift

    if not np.isfinite(cnr):
        eps = np.zeros((n, T))
    elif noise == "white":
        eps = rng.standard_normal((n, T))
    elif noise == "ar1":
        eps = ar1_noise(rng, n, T, rho)
    else:
        raise ValueError(noise)

    return SimulatedData(model=model, params=params, amplitudes=amplitudes, Y=(clean + eps).T,
                         clean=clean.T, cnr=float(cnr), noise=noise, seed=seed)


def best_linear_fit(params, y, stim: RefStimulus, nDCT=1):
    """Least-squares amplitude and R^2 of ``y`` (T,) for one parameter set (3,); R^2 as GEM reports it."""
    Q = dct_basis(stim.num_frames, nDCT)
    s = project_out(bold_signals(params, stim), Q)[0]
    yp = project_out(np.atleast_2d(y), Q)[0]
    beta = (s @ yp) / (s @ s)
    resid = yp - beta * s
    return beta, 1.0 - resid @ resid / (yp @ yp)


def unit_signals(params, stim: RefStimulus, nDCT=1):
    """GEM's s' (n, T) for (n, 3) Gaussian parameters, and ds'/d(x, y, sigma) (3, n, T): nuisance-projected,
    unit-norm signals and their analytic derivatives (the HRF is applied to the stimulus first, as in GEM)."""
    params = np.atleast_2d(np.asarray(params, dtype=np.float64))
    x, y = stim.pixel_coordinates()
    S = sample_frames(convolve_causal(stim.flat_frames(), hrf_curve(stim)), stim)
    Q = dct_basis(S.shape[1], nDCT)
    mx, my, s = (params[:, k][:, None] for k in range(3))
    dx, dy = x[None] - mx, y[None] - my
    w = np.exp(-(dx ** 2 + dy ** 2) / (2 * s ** 2))
    raw = project_out(w @ S, Q)
    norm = np.linalg.norm(raw, axis=1, keepdims=True)
    sp = raw / norm
    d = np.stack([project_out(g @ S, Q) for g in (w * dx / s ** 2, w * dy / s ** 2, w * (dx ** 2 + dy ** 2) / s ** 3)])
    return sp, d / norm[None] - sp[None] * np.sum(d * sp[None], axis=2, keepdims=True) / norm[None]

"""Independent NumPy reference for pRF forward models.

Nothing here imports `gem`. The conventions below are GEM's, re-implemented from their definitions, so
that a noise-free timecourse generated here is exactly representable by GEM's model of the same kind:

* Visual field: the stimulus array is (rows, cols, frames). Row ``r`` sits at
  ``y = linspace(-vf, vf, rows)[r]`` and column ``c`` at ``x = linspace(-vf, vf, cols)[c]``, with
  ``vf`` the stimulus radius in degrees (config ``stimulus/visual_field``). No flips.
* pRF weights are *not* area-normalised: an isotropic Gaussian has peak 1 (as GEM's CUDA kernel).
* HRF: SPM two-gamma sampled at ``arange(t_start, t_stop, TR)``, normalised to unit sum
  (config ``default_hrf``). Convolution is causal and truncated to the stimulus length.
* High temporal resolution: the signal is formed on the fine grid and sampled at
  ``linspace(0, T_hi, n_down, endpoint=False).astype(int) + round(mean(step) * slice_time_ref)``.
* Nuisance: ``2*nDCT + 1`` cosines ``cos(f * linspace(0, 2pi, T))`` for ``f = 0, 0.5, ..., nDCT``,
  orthonormalised by QR. GEM projects them out of model signals and data.

Models (parameter names follow prfmodel, see `.claude/prfmodel-integration-notes.md`):

=============  ==================================================  ==============================
model          nonlinear parameters                                linear parameters
=============  ==================================================  ==============================
gaussian_2d    mu_x, mu_y, sigma                                   amplitude
gaussian_1d    mu, sigma                                           amplitude
elliptical     mu_x, mu_y, sigma_major, sigma_minor, theta         amplitude
dog            mu_x, mu_y, sigma_center, sigma_surround            amplitude_center, amplitude_surround
css            mu_x, mu_y, sigma, n                                amplitude
dn             mu_x, mu_y, sigma_activation, sigma_normalization,  A, B
               C
=============  ==================================================  ==============================

* elliptical: ``theta`` is the angle of the major axis from +x towards +y, period pi.
* dog: neural = amplitude_center * u(sigma_center) - amplitude_surround * u(sigma_surround); a
  suppressive surround has a positive ``amplitude_surround``.
* css: neural = amplitude * max(u, 0) ** n (compression before the HRF).
* dn: the reduced divisive-normalisation form. With a=A*d, b=B*d, c=C*d it equals Aqil et al. (2021)
  ``(a u1 + b) / (c u2 + d) - b / d``; see `dn_reduced_from_abcd`.

where ``u(.) = sum over pixels of weight * stimulus`` is the neural drive of one Gaussian.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy import special


# --------------------------------------------------------------------------------------------------
# Model table
# --------------------------------------------------------------------------------------------------

MODELS = {
    "gaussian_2d": (("mu_x", "mu_y", "sigma"), ("amplitude",)),
    "gaussian_1d": (("mu", "sigma"), ("amplitude",)),
    "elliptical": (("mu_x", "mu_y", "sigma_major", "sigma_minor", "theta"), ("amplitude",)),
    "dog": (("mu_x", "mu_y", "sigma_center", "sigma_surround"), ("amplitude_center", "amplitude_surround")),
    "css": (("mu_x", "mu_y", "sigma", "n"), ("amplitude",)),
    "dn": (("mu_x", "mu_y", "sigma_activation", "sigma_normalization", "C"), ("A", "B")),
}

#: models whose prediction is linear in the stimulus (the HRF may be applied to the stimulus first)
STIMULUS_LINEAR = {"gaussian_2d", "gaussian_1d", "elliptical", "dog"}


def parameter_names(model):
    return MODELS[model][0]


def linear_names(model):
    return MODELS[model][1]


# --------------------------------------------------------------------------------------------------
# Stimulus and acquisition
# --------------------------------------------------------------------------------------------------

#: GEM's default HRF (analysis_config.xml, <default_hrf>)
DEFAULT_HRF = dict(t_start=0.0, t_stop=45.0, peak_delay=6.16, under_delay=12.0, peak_disp=0.85,
                   under_disp=0.82, peak_to_undershoot=2.15, normalize=True)


@dataclass
class RefStimulus:
    """A stimulus as GEM analyses it (already at analysis resolution).

    frames : (rows, cols, T) for 2-D models, or (N, T) for the 1-D model.
    radius : visual-field radius in degrees (2-D) -- or, for 1-D, ``axis`` gives the coordinates.
    """

    frames: np.ndarray
    TR: float
    radius: float = None
    axis: np.ndarray = None
    hrf: dict = field(default_factory=lambda: dict(DEFAULT_HRF))
    n_down: int = None
    slice_time_ref: float = None

    @property
    def is_1d(self):
        return self.frames.ndim == 2

    @property
    def num_frames_hi(self):
        return self.frames.shape[-1]

    @property
    def num_frames(self):
        return self.num_frames_hi if self.n_down is None else self.n_down

    def pixel_coordinates(self):
        """(x, y) per pixel, flattened in C order over (rows, cols). 1-D: (axis, None)."""
        if self.is_1d:
            return np.asarray(self.axis, dtype=np.float64), None
        rows, cols = self.frames.shape[:2]
        ys = np.linspace(-self.radius, self.radius, rows)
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
# Spatial weights and neural drives
# --------------------------------------------------------------------------------------------------

def gaussian_weights(x, y, mu_x, mu_y, sigma):
    """(n, pixels) isotropic Gaussian, peak 1. ``y``/``mu_y`` may be None (1-D)."""
    mu_x, sigma = np.atleast_1d(mu_x)[:, None], np.atleast_1d(sigma)[:, None]
    d2 = (x[None, :] - mu_x) ** 2
    if y is not None:
        d2 = d2 + (y[None, :] - np.atleast_1d(mu_y)[:, None]) ** 2
    return np.exp(-d2 / (2.0 * sigma ** 2))


def elliptical_weights(x, y, mu_x, mu_y, sigma_major, sigma_minor, theta):
    """(n, pixels) rotated Gaussian, peak 1; major axis at angle theta from +x."""
    col = lambda v: np.atleast_1d(v)[:, None]  # noqa: E731
    dx, dy = x[None, :] - col(mu_x), y[None, :] - col(mu_y)
    c, s = np.cos(col(theta)), np.sin(col(theta))
    along = dx * c + dy * s
    across = -dx * s + dy * c
    return np.exp(-(along ** 2 / (2.0 * col(sigma_major) ** 2) + across ** 2 / (2.0 * col(sigma_minor) ** 2)))


def neural_drive(weights, stim: RefStimulus):
    """(n, T_hi) = weights @ stimulus."""
    return weights @ stim.flat_frames()


# --------------------------------------------------------------------------------------------------
# Forward models
# --------------------------------------------------------------------------------------------------

def _columns(params, model):
    params = np.atleast_2d(np.asarray(params, dtype=np.float64))
    names = parameter_names(model)
    if params.shape[1] != len(names):
        raise ValueError(f"{model} needs {len(names)} parameters {names}, got {params.shape[1]}")
    return [params[:, i] for i in range(len(names))]


def neural_bases(model, params, stim: RefStimulus):
    """The k neural regressors (k, n, T_hi) whose amplitudes are the model's linear parameters."""
    x, y = stim.pixel_coordinates()
    cols = _columns(params, model)
    if model == "gaussian_2d":
        mx, my, s = cols
        return neural_drive(gaussian_weights(x, y, mx, my, s), stim)[None]
    if model == "gaussian_1d":
        mu, s = cols
        return neural_drive(gaussian_weights(x, None, mu, None, s), stim)[None]
    if model == "elliptical":
        return neural_drive(elliptical_weights(x, y, *cols), stim)[None]
    if model == "dog":
        mx, my, s_c, s_s = cols
        center = neural_drive(gaussian_weights(x, y, mx, my, s_c), stim)
        surround = neural_drive(gaussian_weights(x, y, mx, my, s_s), stim)
        return np.stack([center, -surround])
    if model == "css":
        mx, my, s, n = cols
        u = neural_drive(gaussian_weights(x, y, mx, my, s), stim)
        return (np.maximum(u, 0.0) ** n[:, None])[None]
    if model == "dn":
        mx, my, s1, s2, C = cols
        u1 = neural_drive(gaussian_weights(x, y, mx, my, s1), stim)
        u2 = neural_drive(gaussian_weights(x, y, mx, my, s2), stim)
        denom = 1.0 + C[:, None] * u2
        return np.stack([u1 / denom, -(C[:, None] * u2) / denom])
    raise KeyError(model)


def bold_bases(model, params, stim: RefStimulus):
    """The k regressors after HRF and sampling: (k, n, T)."""
    h = hrf_curve(stim)
    bases = neural_bases(model, params, stim)
    return np.stack([sample_frames(convolve_causal(b, h), stim) for b in bases])


def predict(model, params, amplitudes, stim: RefStimulus):
    """(n, T) prediction = sum_k amplitude_k * basis_k (no baseline, no nuisance)."""
    bases = bold_bases(model, params, stim)
    amplitudes = np.atleast_2d(np.asarray(amplitudes, dtype=np.float64))
    if amplitudes.shape[1] != bases.shape[0]:
        raise ValueError(f"{model} needs {bases.shape[0]} amplitudes {linear_names(model)}")
    return np.einsum("kn,knt->nt", amplitudes.T, bases)


def dn_reduced_from_abcd(a, b, c, d):
    """Map Aqil et al. (2021) (a, b, c, d) to the reduced (A, B, C)."""
    return a / d, b / d, c / d


def dn_abcd_prediction(u1, u2, a, b, c, d):
    """Aqil et al. (2021) DN neural response, for cross-checking the reduced form."""
    return (a * u1 + b) / (c * u2 + d) - b / d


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

    CNR is the SD of the nuisance-projected prediction over the noise SD (noise SD is 1). The given
    amplitudes fix the ratio between linear terms; all of them are scaled together to reach the CNR.
    With ``cnr=inf`` the prediction keeps the given amplitudes and no noise is added.
    Drift is a random combination of the nuisance cosines, so a correct fit removes it exactly.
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


# --------------------------------------------------------------------------------------------------
# Scores (for checks independent of GEM's own scoring)
# --------------------------------------------------------------------------------------------------

def best_linear_fit(model, params, y, stim: RefStimulus, nDCT=1):
    """Unconstrained least-squares amplitudes and R^2 of ``y`` (T,) given nonlinear ``params`` (d,).

    R^2 is the fraction of nuisance-projected variance explained, as GEM reports it.
    """
    Q = dct_basis(stim.num_frames, nDCT)
    X = bold_bases(model, np.atleast_2d(params), stim)[:, 0, :]          # (k, T)
    Xp = project_out(X, Q)
    yp = project_out(np.atleast_2d(y), Q)[0]
    beta, *_ = np.linalg.lstsq(Xp.T, yp, rcond=None)
    resid = yp - Xp.T @ beta
    return beta, 1.0 - resid @ resid / (yp @ yp)

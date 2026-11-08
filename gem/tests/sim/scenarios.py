"""Parameter sets and grids for the simulation harness.

A *grid spec* is a dict ``{parameter name: 1-D array}`` plus an optional validity predicate -- the
cartesian axis grid used by GEM's search (and by prfmodel's GridFitter). Truth parameters are drawn
relative to it:

* ``on_grid``: exactly on grid points (a correct grid search must return them exactly, noise-free);
* ``off_grid``: uniformly inside grid cells, away from the cell edges (tests the refine);
* ``hard_cases``: the regimes that break fits (sigma below/above the grid, centres at or past the
  aperture edge).

Everything is generated from a seed; nothing is stored.
"""
from dataclasses import dataclass

import numpy as np

from . import reference as ref


@dataclass
class GridSpec:
    axes: dict                      # name -> 1-D array, in the order of GEM's fitted parameters
    valid: object = None            # callable(points (n, d)) -> bool mask, or None
    to_params: object = None        # callable(points) -> the model's parameters, if GEM fits other coordinates

    def params(self, pts):
        return pts if self.to_params is None else self.to_params(pts)

    @property
    def names(self):
        return tuple(self.axes)

    def points(self):
        mesh = np.meshgrid(*self.axes.values(), indexing="ij")
        pts = np.stack([m.ravel() for m in mesh], axis=1)
        return pts if self.valid is None else pts[self.valid(pts)]

    def steps(self):
        """Per-axis step (mean spacing)."""
        return np.array([np.mean(np.diff(a)) if len(a) > 1 else np.nan for a in self.axes.values()])


def disc(radius, xy=(0, 1)):
    """Validity predicate x^2 + y^2 < radius^2 on the given columns (GEM's Gaussian rule)."""
    i, j = xy
    return lambda pts: pts[:, i] ** 2 + pts[:, j] ** 2 < radius ** 2


# --------------------------------------------------------------------------------------------------
# Default grids (small: they must run in seconds on the 3n2 stimulus, 101x101, radius 10)
# --------------------------------------------------------------------------------------------------

def gem_gaussian_grid(radius=13.5, n_xy=51, sigmas=np.linspace(0.5, 5.0, 8)):
    """Exactly GEM's 2-D Gaussian grid: linspace xy (square), linspace sigma, disc of the grid radius."""
    xy = np.linspace(-radius, radius, n_xy)
    return GridSpec({"mu_x": xy, "mu_y": xy.copy(), "sigma": np.asarray(sigmas, float)}, valid=disc(radius))


def default_grid(model, radius=13.5, n_xy=51):
    if model == "gaussian_2d":
        return gem_gaussian_grid(radius, n_xy)
    if model == "dog":
        xy = np.linspace(-radius, radius, n_xy)
        return GridSpec({"mu_x": xy, "mu_y": xy.copy(), "sigma_center": np.linspace(0.5, 5.0, 8),
                         "sigma_surround": np.geomspace(1.0, 16.0, 16)},
                        valid=lambda P: disc(radius)(P) & (P[:, 3] > P[:, 2]))
    if model == "css":
        xy = np.linspace(-radius, radius, n_xy)
        # GEM's CSS grid is in Kay's coordinates (gem.model.prf_css_model): sizes covering the measured 0.8-3 deg
        return GridSpec({"mu_x": xy, "mu_y": xy.copy(), "size": np.linspace(0.2, 3.0, 8),
                         "log_n": np.log(np.geomspace(0.05, 1.0, 8))}, valid=disc(radius), to_params=ref.css_from_size_log_n)
    if model == "dn":
        # GEM's DN grid (gem.model.prf_dn_model): log normalization gain; the normalization sigmas reach the measured
        # 5-25 deg (DN_* below)
        xy = np.linspace(-radius, radius, n_xy)
        return GridSpec({"mu_x": xy, "mu_y": xy.copy(), "sigma_activation": np.linspace(0.5, 5.0, 8),
                         "sigma_normalization": np.geomspace(2.0, 32.0, 9),
                         "log_normalization_gain": np.log(np.geomspace(5.0, 2000.0, 7))},
                        valid=lambda P: disc(radius)(P) & (P[:, 3] > P[:, 2]),
                        to_params=lambda K: np.c_[K[:, :4], np.exp(K[:, 4])])
    if model == "elliptical_gaussian":
        # GEM's elliptical grid (gem.model.prf_elliptical_model): size and ellipticity (e1, e2) up to aspect ratio 3
        xy, e = np.linspace(-radius, radius, n_xy), np.linspace(-np.log(3.0), np.log(3.0), 7)
        return GridSpec({"mu_x": xy, "mu_y": xy.copy(), "size": np.linspace(0.5, 5.0, 8), "ellipticity_1": e,
                         "ellipticity_2": e.copy()},
                        valid=lambda P: disc(radius)(P) & (P[:, 3] ** 2 + P[:, 4] ** 2 <= np.log(3.0) ** 2 * (1 + 1e-9)),
                        to_params=ref.elliptical_from_size_e)
    if model == "gaussian_1d":
        # GEM's 1-D grid: num_horizontal_prfs positions over +-radius, |mu| < radius; the 2-D sigmas
        return GridSpec({"mu": np.linspace(-radius, radius, n_xy), "sigma": np.linspace(0.5, 5.0, 8)},
                        valid=lambda P: np.abs(P[:, 0]) < radius)
    raise KeyError(model)


def inside(model, radius):
    """Predicate: pRF centre within ``radius`` (2-D: a disc, 1-D: an interval)."""
    return (lambda P: np.abs(P[:, 0]) < radius) if model == "gaussian_1d" else disc(radius)


# --------------------------------------------------------------------------------------------------
# Truth sets
# --------------------------------------------------------------------------------------------------

def _draw(grid: GridSpec, n, rng, within):
    """n distinct valid grid points (grid coordinates) whose model parameters satisfy ``within``."""
    pts = grid.points()
    if within is not None:
        pts = pts[within(grid.params(pts))]
    return pts[rng.choice(len(pts), size=min(n, len(pts)), replace=False)]


def on_grid(grid: GridSpec, n, rng, within=None):
    """n distinct valid grid points, as model parameters; ``within`` optionally restricts them (predicate on them)."""
    return grid.params(_draw(grid, n, rng, within))


def off_grid(grid: GridSpec, n, rng, within=None, margin=0.15):
    """n points uniform within grid cells, at least ``margin`` cell widths from the cell edges (model parameters)."""
    names = grid.names
    out = []
    while sum(len(o) for o in out) < n:
        base = _draw(grid, 4 * n, rng, within)
        frac = rng.uniform(margin, 1.0 - margin, size=base.shape)
        steps = []
        for name in names:
            a = grid.axes[name]
            steps.append(np.interp(base[:, names.index(name)], a[:-1], np.diff(a)) if len(a) > 1
                         else np.zeros(len(base)))
        cand = base + frac * np.stack(steps, axis=1)
        # stay inside the grid hull and the validity region
        lo = np.array([a.min() for a in grid.axes.values()])
        hi = np.array([a.max() for a in grid.axes.values()])
        ok = np.all((cand >= lo) & (cand <= hi), axis=1)
        if grid.valid is not None:
            ok &= grid.valid(cand)
        if within is not None:
            ok &= within(grid.params(cand))
        out.append(cand[ok])
    return grid.params(np.concatenate(out)[:n])


def hard_cases(model, stim_radius=10.0):
    """Named hand-picked truth sets for the regimes that break fits. Returns {name: (params, amplitudes)}."""
    r = stim_radius
    if model == "gaussian_1d":
        return {
            "small_sigma": (np.array([[2.0, 0.25], [-4.0, 0.35]]), [[1.0]]),
            "aperture_edge": (np.array([[r * 0.95, 1.0], [-r, 1.0], [r * 1.15, 1.0]]), [[1.0]]),
            "large_sigma": (np.array([[0.0, 8.0], [3.0, 6.0]]), [[1.0]]),
        }
    if model == "css":
        return {
            "linear": (np.array([[2.0, 1.0, 1.0, 1.0]]), [[1.0]]),                     # n = 1: a Gaussian
            "below_grid_exponent": (np.array([[2.0, 1.0, 0.25, 0.03]]), [[1.0]]),
            "aperture_edge": (np.array([[r * 0.85, 0.0, 0.5, 0.2], [0.0, -r * 0.9, 0.5, 0.2]]), [[1.0]]),
        }
    if model == "elliptical_gaussian":
        return {
            "round": (np.array([[2.0, 1.0, 1.5, 1.5, 0.0]]), [[1.0]]),                   # aspect ratio 1: theta undefined
            "elongated": (np.array([[2.0, 1.0, 2.0, 1.0, 0.3]]), [[1.0]]),               # aspect ratio 2
            "theta_wrap": (np.array([[2.0, 1.0, 2.0, 1.2, 0.98 * np.pi]]), [[1.0]]),     # theta near pi = near 0
            "aperture_edge": (np.array([[r * 0.85, 0.0, 1.5, 1.0, 1.0], [0.0, -r * 0.9, 1.5, 1.0, 2.0]]), [[1.0]]),
        }
    if model == "dn":
        a = [[DN_AMPLITUDE, DN_AMPLITUDE * DOG_SURROUND_AMPLITUDE[1] / 20.0]]          # surround ratio 0.08 at C = 20
        return {
            "weak_normalization": (np.array([[2.0, 1.0, 1.5, 9.0, 0.5]]), a),             # C u_n << 1: a DoG
            "strong_normalization": (np.array([[2.0, 1.0, 1.5, 9.0, 1500.0]]), a),        # C u_n ~ 100
            "aperture_edge": (np.array([[r * 0.85, 0.0, 1.0, 7.0, 50.0], [0.0, -r * 0.9, 1.5, 9.0, 50.0]]), a),
        }
    if model == "dog":
        a = [[1.0, DOG_SURROUND_AMPLITUDE[1]]]                                      # strongest measured surround
        return {
            "no_surround": (np.array([[2.0, 1.0, 1.2, 4.0]]), [[1.0, 0.0]]),
            "surround_close": (np.array([[2.0, 1.0, 1.5, 2.0]]), a),
            "huge_surround": (np.array([[2.0, 1.0, 1.2, 14.0]]), a),
            "aperture_edge": (np.array([[r * 0.85, 0.0, 1.0, 3.0], [0.0, -r * 0.9, 1.5, 4.0]]), a),
        }
    if model != "gaussian_2d":
        raise KeyError(model)
    edge = np.array([[r * 0.95, 0.0], [0.0, -r], [r * 0.75, r * 0.75], [r * 1.15, 0.0]])
    return {
        "small_sigma": (np.array([[2.0, 1.0, 0.25], [-4.0, 3.0, 0.35]]), [[1.0]]),
        "aperture_edge": (np.c_[edge, np.full(len(edge), 1.0)], [[1.0]]),
        "large_sigma": (np.array([[0.0, 0.0, 8.0], [3.0, -2.0, 6.0]]), [[1.0]]),
    }


# Measured DoG pRFs, Zuiderbaan, Harvey & Dumoulin 2012 (J Vis 12(3):10, Figs. 6-7: V1-V3 at 1.5-6 deg
# eccentricity), converted to this model (peak-1 Gaussians, as theirs): centre sigma 1.05-2.3 deg, surround peak
# amplitude 3-8% of the centre's; the surround sigma is >= ~12x the centre but not determined by their data, so it
# is capped at mrVista's largest grid ratio, 10 (rmDefineParameters.m: sigma2/sigma1 in 1 ... 3.16, 5, 10).
DOG_CENTER_SIGMA = (1.0, 2.5)
DOG_SIGMA_RATIO = (5.0, 10.0)
DOG_SURROUND_AMPLITUDE = (0.03, 0.08)


# Measured CSS pRFs, Kay, Winawer, Mezer & Wandell 2013 (J Neurophysiol 110:481, Fig. 7: V1-hV4): median exponent
# 0.32 (V1), 0.10 (V2), ~0.06 (V3, hV4); pRF size sigma / sqrt(n) at 5 deg eccentricity ~0.85 (V1) to ~3 deg (hV4).
CSS_EXPONENT = (0.05, 0.4)
CSS_SIGMA_SIZE = (0.8, 3.0)


# DN pRFs from the measured DoG and CSS values above through prfmodel's init_div_norm_from_dog_css (Aqil, Knapen &
# Dumoulin's DN, popylar-org/prfmodel): sigma_activation = DoG centre, sigma_normalization = DoG surround, a = c = 1,
# d = c * peak normalization drive * n / (1 - n), b = DoG surround amplitude ratio * d. In GEM's parameters
# (gem.model.prf_dn_model): C * peak u_n = (1 - n) / n for the CSS exponents, and amplitudes (A, B) = (C, ratio).
DN_COMPRESSION = tuple(sorted((1.0 - n) / n for n in CSS_EXPONENT))      # (1.5, 19): C times the peak drive
# The DN's drives are volume fractions (<= 1), so at amplitude 1 its noise-free signal has an SD of only 0.01-0.04. On
# the simulation baseline of 1000 stored as float32 (rounding step ~6e-5) that is a CNR of ~700-2000, and noise-free
# DN data missed R^2 = 1 by up to 1.6e-6 at the true parameters (GPU run 2026-11-07, reproduced with the reference and
# least squares). The amplitude is linear and profiled out, so it is scaled to give an SD of ~1-4 instead.
DN_AMPLITUDE = 100.0


def peak_normalization_drive(P, stim):
    """(n,) peak over time of the normalization Gaussian's volume drive (reference), for DN parameters P."""
    keys, inverse = np.unique(P[:, [0, 1, 3]], axis=0, return_inverse=True)
    return np.concatenate([ref.volume_drive(keys[i:i + 2000], stim).max(1) for i in range(0, len(keys), 2000)])[inverse.ravel()]


# Measured elliptical pRFs in early visual cortex: aspect ratios below ~2, possibly close to round (Lerma-Usabiaga,
# Winawer & Wandell 2021, J Neurosci 41:3410; ratios of ~1.5 cannot be told from a circle); orientation uniform.
ELLIPSE_ASPECT_RATIO = (1.0, 2.0)


def plausible(model, stim=None):
    """Predicate restricting truths to measured pRFs (None: no restriction); DN needs the stimulus (its drive)."""
    if model == "elliptical_gaussian":
        return lambda P: P[:, 2] / P[:, 3] <= ELLIPSE_ASPECT_RATIO[1]
    if model == "dn":
        (c0, c1), (r0, r1), (k0, k1) = DOG_CENTER_SIGMA, DOG_SIGMA_RATIO, DN_COMPRESSION

        def ok(P):
            out = (P[:, 2] >= c0) & (P[:, 2] <= c1) & (P[:, 3] >= r0 * P[:, 2]) & (P[:, 3] <= r1 * P[:, 2])
            if out.any():
                kappa = P[out, 4] * peak_normalization_drive(P[out], stim)
                out[out] = (kappa >= k0) & (kappa <= k1)
            return out
        return ok
    if model == "css":
        (n0, n1), (z0, z1) = CSS_EXPONENT, CSS_SIGMA_SIZE
        return lambda P: (P[:, 3] >= n0) & (P[:, 3] <= n1) & (P[:, 2] >= z0 * np.sqrt(P[:, 3])) & (P[:, 2] <= z1 * np.sqrt(P[:, 3]))
    if model != "dog":
        return None
    (c0, c1), (r0, r1) = DOG_CENTER_SIGMA, DOG_SIGMA_RATIO
    return lambda P: (P[:, 2] >= c0) & (P[:, 2] <= c1) & (P[:, 3] >= r0 * P[:, 2]) & (P[:, 3] <= r1 * P[:, 2])


def amplitudes(model, params, rng):
    """(n, k) truth amplitudes: 1 for a Gaussian; for the DoG centre 1 and a measured surround amplitude; for the DN
    activation 1 and baseline ratio / C (DN_* above)."""
    params = np.atleast_2d(params)
    if model == "dog":
        return np.c_[np.ones(len(params)), rng.uniform(*DOG_SURROUND_AMPLITUDE, len(params))]
    if model == "dn":                                   # (A, B) = (C, ratio), scaled to A = DN_AMPLITUDE
        return DN_AMPLITUDE * np.c_[np.ones(len(params)), rng.uniform(*DOG_SURROUND_AMPLITUDE, len(params)) / params[:, 4]]
    return np.ones((len(params), 1))


# --------------------------------------------------------------------------------------------------
# Stimuli
# --------------------------------------------------------------------------------------------------

def bar_stimulus_1d(size=101, n_frames=200, radius=10.0, bar_width=2.0, TR=1.0):
    """A 1-D stimulus (one row): a bar sweeping the axis four times, alternating direction, with blanks."""
    x = np.linspace(-radius, radius, size)
    frames = np.zeros((1, size, n_frames))
    sweep = n_frames // 5
    for k in range(4):
        centres = np.linspace(-radius, radius, sweep)[:: 1 if k % 2 == 0 else -1]
        for i, c in enumerate(centres):
            frames[0, np.abs(x - c) <= bar_width / 2, k * (sweep + sweep // 4) + i] = 1.0
    return ref.RefStimulus(frames=frames, TR=TR, radius=radius)


def bar_stimulus_2d(size=51, n_frames=120, radius=10.0, bar_width=2.5, TR=1.0):
    """A small synthetic 2-D bar stimulus (4 directions) inside a disc aperture, for CPU tests."""
    c = np.linspace(-radius, radius, size)
    yy, xx = np.meshgrid(c, c, indexing="ij")
    aperture = xx ** 2 + yy ** 2 <= radius ** 2
    frames = np.zeros((size, size, n_frames))
    per = n_frames // 4
    for k, ang in enumerate(np.arange(4) * np.pi / 4):
        proj = xx * np.cos(ang) + yy * np.sin(ang)
        for i, pos in enumerate(np.linspace(-radius, radius, per)):
            frames[:, :, k * per + i] = (np.abs(proj - pos) <= bar_width / 2) & aperture
    return ref.RefStimulus(frames=frames, TR=TR, radius=radius)

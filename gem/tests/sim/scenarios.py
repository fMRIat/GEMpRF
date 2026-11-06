"""Parameter sets and grids for the simulation harness.

A *grid spec* is a dict ``{parameter name: 1-D array}`` plus an optional validity predicate -- the
cartesian axis grid used by GEM's search (and by prfmodel's GridFitter). Truth parameters are drawn
relative to it:

* ``on_grid``: exactly on grid points (a correct grid search must return them exactly, noise-free);
* ``off_grid``: uniformly inside grid cells, away from the cell edges (tests the refine);
* ``hard_cases``: per model, the regimes that break fits (resolution floor, aperture edge,
  degenerate surround/exponent/normalisation, near-isotropic ellipses, theta wrap-around).

Everything is generated from a seed; nothing is stored.
"""
from dataclasses import dataclass

import numpy as np

from . import reference as ref


@dataclass
class GridSpec:
    axes: dict                      # name -> 1-D array, in the model's parameter order
    valid: object = None            # callable(points (n, d)) -> bool mask, or None
    periodic: tuple = ()            # names of periodic axes (period = full axis span + one step)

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
    xy = np.linspace(-radius, radius, n_xy)
    if model == "gaussian_2d":
        return gem_gaussian_grid(radius, n_xy)
    if model == "gaussian_1d":
        return GridSpec({"mu": np.linspace(-radius, radius, 49), "sigma": np.geomspace(0.25, 2 * radius, 30)})
    if model == "elliptical":
        thetas = np.arange(6) * np.pi / 6
        return GridSpec({"mu_x": xy, "mu_y": xy.copy(), "sigma_major": np.linspace(0.5, 5.0, 8),
                         "sigma_minor": np.linspace(0.5, 5.0, 8), "theta": thetas},
                        valid=lambda p: disc(radius)(p) & (p[:, 3] <= p[:, 2]), periodic=("theta",))
    if model == "dog":
        return GridSpec({"mu_x": xy, "mu_y": xy.copy(), "sigma_center": np.linspace(0.5, 5.0, 8),
                         "sigma_surround": np.geomspace(1.0, 20.0, 10)},
                        valid=lambda p: disc(radius)(p) & (p[:, 3] > 1.2 * p[:, 2]))
    if model == "css":
        return GridSpec({"mu_x": xy, "mu_y": xy.copy(), "sigma": np.linspace(0.5, 5.0, 8),
                         "n": np.array([0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0])}, valid=disc(radius))
    if model == "dn":
        return GridSpec({"mu_x": xy, "mu_y": xy.copy(), "sigma_activation": np.linspace(0.5, 5.0, 8),
                         "sigma_normalization": np.geomspace(1.0, 20.0, 8),
                         "C": np.geomspace(0.01, 10.0, 8)},
                        valid=lambda p: disc(radius)(p) & (p[:, 3] > p[:, 2]))
    raise KeyError(model)


# --------------------------------------------------------------------------------------------------
# Truth sets
# --------------------------------------------------------------------------------------------------

def on_grid(grid: GridSpec, n, rng, within=None):
    """n distinct valid grid points; ``within`` optionally restricts them (predicate on points)."""
    pts = grid.points()
    if within is not None:
        pts = pts[within(pts)]
    return pts[rng.choice(len(pts), size=min(n, len(pts)), replace=False)]


def off_grid(grid: GridSpec, n, rng, within=None, margin=0.15):
    """n points uniform within grid cells, at least ``margin`` cell widths from the cell edges."""
    names = grid.names
    out = []
    while sum(len(o) for o in out) < n:
        base = on_grid(grid, 4 * n, rng, within)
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
            ok &= within(cand)
        out.append(cand[ok])
    return np.concatenate(out)[:n]


def hard_cases(model, stim_radius=10.0):
    """Named hand-picked truth sets for the regimes that break fits. Returns {name: (params, amplitudes)}."""
    r = stim_radius
    cases = {}
    if model in ("gaussian_2d", "css", "dog", "dn", "elliptical"):
        edge = np.array([[r * 0.95, 0.0], [0.0, -r], [r * 0.75, r * 0.75], [r * 1.15, 0.0]])
    if model == "gaussian_2d":
        cases["small_sigma"] = (np.array([[2.0, 1.0, 0.25], [-4.0, 3.0, 0.35]]), [[1.0]])
        cases["aperture_edge"] = (np.c_[edge, np.full(len(edge), 1.0)], [[1.0]])
        cases["large_sigma"] = (np.array([[0.0, 0.0, 8.0], [3.0, -2.0, 6.0]]), [[1.0]])
    elif model == "gaussian_1d":
        cases["edge"] = (np.array([[r * 0.95, 1.0], [-r, 0.5]]), [[1.0]])
        cases["small_sigma"] = (np.array([[1.0, 0.3]]), [[1.0]])
    elif model == "elliptical":
        cases["near_isotropic"] = (np.array([[2.0, 1.0, 1.05, 1.0, 0.7], [-3.0, 2.0, 2.0, 1.9, 2.0]]), [[1.0]])
        cases["theta_wrap"] = (np.array([[1.0, -1.0, 3.0, 1.0, 0.05], [1.0, -1.0, 3.0, 1.0, np.pi - 0.05]]), [[1.0]])
        cases["strongly_elongated"] = (np.array([[0.0, 3.0, 4.0, 0.7, 1.0]]), [[1.0]])
    elif model == "dog":
        cases["surround_close"] = (np.array([[2.0, 1.0, 1.0, 1.3]]), [[1.0, 0.5]])
        cases["huge_surround"] = (np.array([[2.0, 1.0, 1.0, 18.0]]), [[1.0, 0.05]])
        cases["no_surround"] = (np.array([[2.0, 1.0, 1.0, 5.0]]), [[1.0, 0.0]])
        cases["positive_surround"] = (np.array([[2.0, 1.0, 1.0, 5.0]]), [[1.0, -0.2]])   # violates DoG sign
    elif model == "css":
        cases["n_one"] = (np.array([[2.0, 1.0, 1.0, 1.0]]), [[1.0]])
        cases["strong_compression"] = (np.array([[2.0, 1.0, 1.0, 0.1], [-3.0, 0.0, 2.5, 0.15]]), [[1.0]])
        cases["aperture_edge"] = (np.c_[edge, np.full(len(edge), 1.0), np.full(len(edge), 0.5)], [[1.0]])
    elif model == "dn":
        cases["C_small"] = (np.array([[2.0, 1.0, 1.0, 5.0, 0.001]]), [[1.0, 0.5]])
        cases["strong_norm"] = (np.array([[2.0, 1.0, 1.0, 5.0, 3.0]]), [[1.0, 0.5]])
        cases["no_B"] = (np.array([[2.0, 1.0, 1.0, 5.0, 0.5]]), [[1.0, 0.0]])
    return cases


def default_amplitudes(model):
    return {"dog": [1.0, 0.3], "dn": [1.0, 0.5]}.get(model, [1.0])


# --------------------------------------------------------------------------------------------------
# Stimuli
# --------------------------------------------------------------------------------------------------

def bar_stimulus_1d(n_points=101, n_frames=160, radius=10.0, bar_width=2.0, TR=1.0):
    """A 1-D sweeping bar (four sweeps, alternating direction, blanks in between) on [-radius, radius]."""
    axis = np.linspace(-radius, radius, n_points)
    frames = np.zeros((n_points, n_frames))
    sweep = n_frames // 5
    for k in range(4):
        centers = np.linspace(-radius, radius, sweep)[:: (1 if k % 2 == 0 else -1)]
        for i, c in enumerate(centers):
            frames[np.abs(axis - c) <= bar_width / 2, k * (sweep + sweep // 4) + i] = 1.0
    return ref.RefStimulus(frames=frames, TR=TR, axis=axis)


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

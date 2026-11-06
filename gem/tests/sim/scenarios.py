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
    axes: dict                      # name -> 1-D array, in the model's parameter order
    valid: object = None            # callable(points (n, d)) -> bool mask, or None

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
    if model == "gaussian_1d":
        # GEM's 1-D grid: num_horizontal_prfs positions over +-radius, |mu| < radius; the 2-D sigmas
        return GridSpec({"mu": np.linspace(-radius, radius, n_xy), "sigma": np.linspace(0.5, 5.0, 8)},
                        valid=lambda P: np.abs(P[:, 0]) < radius)
    raise KeyError(model)


def inside(model, radius):
    """Predicate: pRF centre within ``radius`` (2-D: a disc, 1-D: an interval)."""
    return disc(radius) if model == "gaussian_2d" else (lambda P: np.abs(P[:, 0]) < radius)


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
    if model == "gaussian_1d":
        return {
            "small_sigma": (np.array([[2.0, 0.25], [-4.0, 0.35]]), [[1.0]]),
            "aperture_edge": (np.array([[r * 0.95, 1.0], [-r, 1.0], [r * 1.15, 1.0]]), [[1.0]]),
            "large_sigma": (np.array([[0.0, 8.0], [3.0, 6.0]]), [[1.0]]),
        }
    if model != "gaussian_2d":
        raise KeyError(model)
    edge = np.array([[r * 0.95, 0.0], [0.0, -r], [r * 0.75, r * 0.75], [r * 1.15, 0.0]])
    return {
        "small_sigma": (np.array([[2.0, 1.0, 0.25], [-4.0, 3.0, 0.35]]), [[1.0]]),
        "aperture_edge": (np.c_[edge, np.full(len(edge), 1.0)], [[1.0]]),
        "large_sigma": (np.array([[0.0, 0.0, 8.0], [3.0, -2.0, 6.0]]), [[1.0]]),
    }


def default_amplitudes(model):
    return [1.0]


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

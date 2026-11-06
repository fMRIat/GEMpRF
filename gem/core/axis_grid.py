"""Cartesian parameter grid with a validity mask, and the neighbour stencils of the fine fit.

The grid is the cartesian product of 1-D axes (any spacing: linear, log, metric), flattened in C order
over the axes in parameter order -- the same order GEM uses for its (x, y, sigma) grid (xy row index
times the extra-axis count plus the extra-axis index) and the same convention as prfmodel's
``GridFitter(parameter_values=dict)``. Points can be invalid (e.g. GEM's disc ``x^2 + y^2 < r^2``); the
search runs over the valid points only, in flat order, so a *compact* index (position among the valid
points) and a *full* index (position in the full product) both exist and are mapped here.

Neighbours are found by index arithmetic (axis index +-1), only for the points that need them (the
winners of a batch), so nothing is precomputed per grid point.

Stencils
--------
``cube``: every combination of -1/0/+1 over all axes (3^d points, GEM's current d = 3 neighbourhood).
``star``: the full 3 x 3 block over the first two axes (the pRF centre), plus +-1 along each further
axis alone: 9 + 2 (d - 2) points. Grows linearly in d and still determines the full quadratic
(rank checked for d = 2..8).
"""
from dataclasses import dataclass, field
from itertools import product

import numpy as np


@dataclass
class AxisGrid:
    axes: dict                                  # name -> 1-D increasing array, in parameter order
    valid: np.ndarray = None                    # bool over the full grid (C order), or None = all valid
    periodic: dict = field(default_factory=dict)  # name -> period, for axes that wrap (e.g. theta: pi)

    def __post_init__(self):
        self.axes = {k: np.asarray(v, dtype=np.float64) for k, v in self.axes.items()}
        for k, v in self.axes.items():
            if v.ndim != 1 or (len(v) > 1 and np.any(np.diff(v) <= 0)):
                raise ValueError(f"axis {k!r} must be 1-D and strictly increasing")
        if self.valid is not None:
            self.valid = np.asarray(self.valid, dtype=bool).reshape(-1)
            if self.valid.size != self.size:
                raise ValueError("validity mask does not match the grid size")
        valid = self.valid if self.valid is not None else np.ones(self.size, dtype=bool)
        self._compact_to_full = np.flatnonzero(valid)
        self._full_to_compact = np.full(self.size, -1, dtype=np.int64)
        self._full_to_compact[self._compact_to_full] = np.arange(len(self._compact_to_full))

    # ---- construction -------------------------------------------------------------------------
    @classmethod
    def from_predicate(cls, axes, predicate=None, periodic=None):
        """Grid whose validity is ``predicate(points (N, d)) -> bool`` over the full product."""
        grid = cls(axes, periodic=periodic or {})
        if predicate is not None:
            grid = cls(axes, valid=predicate(grid.full_points()), periodic=periodic or {})
        return grid

    # ---- shape --------------------------------------------------------------------------------
    @property
    def names(self):
        return tuple(self.axes)

    @property
    def d(self):
        return len(self.axes)

    @property
    def shape(self):
        return tuple(len(v) for v in self.axes.values())

    @property
    def size(self):
        return int(np.prod(self.shape))

    @property
    def num_valid(self):
        return len(self._compact_to_full)

    def steps(self):
        return np.array([np.mean(np.diff(v)) if len(v) > 1 else np.nan for v in self.axes.values()])

    # ---- indices ------------------------------------------------------------------------------
    def multi_index(self, full_flat):
        return np.stack(np.unravel_index(np.asarray(full_flat), self.shape), axis=-1)

    def flat_index(self, multi):
        multi = np.asarray(multi)
        return np.ravel_multi_index(tuple(multi[..., k] for k in range(self.d)), self.shape)

    def to_full(self, compact):
        return self._compact_to_full[np.asarray(compact)]

    def to_compact(self, full):
        """Compact index, or -1 where the full index is -1 or the point is invalid."""
        full = np.asarray(full)
        out = np.full(full.shape, -1, dtype=np.int64)
        ok = full >= 0
        out[ok] = self._full_to_compact[full[ok]]
        return out

    # ---- coordinates --------------------------------------------------------------------------
    def coordinates(self, multi):
        multi = np.asarray(multi)
        return np.stack([self.axes[n][multi[..., k]] for k, n in enumerate(self.names)], axis=-1)

    def full_points(self):
        mesh = np.meshgrid(*self.axes.values(), indexing="ij")
        return np.stack([m.ravel() for m in mesh], axis=1)

    def points(self, compact=None):
        """Coordinates of valid points (all, or the given compact indices)."""
        full = self._compact_to_full if compact is None else self.to_full(compact)
        return self.coordinates(self.multi_index(full))

    # ---- stencils -----------------------------------------------------------------------------
    def stencil_offsets(self, kind="cube"):
        """(n_stencil, d) integer index offsets; the centre (all zeros) is first."""
        d = self.d
        if kind == "cube" or d <= 2:
            offs = [o for o in product((-1, 0, 1), repeat=d)]
        elif kind == "star":
            offs = [(a, b) + (0,) * (d - 2) for a, b in product((-1, 0, 1), repeat=2)]
            for k in range(2, d):
                for s in (-1, 1):
                    o = [0] * d
                    o[k] = s
                    offs.append(tuple(o))
        else:
            raise ValueError(kind)
        offs = np.array(sorted(offs, key=lambda o: (any(o), o)), dtype=np.int64)
        return offs

    def neighbours(self, compact_winners, kind="cube"):
        """Stencil around each winner.

        Returns
        -------
        compact : (B, n) compact indices of the neighbours, -1 where outside the grid or invalid
        offsets : (B, n, d) neighbour coordinates minus winner coordinates (periodic axes wrapped)
        points  : (B, n, d) neighbour coordinates (wrapped into range on periodic axes)
        """
        winners_multi = self.multi_index(self.to_full(np.asarray(compact_winners)))     # (B, d)
        offs = self.stencil_offsets(kind)                                               # (n, d)
        multi = winners_multi[:, None, :] + offs[None, :, :]                            # (B, n, d)
        inside = np.ones(multi.shape[:2], dtype=bool)
        wrapped = multi.copy()
        for k, name in enumerate(self.names):
            size = self.shape[k]
            if name in self.periodic:
                wrapped[..., k] %= size
            else:
                inside &= (multi[..., k] >= 0) & (multi[..., k] < size)
        safe = np.where(inside[..., None], wrapped, 0)
        full = np.where(inside, self.flat_index(safe), -1)
        compact = self.to_compact(full)

        points = self.coordinates(safe)
        centre = self.coordinates(winners_multi)[:, None, :]
        offsets = points - centre
        for k, name in enumerate(self.names):
            if name in self.periodic:
                p = self.periodic[name]
                offsets[..., k] = (offsets[..., k] + p / 2) % p - p / 2
                points[..., k] = centre[..., k] + offsets[..., k]   # unwrapped next to the winner
        return compact, offsets, points

"""GEM's staged search: a Gaussian grid search first, then the model's grid only near each vertex's Gaussian winner.

A model with several parameters beyond x, y, sigma has a grid of (positions x sizes x its other axes), too large to
hold on a GPU for real-data grids (the elliptical model: ~27M points on cons01's grid, DN: more). The staged search
keeps GEM's exhaustive Gaussian search over the full grid (positions x the model's sizes, signals precomputed) and then
scores, per vertex, only the model's grid points within +-``window`` grid steps of its Gaussian winner in x, y and size,
with every value of the model's other axes (PRFSpace.window_columns). A DoG seed for DN (as prfmodel initialises DN)
was tried and dropped: the DoG's poorly determined surround narrowed DN's normalization sigma and lost accuracy inside
the stimulus, with no gain at its edge (`.claude/multiparam-models-findings.md` section 16). Those candidates' signals are synthesized per
batch, each unique one once (gem.fitting.derivatives.OnDemandSignals). The best candidate is the grid winner; the fine
fit, fallback and R^2 are the model's own fit's (one- or two-amplitude), unchanged.

prfpy and analyzePRF stage extended models the same way. It is an approximation: a window that is too small can miss
the region the full search would have found (config: staged_search/@window_steps; a window covering the whole grid
reproduces the full search).
"""
import numpy as np
import cupy as cp


class StagedFit:
    on_gpu = False                       # winners and grid points on the host

    def __init__(self, inner, seed_fit, prf_space, window):
        self.inner, self.seed, self.space, self.window = inner, seed_fit, prf_space, int(window)
        self.num_signals = seed_fit.num_signals                      # the batch's largest matrix: the Gaussian search
        self.neighbour_vectors, self.not_better, self.r2 = inner.neighbour_vectors, inner.not_better, inner.r2

    def candidates(self, seed_winners):
        """(V, m) model grid columns within the window around each seed winner (-1 padded)."""
        seed_full = self.seed.space.validated_full_indices[np.asarray(seed_winners)]
        xy_rows, size_idx = np.divmod(seed_full, len(self.seed.space.extra_dimensions[0]))
        columns = self.space.window_columns(xy_rows, size_idx, self.window)
        # The Gaussian grid is not cut by stimulus coverage or by the model's validity, so a seed can land where the
        # model has no valid point within the window (GPU 2026-11-08: CSS and DN, windows 1-2): widen it for those.
        window, empty = self.window, ~(columns >= 0).any(axis=1)
        while empty.any():
            window *= 2
            wider = self.space.window_columns(xy_rows[empty], size_idx[empty], window)
            width = max(columns.shape[1], wider.shape[1])
            columns = np.pad(columns, ((0, 0), (0, width - columns.shape[1])), constant_values=-1)
            columns[empty] = np.pad(wider, ((0, 0), (0, width - wider.shape[1])), constant_values=-1)
            if window > 2 * max(len(self.space.points_xy), *(len(d) for d in self.space.extra_dimensions)):
                break
            empty = ~(columns >= 0).any(axis=1)
        return columns

    def grid_search(self, Y):
        """Winning model grid point (V,) on the host, and (None, its score) as the fit's state."""
        seed_winners, seed_state = self.seed.grid_search(Y)
        del seed_state                                                # the Gaussian error matrix: not needed further
        columns = self.candidates(cp.asnumpy(seed_winners))
        if not (columns >= 0).any(axis=1).all():
            raise ValueError("staged search: a vertex has no valid model grid point in its window; widen window_steps")
        scores = self.inner.candidate_scores(Y, columns)
        best = cp.argmax(scores, axis=1)
        winners = columns[np.arange(len(columns)), cp.asnumpy(best)]
        first_valid = columns[np.arange(len(columns)), np.argmax(columns >= 0, axis=1)]
        winners = np.where(winners >= 0, winners, first_valid)       # every candidate degenerate (-inf): any valid one
        return winners, (None, scores[cp.arange(len(columns)), best])

    def grid_points(self, winners):
        return self.space.multi_dim_points_cpu[winners]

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

from gem.utils.gem_gpu_manager import GemGpuManager as ggm


class StagedFit:
    on_gpu = False                       # winners and grid points on the host

    def __init__(self, inner, seed_fit, prf_space, window):
        self.inner, self.seed, self.space, self.window = inner, seed_fit, prf_space, int(window)
        # device memory per vertex of a batch: the seed's and the model's fine fit, and the candidate window's arrays
        # (columns, scores, the two-amplitude terms: ~8 values per candidate)
        extra = prf_space.extra_dimensions
        window = (2 * self.window + 1) ** (prf_space.num_spatial_dimensions + 1) * int(np.prod([len(d) for d in extra[1:]]))
        self.bytes_per_vertex = max(seed_fit.bytes_per_vertex, inner.bytes_per_vertex) + 8 * 8 * window
        self.neighbour_vectors, self.not_better, self.r2 = inner.neighbour_vectors, inner.not_better, inner.r2
        self._seeds, self._next = None, 0                           # Gaussian winners in batch order (vertex_order)

    def vertex_order(self, Y_cpu, batch_size):
        """Order to batch the vertices in: by their Gaussian winner, so that a batch holds vertices with overlapping
        windows and synthesizes far fewer distinct candidates (coimbra24 2026-11-08, in file order: ~19 min per file
        for CSS). Runs the Gaussian search for all vertices once and keeps the winners for grid_search."""
        seeds = []
        for start in range(0, Y_cpu.shape[1], batch_size):
            Y = ggm.get_instance().execute_cupy_func_on_default(cp.asarray, cupy_func_args=(Y_cpu[:, start:start + batch_size],))
            winners, state = self.seed.grid_search(Y)
            seeds.append(cp.asnumpy(winners))
            del state, Y
        seeds = np.concatenate(seeds)
        order = np.argsort(self.seed.space.validated_full_indices[seeds], kind="stable")
        self._seeds, self._next = seeds[order], 0
        return order

    def candidates(self, seed_winners, xp=np):
        """(V, m) model grid columns within the window around each seed winner (-1 padded), on the host or (``xp``
        CuPy) on the current GPU."""
        seed_full = self.seed.space.validated_full_indices[np.asarray(seed_winners)]
        xy_rows, size_idx = np.divmod(seed_full, len(self.seed.space.extra_dimensions[0]))
        columns = self.space.window_columns(xy_rows, size_idx, self.window, xp=xp)
        # The Gaussian grid is not cut by stimulus coverage or by the model's validity, so a seed can land where the
        # model has no valid point within the window (GPU 2026-11-08: CSS and DN, windows 1-2): widen it for those.
        host = cp.asnumpy if xp is cp else np.asarray
        window, empty = self.window, host(~(columns >= 0).any(axis=1))
        while empty.any():
            window *= 2
            wider = self.space.window_columns(xy_rows[empty], size_idx[empty], window, xp=xp)
            width = max(columns.shape[1], wider.shape[1])
            columns = xp.pad(columns, ((0, 0), (0, width - columns.shape[1])), constant_values=-1)
            columns[xp.asarray(empty)] = xp.pad(wider, ((0, 0), (0, width - wider.shape[1])), constant_values=-1)
            if window > 2 * max(len(self.space.points_xy), *(len(d) for d in self.space.extra_dimensions)):
                break
            empty = host(~(columns >= 0).any(axis=1))
        return columns

    def grid_search(self, Y):
        """Winning model grid point (V,) on the host, and (None, its score) as the fit's state."""
        if self._seeds is not None and self._next + Y.shape[1] <= len(self._seeds):   # winners from vertex_order
            seed_winners = self._seeds[self._next:self._next + Y.shape[1]]
            self._next += Y.shape[1]
        else:
            seed_winners, seed_state = self.seed.grid_search(Y)
            del seed_state                                            # the Gaussian error matrix: not needed further
        with cp.cuda.Device(ggm.get_instance().default_gpu_id):
            columns = self.candidates(cp.asnumpy(seed_winners), xp=cp)
            if not bool((columns >= 0).any(axis=1).all()):
                raise ValueError("staged search: a vertex has no valid model grid point in its window; widen window_steps")
            scores = self.inner.candidate_scores(Y, columns)
            rows, best = cp.arange(len(columns)), cp.argmax(scores, axis=1)
            winners = columns[rows, best]
            first_valid = columns[rows, cp.argmax(columns >= 0, axis=1)]
            winners = cp.where(winners >= 0, winners, first_valid)   # every candidate degenerate (-inf): any valid one
            # float32 cached signals: the winner's score again in float64, which the fallback test compares the refined
            # fit's with (until 2026-11-10 it compared with the float32-rounded one: DN)
            score = scores[rows, best] if self.inner.signals_exact else self.inner.winner_scores(Y, winners)
            return cp.asnumpy(winners), (None, score)

    def grid_points(self, winners):
        return self.space.multi_dim_points_cpu[winners]

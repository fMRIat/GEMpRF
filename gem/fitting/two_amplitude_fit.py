"""Fit for models with two linear amplitudes (DoG), built from the signals of the model's signal models.

Each grid point of the model is a pair of regressor signals: columns of the signal batches of its signal models
(PRFModel.signal_models, concatenated in order). For the DoG these are the centre and the surround Gaussian of a
Gaussian basis, so no DoG signal is synthesized for the grid search or the fine fit: the scores come from the
projections y . s' of the two regressors and their correlation (gem.core.two_amplitudes, with the model's sign
rule for the second amplitude). Only the refined estimates are synthesized, one signal per regressor.

The model declares its regressors: ``regressor_columns`` (signal columns of each grid point's two regressors),
``regressor_derivatives`` (which derivative of the signal models each parameter is, per regressor; None where the
parameter does not move it) and ``regressor_points`` (the signal model and points of each regressor at given
parameters).

The grid search (precomputed signals) runs per block of grid points without a (V, N) matrix
(gem.fitting.grid_search.two_amplitude_search). Without precomputed signals (``S_batches`` None, staged search:
gem.fitting.staged_fit) the projections, correlations and regressor signals come from ``source`` (synthesized or cached
for the requested grid points only). The search's state is (None, winner score) either way.
"""
import numpy as np
import cupy as cp

from gem.core import two_amplitudes
from gem.core._xp import array_namespace
from gem.fitting.grid_search import (BLOCK_BYTES, PairPlan, batch_fetcher, dots, on_default_gpu, refine_bytes_per_vertex,
                                     search_precision, two_amplitude_search)
from gem.fitting.hpc_grid_fit import GridFit
from gem.signals.signal_synthesizer import SignalSynthesizer
from gem.utils.gem_gpu_manager import GemGpuManager as ggm


def pair_terms(s_1, s_2, ds_1, ds_2, xp=None):
    """r = s'_1 . s'_2 and its derivatives (..., d).

    s_1, s_2 (..., T): the two regressors; ds_1, ds_2: per parameter the derivative of that regressor (..., T), or
    None where the parameter does not move it.
    """
    xp = xp or array_namespace(s_1, s_2)
    dot = lambda a, b: xp.sum(a * b, axis=-1)                                      # noqa: E731
    terms = []
    for a, b in zip(ds_1, ds_2):
        if a is not None and b is not None:
            terms.append(dot(a, s_2) + dot(s_1, b))
        else:
            terms.append(dot(a, s_2) if a is not None else dot(s_1, b))
    return dot(s_1, s_2), xp.stack(terms, axis=-1)


def neighbour_vectors(p_1, p_2, r, dp_1, dp_2, dr, second_sign, xp=None):
    """[e, de/dtheta] (..., d + 1) for the fine fit from the projections p_1, p_2 (...), their derivatives
    dp_1, dp_2 (..., d), the correlation r (...) and dr (..., d) (pair_terms)."""
    xp = xp or array_namespace(p_1, p_2, r)
    e, _, _, de = two_amplitudes.score(p_1, p_2, r, dp_1, dp_2, dr, second_sign=second_sign, xp=xp)
    return xp.concatenate([e[..., None], de], axis=-1)


def per_parameter(terms, layout, zero):
    """Arrange derivative terms (..., n_signal_derivatives) per model parameter (..., d) by ``layout``."""
    return cp.stack([terms[..., k] if k is not None else zero for k in layout], axis=-1)


class _Batches:
    """Precomputed signal batches as a signal source (``signals(cols)``); ``exact``, the float64 source: itself, or
    ``exact`` if the batches are float32 (config grid_search/@precision)."""

    def __init__(self, batches, exact=None):
        self.signals, _ = batch_fetcher(batches)
        self.exact = self if batches[0].dtype == np.float64 else exact


class TwoAmplitudeFit:
    CHUNK = 1 << 16
    on_gpu = False                       # winners, fine fit and estimates on the host

    def __init__(self, prf_space, prf_model, segments, S_batches, derivatives, runs, cfg, source=None):
        """``runs``: gem.signals.runs.Runs (a concatenated block: several, the signals and the data stacked, one pair of
        amplitudes for all runs in the search and the fine fit)."""
        self.space, self.model, self.S, self.derivatives = prf_space, prf_model, S_batches, derivatives
        self.source = _Batches(S_batches, source) if S_batches is not None else source
        self.signals_exact, self.precision = self.source.exact is self.source, search_precision(cfg)
        self.signal_models = [model for model, _ in segments]
        self.runs, self.cfg = runs, cfg
        self.num_signals = len(prf_space.multi_dim_points_cpu)
        self.bytes_per_vertex = refine_bytes_per_vertex(prf_space, runs.T)
        self.cols = prf_model.regressor_columns(prf_space, [space for _, space in segments])
        self.layout = prf_model.regressor_derivatives
        self.r, self._plan = None, None
        # r of every grid point where its signals are at hand: precomputed (exact) or cached in host memory (the staged
        # candidates' r, from the cached signals as before); synthesized on demand, r is formed per batch instead
        if S_batches is not None or getattr(source, "host", None) is not None:
            with cp.cuda.Device(ggm.get_instance().default_gpu_id):
                c1, c2 = self.cols
                self.r = cp.concatenate([cp.sum(self.source.signals(c1[i:i + self.CHUNK]) * self.source.signals(c2[i:i + self.CHUNK]), axis=0)
                                         for i in range(0, len(c1), self.CHUNK)])

    def grid_search(self, Y):
        """Winning grid point (V,) on the host, and (None, its score)."""
        width = max(1, BLOCK_BYTES // (8 * Y.shape[1]))
        if self._plan is None or self._plan[0] > width:               # a plan for wider blocks would exceed the budget
            self._plan = (width, PairPlan(*self.cols, self.r, width))
        winners, best = two_amplitude_search(Y, self.source.signals, self._plan[1], self.model.second_sign, dtype=self.precision)
        if not (self.signals_exact and self.precision == np.float64):   # the fallback test compares with this score
            best = self.winner_scores(Y, winners)
        return cp.asnumpy(winners), (None, best)

    def _exact_r(self):
        """r of every grid point if it is exact (from float64 precomputed signals), else None (formed where needed)."""
        return self.r if self.S is not None and self.signals_exact else None

    def winner_scores(self, Y, winners):
        """Score (V,) at the grid points ``winners`` (V,), in float64."""
        p_1, p_2, r = self._pair_terms_at(Y, cp.asarray(winners)[:, None], self.source.exact, self._exact_r())
        e = two_amplitudes.score(p_1, p_2, r, second_sign=self.model.second_sign, xp=cp)[0][:, 0]
        return cp.where(cp.isfinite(e), e, -cp.inf)

    def grid_points(self, winners):
        return self.space.multi_dim_points_cpu[winners]

    def _signals(self, cols):
        return self.source.exact.signals(cols)

    def _pair_terms_at(self, Y, columns, source, r_all=None):
        """p_1, p_2 (y . s' of each regressor) and r = s'_1 . s'_2 at the per-vertex grid columns ``columns`` (V, n),
        each unique grid point's signals fetched once from ``source``; r from ``r_all`` (every grid point) if given
        (invalid columns: p = -inf, r = 0). ``columns`` on the host or the GPU."""
        units, r_parts = [], []

        def fetch(u):                                                  # u: unique grid points, ascending over calls
            S1, S2 = source.signals(self.cols[0][u]), source.signals(self.cols[1][u])
            if r_all is None:
                units.append(u)
                r_parts.append(cp.sum(S1 * S2, axis=0))
            return [S1, S2]

        p = GridFit._fold_positive_infinity(dots(Y, fetch, columns))
        with cp.cuda.Device(ggm.get_instance().default_gpu_id):
            columns = cp.asarray(columns)
            valid = columns >= 0
            at = cp.where(valid, columns, 0)
            if r_all is None:                                          # invalid entries: any in-range index, masked below
                units_gpu = cp.asarray(np.concatenate(units))
                r_all, at = cp.concatenate(r_parts), cp.minimum(cp.searchsorted(units_gpu, at), len(units_gpu) - 1)
            r = r_all[at]
            p, r = cp.where(valid, p, -cp.inf), cp.where(valid, r, 0.0)
        return p[0], p[1], r

    def candidate_scores(self, Y, columns):
        """Score (V, n) at the per-vertex grid columns ``columns`` (-1 -> -inf), from the on-demand source."""
        p_1, p_2, r = self._pair_terms_at(Y, columns, self.source, self.r)
        e = two_amplitudes.score(p_1, p_2, r, second_sign=self.model.second_sign, xp=cp)[0]
        return cp.where((cp.asarray(columns) >= 0) & cp.isfinite(e), e, -cp.inf)

    def neighbour_vectors(self, Y, state, columns):
        """[e, de/dtheta] (V, n, d + 1) at the grid points ``columns`` (V, n; -1 = no neighbour); [e] (V, n, 1)
        for a model without derivatives."""
        p_1, p_2, r_at = self._pair_terms_at(Y, np.where(columns >= 0, columns, -1), self.source.exact, self._exact_r())
        p = [p_1, p_2]
        if self.derivatives is None:
            e = two_amplitudes.score(p[0], p[1], r_at, second_sign=self.model.second_sign, xp=cp)[0]
            return e[..., None]
        valid = columns >= 0
        sig = [c[np.where(valid, columns, 0)] for c in self.cols]                     # (V, n) signal columns
        zero = cp.zeros_like(p[0])
        dp = [per_parameter(cp.moveaxis(self.derivatives.neighbour_terms(Y, np.where(valid, s, -1)), 0, -1), lay, zero)
              for s, lay in zip(sig, self.layout)]
        pairs, inverse = np.unique(np.stack([sig[0][valid], sig[1][valid]]), axis=1, return_inverse=True)
        dr_u = []
        for i in range(0, pairs.shape[1], self.CHUNK // 8):
            u1, u2 = pairs[0, i:i + self.CHUNK // 8], pairs[1, i:i + self.CHUNK // 8]
            d1, d2 = ([d.T for d in self.derivatives.signals(u)] for u in (u1, u2))
            ds = [[d[k] if k is not None else None for k in lay] for d, lay in zip((d1, d2), self.layout)]
            _, dr = pair_terms(self._signals(u1).T, self._signals(u2).T, *ds, xp=cp)
            dr_u.append(dr)
        num_params = len(self.layout[0])
        dr = cp.zeros(columns.shape + (num_params,))                   # r itself: r_at, at every neighbour
        flat = cp.asarray(np.flatnonzero(valid))
        dr.reshape(-1, num_params)[flat] = cp.concatenate(dr_u)[cp.asarray(inverse.ravel())]
        return neighbour_vectors(p[0], p[1], r_at, dp[0], dp[1], dr, self.model.second_sign, xp=cp)

    def not_better(self, Y, state, winners, refined):
        """(V,) host bool: refined estimates whose score is not above the grid winner's (NaN counts as not better)."""
        e_new = self.score_at(Y, refined)
        return cp.asnumpy(~(e_new >= state[1]))

    def r2(self, Y, params):
        """R^2 (V, 1) = e^2 / |O y|^2 (e^2 is the energy of the best fit, as (y . s')^2 for one amplitude), and the
        second / first amplitude ratio as the model's ``amplitude_ratio_output``.

        The ratio is in data units of the unnormalized regressors (for the DoG: peak-1 Gaussians, negative for a
        suppressive surround, 0 where the first regressor alone fits best). A concatenated block: per run with its own
        amplitudes, sum_r e_r^2 / sum_r |O_r y_r|^2 (as the one-amplitude concatenated R^2), and the ratio of the runs'
        summed amplitudes."""
        regressors = [self._unit_signals(self.signal_models[k], points) for k, points in self.model.regressor_points(params)]
        explained = energy = a_1 = a_2 = 0.0
        for r, (Y_r, O) in enumerate(zip(self.runs.split(Y), self.runs.Os)):
            (s_1, n_1), (s_2, n_2) = regressors[0][r], regressors[1][r]
            e, b_1, b_2, _ = two_amplitudes.score(cp.sum(Y_r * s_1, 0), cp.sum(Y_r * s_2, 0), cp.sum(s_1 * s_2, 0),
                                                  second_sign=self.model.second_sign, xp=cp)
            explained, energy = explained + e ** 2, energy + cp.sum((O @ Y_r) ** 2, axis=0)
            a_1, a_2 = a_1 + b_1 / n_1, a_2 + b_2 / n_2
        return cp.asnumpy(explained / energy)[:, None], {self.model.amplitude_ratio_output: cp.asnumpy(a_2 / a_1)}

    def score_at(self, Y, params):
        """Score (V,) of estimates ``params`` (V, d, host): of the stacked unit regressors for a concatenated block (one
        pair of amplitudes for all runs, as the grid search and the fine fit)."""
        regressors = [self._unit_signals(self.signal_models[k], points) for k, points in self.model.regressor_points(params)]
        scale = 1.0 / np.sqrt(len(self.runs))
        p_1 = p_2 = r_12 = 0.0
        for r, Y_r in enumerate(self.runs.split(Y)):
            (s_1, _), (s_2, _) = regressors[0][r], regressors[1][r]
            p_1, p_2, r_12 = p_1 + cp.sum(Y_r * s_1, 0), p_2 + cp.sum(Y_r * s_2, 0), r_12 + cp.sum(s_1 * s_2, 0)
        if len(self.runs) > 1:
            p_1, p_2, r_12 = p_1 * scale, p_2 * scale, r_12 * scale ** 2
        return two_amplitudes.score(p_1, p_2, r_12, second_sign=self.model.second_sign, xp=cp)[0]

    def _unit_signals(self, model, points):
        """Per run: the regressor at ``points`` orthonormalized with the run's O (T_r, V), and its norm before."""
        out = []
        for stimulus, O in zip(self.runs.stimuli, self.runs.Os):
            batches = SignalSynthesizer.compute_signals_batches(np.ascontiguousarray(points), None, model, stimulus, None, cfg=self.cfg)
            with cp.cuda.Device(ggm.get_instance().default_gpu_id):
                raw = O @ cp.concatenate([on_default_gpu(b) for b in batches], axis=0).T
                norm = cp.sqrt(cp.sum(raw ** 2, axis=0))
                out.append((raw / norm, norm))
        return out

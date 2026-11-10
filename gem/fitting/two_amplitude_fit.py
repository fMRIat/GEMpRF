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

Without precomputed signals (``S_batches`` None, staged search: gem.fitting.staged_fit) the projections, correlations
and regressor signals come from ``source`` (synthesized for the requested grid points only), and the search's state is
(None, winner score).
"""
import numpy as np
import cupy as cp

from gem.core import two_amplitudes
from gem.core._xp import array_namespace
from gem.fitting.derivatives import scores_at, take_columns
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


class TwoAmplitudeFit:
    CHUNK = 1 << 16
    on_gpu = False                       # winners, fine fit and estimates on the host

    def __init__(self, prf_space, prf_model, segments, S_batches, derivatives, O_gpu, stimulus, cfg, source=None):
        self.space, self.model, self.S, self.derivatives, self.source = prf_space, prf_model, S_batches, derivatives, source
        self.signal_models = [model for model, _ in segments]
        self.O, self.stimulus, self.cfg = O_gpu, stimulus, cfg
        self.num_signals = int(sum(b.shape[1] for b in S_batches)) if S_batches is not None else len(prf_space.multi_dim_points_cpu)
        self.cols = prf_model.regressor_columns(prf_space, [space for _, space in segments])
        self.layout = prf_model.regressor_derivatives
        if S_batches is None:
            return
        with cp.cuda.Device(ggm.get_instance().default_gpu_id):
            self.cols_gpu = [cp.asarray(c) for c in self.cols]
            c1, c2 = self.cols
            self.r = cp.concatenate([cp.sum(take_columns(self.S, c1[i:i + self.CHUNK]) * take_columns(self.S, c2[i:i + self.CHUNK]), axis=0)
                                     for i in range(0, len(c1), self.CHUNK)])

    def grid_search(self, Y):
        """Winning grid point (V,) on the host, and (score matrix P (V, num_signals), winner score e_grid (V,)).

        Scored in chunks of grid points sized so that each (V, chunk) temporary stays ~128 MB."""
        P = GridFit.compute_error_matrix(Y, self.S)
        chunk = max(1024, (1 << 24) // max(1, P.shape[0]))
        winners, e_grid = two_amplitudes.grid_search(P, *self.cols_gpu, self.r, second_sign=self.model.second_sign,
                                                     chunk=chunk, xp=cp)
        return cp.asnumpy(winners), (P, e_grid)

    def grid_points(self, winners):
        return self.space.multi_dim_points_cpu[winners]

    def _signals(self, cols):
        return take_columns(self.S, cols) if self.S is not None else self.source.exact.signals(cols)

    def _pair_terms_at(self, Y, columns, source, chunk=1 << 15):
        """p_1, p_2 (y . s' of each regressor) and r = s'_1 . s'_2 at the per-vertex grid columns ``columns`` (V, n),
        from the on-demand source (each unique grid point synthesized once; invalid columns: p = -inf, r = 0)."""
        valid = columns >= 0
        unique, inverse = np.unique(columns[valid], return_inverse=True)
        rows, inverse = np.nonzero(valid)[0], inverse.ravel()
        flat = cp.asarray(np.flatnonzero(valid))
        p = [cp.full(columns.shape, -cp.inf) for _ in range(2)]
        r = cp.zeros(columns.shape)
        for start in range(0, len(unique), chunk):
            sel = np.flatnonzero((inverse >= start) & (inverse < start + chunk))
            if sel.size == 0:
                continue
            S1, S2 = (source.signals(c[unique[start:start + chunk]]) for c in self.cols)
            at, sub = cp.asarray(rows[sel]), cp.asarray(inverse[sel] - start)
            for k, S in enumerate((S1, S2)):
                p[k].ravel()[flat[cp.asarray(sel)]] = GridFit._fold_positive_infinity(Y.T @ S)[at, sub]
            r.ravel()[flat[cp.asarray(sel)]] = cp.sum(S1 * S2, axis=0)[sub]
        return p[0], p[1], r

    def candidate_scores(self, Y, columns):
        """Score (V, n) at the per-vertex grid columns ``columns`` (-1 -> -inf), from the on-demand source."""
        p_1, p_2, r = self._pair_terms_at(Y, np.asarray(columns), self.source)
        e = two_amplitudes.score(p_1, p_2, r, second_sign=self.model.second_sign, xp=cp)[0]
        return cp.where(cp.asarray(np.asarray(columns) >= 0) & cp.isfinite(e), e, -cp.inf)

    def neighbour_vectors(self, Y, state, columns):
        """[e, de/dtheta] (V, n, d + 1) at the grid points ``columns`` (V, n; -1 = no neighbour); [e] (V, n, 1)
        for a model without derivatives."""
        P, _ = state
        valid = columns >= 0
        c0 = np.where(valid, columns, 0)
        sig = [c[c0] for c in self.cols]                                               # (V, n) signal columns
        if P is not None:
            rows = cp.arange(P.shape[0])[:, None]
            p = [P[rows, cp.asarray(s)] for s in sig]
            r_at = self.r[cp.asarray(c0)] if self.derivatives is None else None
        else:
            p_1, p_2, r_at = self._pair_terms_at(Y, np.where(valid, columns, -1), self.source.exact)
            p = [p_1, p_2]
        if self.derivatives is None:
            e = two_amplitudes.score(p[0], p[1], r_at, second_sign=self.model.second_sign, xp=cp)[0]
            return e[..., None]
        zero = cp.zeros_like(p[0])
        dp = [per_parameter(cp.moveaxis(self.derivatives.neighbour_terms(Y, np.where(valid, s, -1)), 0, -1), lay, zero)
              for s, lay in zip(sig, self.layout)]
        pairs, inverse = np.unique(np.stack([sig[0][valid], sig[1][valid]]), axis=1, return_inverse=True)
        r_u, dr_u = [], []
        for i in range(0, pairs.shape[1], self.CHUNK // 8):
            u1, u2 = pairs[0, i:i + self.CHUNK // 8], pairs[1, i:i + self.CHUNK // 8]
            d1, d2 = ([d.T for d in self.derivatives.signals(u)] for u in (u1, u2))
            ds = [[d[k] if k is not None else None for k in lay] for d, lay in zip((d1, d2), self.layout)]
            r, dr = pair_terms(self._signals(u1).T, self._signals(u2).T, *ds, xp=cp)
            r_u.append(r)
            dr_u.append(dr)
        num_params = len(self.layout[0])
        r = cp.zeros(columns.shape)
        dr = cp.zeros(columns.shape + (num_params,))
        flat = cp.asarray(np.flatnonzero(valid))
        r.ravel()[flat] = cp.concatenate(r_u)[cp.asarray(inverse.ravel())]
        dr.reshape(-1, num_params)[flat] = cp.concatenate(dr_u)[cp.asarray(inverse.ravel())]
        return neighbour_vectors(p[0], p[1], r, dp[0], dp[1], dr, self.model.second_sign, xp=cp)

    def not_better(self, Y, state, winners, refined):
        """(V,) host bool: refined estimates whose score is not above the grid winner's (NaN counts as not better)."""
        e_new, _ = self.score_at(Y, refined)
        return cp.asnumpy(~(e_new >= state[1]))

    def r2(self, Y, params):
        """R^2 (V, 1) = e^2 / |O y|^2 (e^2 is the energy of the best fit, as (y . s')^2 for one amplitude), and the
        second / first amplitude ratio as the model's ``amplitude_ratio_output``."""
        e, ratio = self.score_at(Y, params)
        r2 = cp.asnumpy(e ** 2 / cp.sum((self.O @ Y) ** 2, axis=0))[:, None]
        return r2, {self.model.amplitude_ratio_output: cp.asnumpy(ratio)}

    def score_at(self, Y, params):
        """Score (V,) and second / first amplitude ratio (V,) of estimates ``params`` (V, d, host).

        The ratio is in data units of the unnormalized regressors (for the DoG: peak-1 Gaussians, negative for a
        suppressive surround, 0 where the first regressor alone fits best).
        """
        (s_1, n_1), (s_2, n_2) = (self._unit_signals(self.signal_models[k], points) for k, points in self.model.regressor_points(params))
        e, b_1, b_2, _ = two_amplitudes.score(cp.sum(Y * s_1, 0), cp.sum(Y * s_2, 0), cp.sum(s_1 * s_2, 0),
                                              second_sign=self.model.second_sign, xp=cp)
        return e, (b_2 / n_2) / (b_1 / n_1)

    def _unit_signals(self, model, points):
        batches = SignalSynthesizer.compute_signals_batches(np.ascontiguousarray(points), None, model, self.stimulus, None, cfg=self.cfg)
        with cp.cuda.Device(ggm.get_instance().default_gpu_id):
            raw = self.O @ cp.concatenate([cp.array(b) for b in batches], axis=0).T
            norm = cp.sqrt(cp.sum(raw ** 2, axis=0))
            return raw / norm, norm

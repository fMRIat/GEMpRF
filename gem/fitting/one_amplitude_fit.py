"""Fit for models with one linear amplitude (Gaussian, 1-D Gaussian, CSS): the score is y . s' over the model grid.

Grid search (gem.fitting.grid_search: best per vertex, no (V, N) score matrix), the score and its gradient at the
winner's neighbours, the refined score and R^2. The winners and the fine fit run on the GPU or on the host
(refine_fitting/@refinefit_on_gpu).

Without precomputed signals (``S_batches`` None: the staged search, gem.fitting.staged_fit, or signals in host memory)
the scores come from ``source``. The search's state is (None, winner score) either way, the winner's score in float64
(recomputed where the search's was not: float32 signals or products).
"""
import numpy as np
import cupy as cp

from gem.analysis.prf_r2_variance_explain import R2
from gem.fitting.grid_search import batch_fetcher, dots, one_amplitude_search, refine_bytes_per_vertex, search_precision
from gem.fitting.hpc_grid_fit import GridFit
from gem.signals.signal_synthesizer import SignalSynthesizer


def model_signals_cpu(params, prf_model, stimulus, cfg):
    """(V, T) unnormalized model signals of ``params`` on the host."""
    batches = SignalSynthesizer.compute_signals_batches(prf_multi_dim_points_cpu=cp.asnumpy(params), points_indices_mask=None,
                                                        prf_model=prf_model, stimulus=stimulus, derivative_wrt=None, cfg=cfg)
    parts = []
    for batch in batches:                                     # the batches can sit on different GPUs
        with cp.cuda.Device(batch.device.id):
            parts.append(cp.asnumpy(batch))
    return np.concatenate(parts, axis=0)


def concatenated_r2(runs, Y, params, model, cfg):
    """R^2 (V,) of a concatenated block (``runs``, ``Y`` stacked): per run with its own amplitude, summed, 1 -
    sum_r num_r / sum_r den_r (GEM's concatenated R^2, prf_r2_variance_explain's terms). NaN estimates give -1 and a
    model signal that is zero in every run -2, as in an individual run; a run where it is zero (the pRF off that run's
    stimulus) explains none of that run's data."""
    num = den = 0.0
    zero_everywhere = True
    for Y_r, O, stimulus in zip(runs.split(Y), runs.Os, runs.stimuli):
        S_cpu = model_signals_cpu(params, model, stimulus, cfg)
        n, d = R2.get_r2_numerator_denominator_terms(Y_r, O, params, S_cpu)
        zero = cp.asarray(np.all(S_cpu == 0, axis=1))
        energy = cp.sum((O @ Y_r) ** 2, axis=0)
        num, den = num + cp.where(zero, energy, n), den + cp.where(zero, energy, d)
        zero_everywhere = zero_everywhere & zero
    nan = cp.asarray(np.isnan(cp.asnumpy(params)).all(axis=1))
    return cp.where(nan, -1.0, cp.where(zero_everywhere, -2.0, 1 - num / den))


class OneAmplitudeFit:
    def __init__(self, prf_space, prf_model, S_batches, derivatives, runs, cfg, source=None):
        """Signals for the grid search: ``S_batches`` (on the GPUs, float64 or float32) or ``source.signals`` (host
        memory or synthesized); for the scores the fine fit reads (``fetch``), float64 ones: the batches if they are
        float64, else ``source.exact``. ``runs``: gem.signals.runs.Runs (a concatenated block: several, the signals
        and the data stacked)."""
        self.space, self.model, self.S, self.derivatives, self.source = prf_space, prf_model, S_batches, derivatives, source
        self.runs, self.cfg = runs, cfg
        self.on_gpu = bool((cfg.is_refinefit_on_gpu & cfg.refine_fitting_enabled) | (not cfg.refine_fitting_enabled))
        if S_batches is not None:
            self.search, self.num_signals = batch_fetcher(S_batches)
            self.signals_exact = S_batches[0].dtype == np.float64
            self.fetch = self.search if self.signals_exact else source.exact.signals
        else:
            self.search, self.num_signals = source.signals, len(prf_space.multi_dim_points_cpu)
            self.signals_exact, self.fetch = source.exact is source, source.exact.signals
        self.precision = search_precision(cfg)
        self.bytes_per_vertex = refine_bytes_per_vertex(prf_space, runs.T)

    def winner_scores(self, Y, winners):
        """y . s' (V,) at the grid columns ``winners`` (V,), in float64."""
        return self.scores_at(Y, self.fetch, cp.asarray(winners)[:, None])[:, 0]

    def scores_at(self, Y, signals, columns):
        """y . s' (V, n) at the per-vertex grid columns ``columns`` (host or GPU) from ``signals(cols)`` (-1 and
        degenerate: -inf)."""
        e = GridFit._fold_positive_infinity(dots(Y, lambda c: [signals(c)], columns)[0])
        return cp.where(cp.asarray(columns) >= 0, e, -cp.inf)

    def candidate_scores(self, Y, columns):
        """y . s' (V, n) at the per-vertex grid columns ``columns`` (-1 -> -inf), from the on-demand source."""
        return self.scores_at(Y, self.source.signals, columns)

    def grid_search(self, Y):
        """Winning grid point (V,) and (None, its score); the scores at the neighbours are computed later
        (neighbour_vectors)."""
        winners, best = one_amplitude_search(Y, self.search, self.num_signals, self.precision)
        if not (self.signals_exact and self.precision == np.float64):   # the fallback test compares with this score
            best = self.winner_scores(Y, winners)
        return (winners if self.on_gpu else cp.asnumpy(winners)), (None, best)

    def grid_points(self, winners):
        return (self.space.multi_dim_points_cpu, self.space.multi_dim_points_gpu)[self.on_gpu][winners]

    def neighbour_vectors(self, Y, state, columns):
        """[e, de/dtheta] (V, n, d + 1) at the neighbour columns; [e] (V, n, 1) for a model without derivatives."""
        e_neighbour = self.scores_at(Y, self.fetch, columns)
        de_neighbour = None if self.derivatives is None else self.derivatives.neighbour_terms(Y, columns)
        return GridFit.build_refine_input_vectors(e_neighbour, de_neighbour, self.on_gpu)

    def not_better(self, Y, state, winners, refined):
        """(V,) host bool: refined estimates whose y . s' is below the grid winner's (NaN: not counted)."""
        e, staged_e = state
        S_prime = self.runs.orthonormalized(cp.asnumpy(refined), self.model, self.cfg)[0]
        # only the matched pair y_i . s'_i is needed, not the full (V, V) product
        refined_e = cp.asnumpy(GridFit.compute_matched_error_terms(Y, S_prime))
        coarse_e = cp.asnumpy(e[cp.arange(e.shape[0]), cp.asarray(winners)] if e is not None else staged_e)
        diff = refined_e - coarse_e
        return (~np.isnan(diff)) & (diff < 0)

    def r2(self, Y, params):
        """R^2 (V, 1) of the final estimates; no extra outputs. A concatenated block: concatenated_r2."""
        if len(self.runs) > 1:
            return cp.asnumpy(concatenated_r2(self.runs, Y, params, self.model, self.cfg)).reshape(-1, 1), {}
        S_cpu = model_signals_cpu(params, self.model, self.runs.stimuli[0], self.cfg)
        return R2.get_r2_num_den_method_with_epsilon_as_yTs(Y, self.runs.Os[0], params, S_cpu).reshape(-1, 1), {}

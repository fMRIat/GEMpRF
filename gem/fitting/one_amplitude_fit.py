"""Fit for models with one linear amplitude (Gaussian, 1-D Gaussian, CSS): the score is y . s' over the model grid.

Grid search, the score and its gradient at the winner's neighbours, the refined score and R^2, as GEM computes
them (gem.fitting.hpc_grid_fit). The winners and the fine fit run on the GPU or on the host
(refine_fitting/@refinefit_on_gpu).

Without precomputed signals (``S_batches`` None, staged search: gem.fitting.staged_fit) the scores come from ``source``
(signals synthesized for the requested grid points only), and the search's state is (None, winner score).
"""
import numpy as np
import cupy as cp

from gem.analysis.prf_r2_variance_explain import R2
from gem.fitting.derivatives import scores_at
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


class OneAmplitudeFit:
    def __init__(self, prf_space, prf_model, S_batches, derivatives, O_gpu, stimulus, cfg, source=None):
        self.space, self.model, self.S, self.derivatives, self.source = prf_space, prf_model, S_batches, derivatives, source
        self.O, self.stimulus, self.cfg = O_gpu, stimulus, cfg
        self.on_gpu = bool((cfg.is_refinefit_on_gpu & cfg.refine_fitting_enabled) | (not cfg.refine_fitting_enabled))
        self.num_signals = int(sum(b.shape[1] for b in S_batches)) if S_batches is not None else len(prf_space.multi_dim_points_cpu)

    def candidate_scores(self, Y, columns):
        """y . s' (V, n) at the per-vertex grid columns ``columns`` (-1 -> -inf), from the on-demand source."""
        return scores_at(Y, self.source.signals, columns)

    def grid_search(self, Y):
        """Winning grid point (V,) and the error matrix (V, num_signals) with the winners. The derivative terms are
        computed later, at the winners' neighbourhoods only (neighbour_vectors)."""
        winners, e = GridFit.get_error_terms(isResultOnGPU=self.on_gpu, Y_signals_gpu=Y, S_prime_cm_batches_gpu=self.S)
        return winners, (e, winners)

    def grid_points(self, winners):
        return (self.space.multi_dim_points_cpu, self.space.multi_dim_points_gpu)[self.on_gpu][winners]

    def neighbour_vectors(self, Y, state, columns):
        """[e, de/dtheta] (V, n, d + 1) at the neighbour columns; [e] (V, n, 1) for a model without derivatives."""
        e_neighbour = (GridFit.gather_neighbour_terms(state[0], columns) if state[0] is not None
                       else scores_at(Y, self.source.exact.signals, columns))
        de_neighbour = None if self.derivatives is None else self.derivatives.neighbour_terms(Y, columns)
        return GridFit.build_refine_input_vectors(e_neighbour, de_neighbour, self.on_gpu)

    def not_better(self, Y, state, winners, refined):
        """(V,) host bool: refined estimates whose y . s' is below the grid winner's (NaN: not counted)."""
        e, staged_e = state
        S = SignalSynthesizer.compute_signals_batches(prf_multi_dim_points_cpu=cp.asnumpy(refined), points_indices_mask=None,
                                                      prf_model=self.model, stimulus=self.stimulus, derivative_wrt=None, cfg=self.cfg)
        S_prime, _ = SignalSynthesizer.orthonormalize_modelled_signals(O_gpu=self.O, model_signals_rm_batches=S, dS_dtheta_rm_batches_list=[])
        # only the matched pair y_i . s'_i is needed, not the full (V, V) product
        refined_e = cp.asnumpy(GridFit.compute_matched_error_terms(Y, S_prime))
        coarse_e = cp.asnumpy(e[cp.arange(e.shape[0]), cp.asarray(winners)] if e is not None else staged_e)
        diff = refined_e - coarse_e
        return (~np.isnan(diff)) & (diff < 0)

    def r2(self, Y, params):
        """R^2 (V, 1) of the final estimates; no extra outputs."""
        S_cpu = model_signals_cpu(params, self.model, self.stimulus, self.cfg)
        return R2.get_r2_num_den_method_with_epsilon_as_yTs(Y, self.O, params, S_cpu).reshape(-1, 1), {}

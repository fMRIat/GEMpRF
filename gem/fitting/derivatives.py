"""Derivative signals for the fine fit: computed for the whole grid at setup, or per batch where they are read.

The fine fit reads the derivatives of the orthonormalized signals s' only at each vertex's winner neighbourhood
(gem.fitting.hpc_refine_fit). Both sources have the same two methods:

* ``neighbour_terms(Y, columns)`` -- (d, V, n) on the default GPU: y_v . ds'/dtheta_k at the signal columns
  ``columns`` (V, n; -1 = no neighbour, gives 0);
* ``signals(cols)`` -- d arrays (T, len(cols)) on the default GPU: ds'/dtheta_k at the signal columns ``cols``.

``PrecomputedDerivatives`` is GEM's original way (the whole grid at setup, resident on the GPUs);
``OnDemandDerivatives`` synthesizes them per batch for the requested columns only (config
refine_fitting/@derivatives="on_demand"), which needs no derivative memory at setup.
"""
import numpy as np
import cupy as cp

from gem.fitting.hpc_grid_fit import GridFit
from gem.signals.signal_synthesizer import SignalSynthesizer
from gem.utils.gem_gpu_manager import GemGpuManager as ggm


def take_columns(batches, cols):
    """Columns ``cols`` (host ints) of column-major signal batches, as one (T, len(cols)) array on the default GPU."""
    cols = np.asarray(cols)
    starts = np.cumsum([0] + [b.shape[1] for b in batches])
    with cp.cuda.Device(ggm.get_instance().default_gpu_id):
        out = cp.empty((batches[0].shape[0], len(cols)), dtype=cp.float64)
        batch = np.searchsorted(starts, cols, side="right") - 1
        for b in np.unique(batch):
            sel = np.flatnonzero(batch == b)
            with cp.cuda.Device(batches[b].device.id):
                part = batches[b][:, cp.asarray(cols[sel] - starts[b])]
            out[:, cp.asarray(sel)] = cp.array(part)          # cp.array copies across devices
    return out


class PrecomputedDerivatives:
    def __init__(self, dS_batches_list):
        self.batches = dS_batches_list                        # per parameter: column-major batches over the grid

    def neighbour_terms(self, Y, columns):
        return GridFit.accumulate_derivative_neighbour_terms(Y, self.batches, columns)

    def signals(self, cols):
        return [take_columns(b, cols) for b in self.batches]


class OnDemandDerivatives:
    def __init__(self, segments, O_gpu, stimulus, cfg):
        """``segments``: the fit's signal models [(model, space)]; the signal columns run over them in order."""
        self.segments, self.O, self.stimulus, self.cfg = segments, O_gpu, stimulus, cfg
        self.starts = np.cumsum([0] + [len(space.multi_dim_points_cpu) for _, space in segments])

    def signals(self, cols):
        cols = np.asarray(cols)
        segment = np.searchsorted(self.starts, cols, side="right") - 1
        out = None
        for k in np.unique(segment):
            sel = np.flatnonzero(segment == k)
            model, space = self.segments[k]
            points = np.ascontiguousarray(space.multi_dim_points_cpu[cols[sel] - self.starts[k]])
            synth = lambda wrt: SignalSynthesizer.compute_signals_batches(points, None, model, self.stimulus, wrt, cfg=self.cfg)  # noqa: E731
            dS = [synth(wrt) for wrt in range(model.num_dimensions)]
            _, dS_prime = SignalSynthesizer.orthonormalize_modelled_signals(self.O, synth(None), dS, release_inputs=True)
            part = [take_columns(b, np.arange(len(sel))) for b in dS_prime]
            with cp.cuda.Device(ggm.get_instance().default_gpu_id):
                if out is None:
                    out = [cp.empty((p.shape[0], len(cols)), dtype=cp.float64) for p in part]
                for o, p in zip(out, part):
                    o[:, cp.asarray(sel)] = p
        return out

    def neighbour_terms(self, Y, columns):
        columns = np.asarray(columns)
        valid = columns >= 0
        unique, inverse = np.unique(columns[valid], return_inverse=True)
        with cp.cuda.Device(ggm.get_instance().default_gpu_id):
            if unique.size == 0:
                return cp.zeros((self.segments[0][0].num_dimensions,) + columns.shape, dtype=cp.float64)
            dS = self.signals(unique)
            out = cp.zeros((len(dS),) + columns.shape, dtype=cp.float64)
            rows = cp.asarray(np.nonzero(valid)[0])
            at = cp.asarray(inverse.ravel())
            for k, d in enumerate(dS):
                terms = Y.T @ d                                        # (V, len(unique))
                out[k][cp.asarray(valid)] = terms[rows, at]
        return out

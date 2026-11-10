"""Derivative signals for the fine fit: computed for the whole grid at setup, or per batch where they are read.

The fine fit reads the derivatives of the orthonormalized signals s' only at each vertex's winner neighbourhood
(gem.fitting.hpc_refine_fit). Both sources have the same two methods:

* ``neighbour_terms(Y, columns)`` -- (d, V, n) on the default GPU: y_v . ds'/dtheta_k at the signal columns
  ``columns`` (V, n; -1 = no neighbour, gives 0);
* ``signals(cols)`` -- d arrays (T, len(cols)) on the default GPU: ds'/dtheta_k at the signal columns ``cols``.

``PrecomputedDerivatives`` is GEM's original way (the whole grid at setup, resident on the GPUs);
``OnDemandDerivatives`` synthesizes them per batch for the requested columns only (config
refine_fitting/@derivatives="on_demand"), which needs no derivative memory at setup.

``OnDemandSignals`` does the same for the signals s' themselves (staged search, gem.fitting.staged_fit), and
``scores_at`` evaluates y_v . s' at per-vertex columns from it.
"""
import numpy as np
import cupy as cp

from gem.fitting.hpc_grid_fit import GridFit
from gem.signals.signal_synthesizer import SignalSynthesizer
from gem.utils.gem_gpu_manager import GemGpuManager as ggm
from gem.utils.hpc_cupy_utils import HpcUtils as gpu_utils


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


class _OnDemand:
    def __init__(self, segments, O_gpu, stimulus, cfg):
        """``segments``: the fit's signal models [(model, space)]; the signal columns run over them in order."""
        self.segments, self.O, self.stimulus, self.cfg = segments, O_gpu, stimulus, cfg
        self.starts = np.cumsum([0] + [len(space.multi_dim_points_cpu) for _, space in segments])

    def _synthesize(self, cols, derivatives):
        """[s'] or [ds'/dtheta_k] at the signal columns ``cols``, each (T, len(cols)) on the default GPU."""
        cols = np.asarray(cols)
        segment = np.searchsorted(self.starts, cols, side="right") - 1
        # The synthesis sizes its chunks from the free memory, which counts the pool's free blocks; inside a batch those
        # are fragments of matrices just released (staged search: the Gaussian score matrix), so a chunk sized from
        # them fails to allocate (coimbra24, 2026-11-08: 8.4 GB chunk, two OOM retries). Hand them back first.
        gpu_utils.release_pool_on_all_devices()
        out = None
        for k in np.unique(segment):
            sel = np.flatnonzero(segment == k)
            model, space = self.segments[k]
            points = np.ascontiguousarray(space.multi_dim_points_cpu[cols[sel] - self.starts[k]])
            synth = lambda wrt: SignalSynthesizer.compute_signals_batches(points, None, model, self.stimulus, wrt, cfg=self.cfg)  # noqa: E731
            dS = [synth(wrt) for wrt in range(model.num_dimensions)] if derivatives else []
            S_prime, dS_prime = SignalSynthesizer.orthonormalize_modelled_signals(self.O, synth(None), dS, release_inputs=True)
            part = [take_columns(b, np.arange(len(sel))) for b in (dS_prime if derivatives else [S_prime])]
            with cp.cuda.Device(ggm.get_instance().default_gpu_id):
                if out is None:
                    out = [cp.empty((p.shape[0], len(cols)), dtype=cp.float64) for p in part]
                for o, p in zip(out, part):
                    o[:, cp.asarray(sel)] = p
        return out


class OnDemandSignals(_OnDemand):
    @property
    def exact(self):
        """The source of float64 signals for the fine fit: this one (see HostCachedSignals)."""
        return self

    def signals(self, cols):
        return self._synthesize(cols, derivatives=False)[0]


class HostCachedSignals:
    """The signals s' of every column of an on-demand source, synthesized once at setup and kept in host memory, so
    that ``signals(cols)`` gathers them instead of synthesizing them again for every batch of every input.

    On real data the staged windows of a hemisphere's vertices cover much of the model's grid: coimbra24's elliptical
    run (2026-11-08) synthesized 28M candidates per input from a 45.5M-point grid, 829 s per input. Host memory, as the
    model's full grid usually does not fit on the GPUs (there: 63 GB). ``dtype`` float32 halves the memory; the
    signals are rounded to it and returned as float64. That is enough to pick the grid winner, not for the fine fit
    on DN's flat score surface (GPU 2026-11-08: noise-free truths moved by up to 0.04 deg), so ``exact`` -- the
    source the fine fit reads its neighbours from -- is then the per-batch synthesis."""

    def __init__(self, source, dtype=np.float64, chunk=1 << 20):
        n = int(source.starts[-1])
        self.exact = self if np.dtype(dtype) == np.float64 else source
        self.host = None
        for start in range(0, n, chunk):
            part = cp.asnumpy(source.signals(np.arange(start, min(start + chunk, n))).T)    # (columns, T)
            if self.host is None:
                self.host = np.empty((n, part.shape[1]), dtype=dtype)
            self.host[start:start + len(part)] = part

    def signals(self, cols):
        with cp.cuda.Device(ggm.get_instance().default_gpu_id):
            return cp.ascontiguousarray(cp.asarray(self.host[np.asarray(cols)]).T, dtype=cp.float64)


def scores_at(Y, signals, columns, chunk=1 << 16):
    """y_v . s' at the per-vertex signal columns ``columns`` (V, n; -1 -> -inf), (V, n) on the default GPU.

    Each unique column is synthesized once (``signals(cols)`` -> (T, len(cols))), in chunks of ``chunk`` columns, so
    no (V, unique columns) product is formed."""
    columns = np.asarray(columns)
    valid = columns >= 0
    unique, inverse = np.unique(columns[valid], return_inverse=True)
    rows, inverse = np.nonzero(valid)[0], inverse.ravel()
    with cp.cuda.Device(ggm.get_instance().default_gpu_id):
        out = cp.full(columns.shape, -cp.inf)
        flat = cp.asarray(np.flatnonzero(valid))
        values = cp.empty(len(rows))
        for start in range(0, len(unique), chunk):
            sel = np.flatnonzero((inverse >= start) & (inverse < start + chunk))
            if sel.size == 0:
                continue
            e = GridFit._fold_positive_infinity(Y.T @ signals(unique[start:start + chunk]))   # degenerate signal: loses
            values[cp.asarray(sel)] = e[cp.asarray(rows[sel]), cp.asarray(inverse[sel] - start)]
        out.ravel()[flat] = values
    return out


class OnDemandDerivatives(_OnDemand):
    def signals(self, cols):
        return self._synthesize(cols, derivatives=True)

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

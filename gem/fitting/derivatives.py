"""Derivative signals for the fine fit: computed for the whole grid at setup, or per batch where they are read.

The fine fit reads the derivatives of the orthonormalized signals s' only at each vertex's winner neighbourhood
(gem.fitting.hpc_refine_fit). Both sources have the same two methods:

* ``neighbour_terms(Y, columns)`` -- (d, V, n) on the default GPU: y_v . ds'/dtheta_k at the signal columns
  ``columns`` (V, n; -1 = no neighbour, gives 0);
* ``signals(cols)`` -- d arrays (T, len(cols)) on the default GPU: ds'/dtheta_k at the signal columns ``cols``.

``PrecomputedDerivatives`` is GEM's original way (the whole grid at setup, resident on the GPUs);
``OnDemandDerivatives`` synthesizes them per batch for the requested columns only (config
refine_fitting/@derivatives="on_demand"), which needs no derivative memory at setup; ``HostCachedDerivatives``
synthesizes them once into host memory ("host").

``OnDemandSignals`` does the same for the signals s' themselves (staged search, gem.fitting.staged_fit). The terms
y_v . ds'/dtheta are formed per (vertex, column) pair (gem.fitting.grid_search.dots).
"""
import numpy as np
import cupy as cp

from gem.fitting.grid_search import dots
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
        return dots(Y, self.signals, columns)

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
        # (the synthesis chunk is capped at CHUNK_BYTES, so it no longer needs the pool emptied before each call; doing
        # so made every batch re-allocate its GPU memory from the driver)
        out = None
        for k in np.unique(segment):
            sel = np.flatnonzero(segment == k)
            model, space = self.segments[k]
            points = np.ascontiguousarray(space.multi_dim_points_cpu[cols[sel] - self.starts[k]])
            # the signal (needed to orthonormalize the derivatives) and every derivative in one pass over the chunks
            wrts = [None] + (list(range(model.num_dimensions)) if derivatives else [])
            S, *dS = SignalSynthesizer.compute_signals_batches(points, None, model, self.stimulus, cfg=self.cfg, outputs=wrts)
            S_prime, dS_prime = SignalSynthesizer.orthonormalize_modelled_signals(self.O, S, dS, release_inputs=True)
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


class OnDemandDerivatives(_OnDemand):
    def signals(self, cols):
        return self._synthesize(cols, derivatives=True)

    def neighbour_terms(self, Y, columns):
        return dots(Y, self.signals, columns)


class HostCachedDerivatives:
    """The derivative signals ds'/dtheta of every grid column, synthesized once at setup and kept in host memory
    (float64), so that the fine fit gathers its neighbours' columns instead of synthesizing them for every input
    (config refine_fitting/@derivatives="host"; coimbra24 CSS, 2026-11-10: 20 s of an input's 39 s, 47 GB)."""

    def __init__(self, source, chunk=1 << 19):
        n = int(source.starts[-1])
        self.host = None
        for start in range(0, n, chunk):
            parts = [cp.asnumpy(d.T) for d in source.signals(np.arange(start, min(start + chunk, n)))]   # (columns, T)
            if self.host is None:
                self.host = np.empty((len(parts), n, parts[0].shape[1]))
            for k, part in enumerate(parts):
                self.host[k, start:start + len(part)] = part

    def signals(self, cols):
        cols = np.asarray(cols)
        with cp.cuda.Device(ggm.get_instance().default_gpu_id):
            return [cp.ascontiguousarray(cp.asarray(h[cols]).T) for h in self.host]

    def neighbour_terms(self, Y, columns):
        return dots(Y, self.signals, columns)

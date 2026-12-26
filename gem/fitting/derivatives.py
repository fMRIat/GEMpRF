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
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import cupy as cp
import cupyx

from gem.fitting.grid_search import dots, on_default_gpu
from gem.utils.gem_gpu_manager import GemGpuManager as ggm
from gem.utils.cpu_budget import thread_budget
from gem.utils.host_store import host_store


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
            out[:, cp.asarray(sel)] = on_default_gpu(part)
    return out


class PrecomputedDerivatives:
    def __init__(self, dS_batches_list):
        self.batches = dS_batches_list                        # per parameter: column-major batches over the grid

    def neighbour_terms(self, Y, columns):
        return dots(Y, self.signals, columns)

    def signals(self, cols):
        return [take_columns(b, cols) for b in self.batches]


class _OnDemand:
    def __init__(self, segments, runs, cfg):
        """``segments``: the fit's signal models [(model, space)]; the signal columns run over them in order.
        ``runs``: gem.signals.runs.Runs (several for a concatenated block: the signals stacked)."""
        self.segments, self.runs, self.cfg = segments, runs, cfg
        self.starts = np.cumsum([0] + [len(space.multi_dim_points_cpu) for _, space in segments])
        # per segment the first one it shares its Gaussians' drives with (PRFModel.shared_drives: DN's two regressors
        # on one grid), itself otherwise: such segments, asked for at the same points, are synthesized in one pass
        self.group = [next(j for j, (m, s) in enumerate(segments)
                           if j == k or (s is space and m.shared_drives and model.shared_drives))
                      for k, (model, space) in enumerate(segments)]

    def chunks(self, size):
        """Every signal column once, in lists of ranges [(start, stop), ...] of at most ``size`` columns: one list is
        one request. Segments that share drives share a list, each with the same points."""
        members, lists = {}, []
        for k, g in enumerate(self.group):
            members.setdefault(g, []).append(k)
        for ks in members.values():
            first, n, step = self.starts[ks], int(self.starts[ks[0] + 1] - self.starts[ks[0]]), max(1, size // len(ks))
            lists += [[(int(s) + a, int(s) + min(a + step, n)) for s in first] for a in range(0, n, step)]
        return lists

    def _synthesize(self, cols, derivatives):
        """[s'] or [ds'/dtheta_k] at the signal columns ``cols``, each (T, len(cols)) on the default GPU."""
        cols = np.asarray(cols)
        segment = np.searchsorted(self.starts, cols, side="right") - 1
        asked = {int(k): np.flatnonzero(segment == k) for k in np.unique(segment)}      # per segment: where in cols
        rows = {k: cols[sel] - self.starts[k] for k, sel in asked.items()}
        # (the synthesis chunk is capped at CHUNK_BYTES, so it no longer needs the pool emptied before each call; doing
        # so made every batch re-allocate its GPU memory from the driver)
        out = None
        for k in list(asked):
            if k not in asked:                                         # synthesized together with an earlier segment
                continue
            together = [j for j in asked if self.group[j] == self.group[k] and np.array_equal(rows[j], rows[k])]
            model, space = self.segments[k]
            points = np.ascontiguousarray(space.multi_dim_points_cpu[rows[k]])
            # the signal (needed to orthonormalize the derivatives) and every derivative in one pass over the chunks
            wrts = [None] + (list(range(model.num_dimensions)) if derivatives else [])
            synthesized = self.runs.orthonormalized(points, [self.segments[j][0] for j in together], self.cfg, wrts,
                                                    release_inputs=True)
            for j, (S_prime, *dS_prime) in zip(together, synthesized):
                sel = asked.pop(j)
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


class _PinnedGather:
    """Rows of a host array, gathered by several threads into a reusable pinned buffer and copied to the default GPU
    from there (coimbra24 elliptical, 2026-11-10: the single-threaded gather and the pageable copy were 12 of an input's
    24 s of staged search; bench: 3.4 -> 7M rows/s, 5.4 -> 11.8 GB/s).

    Two buffers in turn, each copied with an explicit asynchronous copy (cp.asarray from pinned memory measured only
    5.4 GB/s, 2026-11-11): a request gathers into one buffer while the other's copy is still running, and the caller's
    product on the copied columns runs while the next request gathers. A buffer is refilled only once its last copy
    has finished (its event): without that a second request overwrote the first one's rows in flight (coimbra24
    2026-11-10: 80% of vertices wrong)."""

    def __init__(self, threads=None):
        threads = threads or min(8, thread_budget())
        self.threads, self.pool = threads, ThreadPoolExecutor(threads)
        self.buffers, self.copied, self.turn = [None, None], [None, None], 0

    def columns(self, host, cols):
        """host[cols] of a (n, T) host array as a (T, len(cols)) float64 array on the default GPU."""
        cols, n = np.asarray(cols), len(cols)
        i, self.turn = self.turn, 1 - self.turn
        if self.copied[i] is not None:
            self.copied[i].synchronize()                               # this buffer's last copy has finished
        buffer = self.buffers[i]
        if buffer is None or len(buffer) < n or buffer.dtype != host.dtype or buffer.shape[1] != host.shape[1]:
            buffer = self.buffers[i] = cupyx.empty_pinned((max(n, 1), host.shape[1]), dtype=host.dtype)
        out, bounds = buffer[:n], np.linspace(0, n, self.threads + 1).astype(int)
        list(self.pool.map(lambda a, b: np.take(host, cols[a:b], axis=0, out=out[a:b]), bounds[:-1], bounds[1:]))
        with cp.cuda.Device(ggm.get_instance().default_gpu_id):
            device, stream = cp.empty(out.shape, dtype=out.dtype), cp.cuda.get_current_stream()
            if out.nbytes:
                cp.cuda.runtime.memcpyAsync(device.data.ptr, out.ctypes.data, out.nbytes,
                                            cp.cuda.runtime.memcpyHostToDevice, stream.ptr)
            self.copied[i] = stream.record()
            return cp.ascontiguousarray(device.T, dtype=cp.float64)    # after the copy, in the stream's order


def _fill(host, signals, chunks, share, count):
    """The columns ``signals(cols)`` gives, for every ``count``-th of ``chunks`` (_OnDemand.chunks) from the ``share``-th
    on, into ``host``: (n, T) from signals (T, c), or (d, n, T) from d derivative arrays. They leave the GPU through a
    pinned buffer (bench 2026-11-10: 13.2 GB/s, pageable 3.5; coimbra24 2026-11-11: the pageable copies were 71 s of
    DN's store and 18 s of elliptical's, the GPUs idle meanwhile)."""
    pinned = None
    for ranges in chunks[share::count]:
        parts = signals(np.concatenate([np.arange(a, b) for a, b in ranges]))
        for k, part in enumerate(parts if host.ndim == 3 else [parts]):
            with part.device:
                rows = cp.ascontiguousarray(part.T)
                if pinned is None or len(pinned) < len(rows):
                    pinned = cupyx.empty_pinned(rows.shape, dtype=rows.dtype)
                cp.asnumpy(rows, out=pinned[:len(rows)])
            at = 0
            for a, b in ranges:
                (host[k] if host.ndim == 3 else host)[a:b] = pinned[at:at + b - a]
                at += b - a
    del pinned
    cp.get_default_pinned_memory_pool().free_all_blocks()             # (the gathers' buffers are in use: they stay)


class HostCachedSignals:
    """The signals s' of every column of an on-demand source, synthesized once at setup and kept in host memory
    (gem.utils.host_store: shared by the workers), so that ``signals(cols)`` gathers them instead of synthesizing them
    again for every batch of every input; ``build`` returns None if they do not fit.

    On real data the staged windows of a hemisphere's vertices cover much of the model's grid: coimbra24's elliptical
    run (2026-11-08) synthesized 28M candidates per input from a 45.5M-point grid, 829 s per input. Host memory, as the
    model's full grid usually does not fit on the GPUs (there: 63 GB). float32 (the first of ``dtypes`` that fits)
    halves the memory; the signals are rounded to it and returned as float64. That is enough to pick the grid winner,
    not for the fine fit on DN's flat score surface (GPU 2026-11-08: noise-free truths moved by up to 0.04 deg), so
    ``exact`` -- the source the fine fit reads its neighbours from -- is then the per-batch synthesis."""

    def __init__(self, source, host):
        self.host, self.gather = host, _PinnedGather()
        self.exact = self if host.dtype == np.float64 else source

    @classmethod
    def build(cls, source, dtypes=(np.float64,), chunk=1 << 20, signals=None):
        """From ``signals(cols)`` (default: synthesized by ``source``; precomputed batches: copied). ``chunk``: columns
        per step for one run; a concatenated block's columns are as many runs long, so its steps are as much shorter."""
        shape, chunk = (int(source.starts[-1]), source.runs.T), max(1, chunk // len(source.runs))
        host = host_store(f"signals{source.runs.name}_{shape[0]}x{shape[1]}", shape, dtypes,
                          lambda h, *share: _fill(h, signals or source.signals, source.chunks(chunk), *share),
                          together=source.runs.shared)
        return None if host is None else cls(source, host)

    def signals(self, cols):
        return self.gather.columns(self.host, cols)


class OnDemandDerivatives(_OnDemand):
    def signals(self, cols):
        return self._synthesize(cols, derivatives=True)

    def neighbour_terms(self, Y, columns):
        return dots(Y, self.signals, columns)


class HostCachedDerivatives:
    """The derivative signals ds'/dtheta of every grid column, synthesized once at setup and kept in host memory
    (float64; gem.utils.host_store: shared by the workers), so that the fine fit gathers its neighbours' columns
    instead of synthesizing them for every input (config refine_fitting/@derivatives="host"; coimbra24 CSS, 2026-11-10:
    20 s of an input's 39 s, 47 GB); ``build`` returns None if they do not fit."""

    def __init__(self, host):
        self.host, self.gather = host, _PinnedGather()

    @classmethod
    def build(cls, source, chunk=1 << 19):
        """``chunk``: columns per step for one run (a concatenated block: as many times fewer, as HostCachedSignals;
        coimbra24 DoG, three runs, 2026-11-11: 2^19 columns of 522 frames ran out of GPU memory)."""
        chunk = max(1, chunk // len(source.runs))
        shape = (max(model.num_dimensions for model, _ in source.segments), int(source.starts[-1]), source.runs.T)
        host = host_store(f"derivatives{source.runs.name}_" + "x".join(map(str, shape)), shape, (np.float64,),
                          lambda h, *share: _fill(h, source.signals, source.chunks(chunk), *share),
                          together=source.runs.shared)
        return None if host is None else cls(host)

    def signals(self, cols):
        return [self.gather.columns(h, cols) for h in self.host]

    def neighbour_terms(self, Y, columns):
        return dots(Y, self.signals, columns)

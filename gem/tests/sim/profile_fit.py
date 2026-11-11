"""Where a GEM run spends its time: gem.run(config) with timing patched in at runtime, GEM's code unchanged.

    python -m gem.tests.sim.profile_fit CONFIG.xml [--plain] [--vertices M] [--batch-size N] [--cprofile]
    CUDA_VISIBLE_DEVICES=0,1 python -m gem.tests.sim.profile_fit --bench

Instrumented (default): every wrapped function and every transfer (cupy.array / asarray / asnumpy, classified as H2D,
P2P, same-device copy or D2H) is timed between device syncs and filed under its call path, e.g.
``grid search > compute_error_matrix > P2P``. The syncs serialize work the run would otherwise overlap, so the wall
time is from ``--plain``: only GEM's own phases (PhaseTimer, forced on without the debug h5 of write_debug_info) and
the GPU utilization, sampled every 100 ms. A CuPy memory hook records every allocation of 1 GB or more with its call
path and GEM frames (also the ones that fail). ``--vertices`` keeps the first M vertices of each input,
``--batch-size`` fixes the Y-batch (an out-of-memory retry still shrinks it).

``--bench``: ceilings on the visible GPUs 0 and 1 -- P2P and host copies, GEMM at the batch shapes, the full-matrix
fold and argmax, column vs row gathers, numpy row gathers from host memory, and what overlapping a copy with a GEMM on
a second stream would gain (GEM runs everything on the default stream with pageable host memory, so nothing overlaps).

The report goes to stdout and to profile_<config>_<mode>.txt next to the config (bench: profile_bench.txt in the
current directory), or into --out.
"""
import argparse
import contextlib
import cProfile
import io
import os
import pstats
import sys
import threading
import time
import traceback
from collections import defaultdict

import numpy as np

GB = 1e9


class Profile:
    def __init__(self, sync=True):
        self.sync, self.stack, self.in_transfer = sync, [], False
        self.stats = defaultdict(lambda: [0.0, 0, 0.0, 0.0])          # path -> [seconds, calls, bytes/items, flops]
        self.samples = defaultdict(list)                              # label -> [(items, seconds)] for fixed-cost fits
        self.allocs, self.batch_sizes = [], []

    def _sync(self):
        import cupy as cp
        for d in range(cp.cuda.runtime.getDeviceCount()):
            with cp.cuda.Device(d):
                cp.cuda.runtime.deviceSynchronize()

    @contextlib.contextmanager
    def section(self, name, items=0, flops=0, sample=False):
        if self.sync:
            self._sync()
        t0 = time.perf_counter()
        self.stack.append(name)
        path = tuple(self.stack)
        try:
            yield
        finally:
            if self.sync:
                self._sync()
            dt = time.perf_counter() - t0
            self.stack.pop()
            s = self.stats[path]
            s[0] += dt
            s[1] += 1
            s[2] += items
            s[3] += flops
            if sample:
                self.samples[name].append((items, dt))


PROF = Profile()


# ---- patching ---------------------------------------------------------------------------------------------------------

def _rebind(original, replacement):
    """Point every gem module's name for ``original`` (``from x import f`` copies) at ``replacement``."""
    for name, module in list(sys.modules.items()):
        if name.startswith("gem") and module is not None:
            for attr, value in list(vars(module).items()):
                if value is original:
                    setattr(module, attr, replacement)


def wrap(owner, name, label=None, items=None, flops=None, sample=False):
    """Time ``owner.name`` (function, method, classmethod or staticmethod). ``items``/``flops``: f(args, kwargs) of the
    call as the raw function receives it (cls/self first for methods)."""
    raw = vars(owner)[name]
    kind = type(raw) if isinstance(raw, (classmethod, staticmethod)) else None
    func = raw.__func__ if kind else raw
    label = label or name

    def timed(*args, **kwargs):
        with PROF.section(label, items(args, kwargs) if items else 0, flops(args, kwargs) if flops else 0, sample):
            return func(*args, **kwargs)

    timed.__wrapped__ = func
    setattr(owner, name, kind(timed) if kind else timed)
    if kind is None and isinstance(owner, type(sys)):
        _rebind(func, timed)


def wrap_transfers():
    import cupy as cp

    def classify(src, copy):
        if isinstance(src, np.ndarray):
            return "H2D"
        if isinstance(src, cp.ndarray):
            if src.device.id != cp.cuda.Device().id:
                return "P2P"
            return "copy on device" if copy else None
        return None

    def make(orig, copy, to_host=False):
        def transfer(*args, **kwargs):
            src = args[0] if args else next(iter(kwargs.values()), None)
            kind = ("D2H" if isinstance(src, cp.ndarray) else None) if to_host else classify(src, copy)
            if PROF.in_transfer or kind is None:
                return orig(*args, **kwargs)
            PROF.in_transfer = True
            try:
                with PROF.section(kind, items=src.nbytes):
                    return orig(*args, **kwargs)
            finally:
                PROF.in_transfer = False
        return transfer

    cp.array, cp.asarray, cp.asnumpy = make(cp.array, True), make(cp.asarray, False), make(cp.asnumpy, False, True)


def instrument():
    """Wrap the batch loop's building blocks (see the module docstring)."""
    import cupy as cp
    from gem.core import two_amplitudes
    from gem.fitting import derivatives, grid_search, one_amplitude_fit, staged_fit, two_amplitude_fit
    from gem.fitting.hpc_grid_fit import GridFit
    from gem.fitting.hpc_refine_fit import RefineFit
    from gem.run.run_gem_prf_analysis import GEMpRFAnalysis
    from gem.signals.runs import Runs
    from gem.signals.signal_synthesizer import SignalSynthesizer
    from gem.utils.gem_gpu_manager import GemGpuManager as ggm
    from gem.utils.hpc_cupy_utils import HpcUtils

    gemm = lambda a, k: 2 * a[1].shape[0] * a[1].shape[1] * a[2].shape[1]           # noqa: E731  (cls, Y, S)
    ncols = lambda i, kw=None: (lambda a, k: len(a[i]) if len(a) > i else len(k[kw]))  # noqa: E731
    wrap(GridFit, "compute_error_term", "GEMM", flops=gemm)
    for name in ("_fold_positive_infinity", "compute_error_matrix", "accumulate_derivative_neighbour_terms",
                 "gather_neighbour_terms", "compute_matched_error_terms", "build_refine_input_vectors"):
        wrap(GridFit, name)
    wrap(two_amplitudes, "grid_search", "two_amplitudes.grid_search")
    wrap(two_amplitudes, "score", "two_amplitudes.score")
    for cls in (one_amplitude_fit.OneAmplitudeFit, two_amplitude_fit.TwoAmplitudeFit):
        for name in ("grid_search", "candidate_scores", "neighbour_vectors", "not_better", "r2"):
            wrap(cls, name, f"{cls.__name__}.{name}")
    valid = lambda a, k: int((a[2] >= 0).sum())                                      # noqa: E731  (columns: host or GPU)
    wrap(two_amplitude_fit.TwoAmplitudeFit, "_pair_terms_at", items=valid)
    wrap(two_amplitude_fit.TwoAmplitudeFit, "_unit_signals")
    wrap(derivatives, "take_columns", items=ncols(1), sample=True)
    for name in ("one_amplitude_search", "two_amplitude_search"):
        wrap(grid_search, name)
    wrap(grid_search, "dots", items=valid)
    wrap(grid_search.PairPlan, "__init__", "PairPlan")
    wrap(derivatives._OnDemand, "_synthesize", "_OnDemand._synthesize", items=ncols(1), sample=True)
    wrap(Runs, "raw_signals_cpu", "Runs.raw_signals_cpu", items=ncols(1))
    wrap(SignalSynthesizer, "compute_signals_batches", items=ncols(1, "prf_multi_dim_points_cpu"), sample=True)
    wrap(SignalSynthesizer, "orthonormalize_modelled_signals")
    wrap(HpcUtils, "release_pool_on_all_devices", sample=True)
    for name in ("vertex_order", "candidates", "grid_search"):
        wrap(staged_fit.StagedFit, name, f"StagedFit.{name}")
    wrap(RefineFit, "get_neighbour_columns")
    wrap(RefineFit, "get_refined_fit_results")
    wrap(GEMpRFAnalysis, "apply_grid_fallback")
    wrap(GEMpRFAnalysis, "build_fit")
    wrap(cp, "nanargmax", "cp.nanargmax")
    wrap(cp, "argmax", "cp.argmax")

    def cached_signals(self, cols):                    # HostCachedSignals.signals, in its three steps
        cols = np.asarray(cols)
        with PROF.section("HostCachedSignals.signals", items=len(cols), sample=True):
            with PROF.section("host gather", items=len(cols) * self.host.shape[1] * self.host.itemsize):
                rows = self.host[cols]
            with cp.cuda.Device(ggm.get_instance().default_gpu_id):
                device = cp.asarray(rows)
                with PROF.section("cast + transpose"):
                    return cp.ascontiguousarray(device.T, dtype=cp.float64)
    derivatives.HostCachedSignals.signals = cached_signals
    wrap_transfers()


def instrument_phases(vertices=None, batch_size=None):
    """GEM's own phases (forced on), the per-input wall time, and the --vertices / --batch-size overrides."""
    from gem.run.run_gem_prf_analysis import GEMpRFAnalysis
    from gem.utils.phase_timer import PhaseTimer

    init, phase = PhaseTimer.__init__, PhaseTimer.phase

    def forced_init(self, enabled=False):
        init(self, enabled=True)

    @contextlib.contextmanager
    def phase_in_path(self, name):
        with PROF.section(name), phase(self, name):
            yield

    PhaseTimer.__init__, PhaseTimer.phase = forced_init, phase_in_path
    wrap(GEMpRFAnalysis, "get_pRF_estimations", "input (one attempt)")
    wrap(GEMpRFAnalysis, "_run_with_oom_retry", "input")

    load = vars(GEMpRFAnalysis)["_load_measured_data"].__func__
    sizer = vars(GEMpRFAnalysis)["get_y_batch_size"].__func__

    def first_vertices(cls, *args, **kwargs):
        Y = load(cls, *args, **kwargs)
        return Y[:, :vertices] if vertices else Y

    def sized(cls, cfg, total, bytes_per_vertex, override=None, **kwargs):
        size = sizer(cls, cfg, total, bytes_per_vertex, override=override if override is not None else batch_size, **kwargs)
        PROF.batch_sizes.append(size)
        return size

    GEMpRFAnalysis._load_measured_data, GEMpRFAnalysis.get_y_batch_size = classmethod(first_vertices), classmethod(sized)


def allocation_hook(threshold=1 << 30):
    import cupy as cp

    class BigAllocations(cp.cuda.MemoryHook):
        name = "BigAllocations"

        def malloc_preprocess(self, **kw):
            if kw["size"] >= threshold:
                frames = [f"{os.path.basename(f.filename)}:{f.lineno} {f.name}" for f in traceback.extract_stack()
                          if f"{os.sep}gem{os.sep}" in f.filename and "profile_fit" not in f.filename][-6:]
                PROF.allocs.append((kw["size"], kw["device_id"], " > ".join(PROF.stack), frames))

    return BigAllocations()


class GpuSampler(threading.Thread):
    """Utilization of every GPU (physical ids) every ``dt`` s, filed under the top-level phase running then."""

    def __init__(self, dt=0.1):
        super().__init__(daemon=True)
        self.dt, self.stop, self.samples = dt, threading.Event(), defaultdict(list)

    def run(self):
        try:
            import pynvml
            pynvml.nvmlInit()
            handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount())]
        except Exception as exc:                                     # no NVML: no utilization, nothing else lost
            self.samples["error"] = [str(exc)]
            return
        while not self.stop.wait(self.dt):
            where = next((p for p in PROF.stack if p not in ("input", "input (one attempt)")), "setup / other")
            self.samples[where].append([pynvml.nvmlDeviceGetUtilizationRates(h).gpu for h in handles])


# ---- report -----------------------------------------------------------------------------------------------------------

def tree_lines(stats, wall):
    children = defaultdict(list)
    for path in stats:
        children[path[:-1]].append(path)
    lines = [f"{'call path':72s} {'incl s':>9s} {'self s':>9s} {'%wall':>6s} {'calls':>8s}  per call / throughput"]

    def walk(parent, depth):
        for path in sorted(children[parent], key=lambda p: -stats[p][0]):
            sec, calls, amount, flops = stats[path]
            own = sec - sum(stats[c][0] for c in children[path])
            name = path[-1]
            note = f"{1e3 * sec / calls:9.2f} ms"
            if name in ("H2D", "D2H", "P2P", "copy on device", "host gather"):
                note += f"  {amount / GB:9.2f} GB  {amount / GB / max(sec, 1e-12):7.2f} GB/s"
            elif flops:
                note += f"  {flops / 1e12 / max(sec, 1e-12):6.2f} TFLOP/s"
            elif amount:
                note += f"  {amount / calls:12.0f} items/call"
            lines.append(f"{'  ' * depth + name:72.72s} {sec:9.2f} {own:9.2f} {100 * sec / wall:6.1f} {calls:8d}  {note}")
            walk(path, depth + 1)

    walk((), 0)
    return lines


def fixed_cost_lines(samples):
    lines = []
    for name, pts in sorted(samples.items()):
        items, sec = np.array(pts, dtype=float).T
        if len(pts) >= 3 and np.ptp(items) > 0:
            slope, intercept = np.polyfit(items, sec, 1)
            lines.append(f"{name:40s} {len(pts):6d} calls: {1e3 * intercept:8.2f} ms fixed + {1e6 * slope:8.3f} us per item")
        else:
            lines.append(f"{name:40s} {len(pts):6d} calls: {1e3 * sec.mean():8.2f} ms each")
    return lines


def report(args, wall, sampler, prof_text):
    lines = [f"config: {args.config}", f"mode: {'plain' if args.plain else 'instrumented'}, vertices: {args.vertices or 'all'}, "
             f"batch sizes used: {sorted(set(PROF.batch_sizes))}", f"wall time of gem.run: {wall:.1f} s", ""]
    lines += tree_lines(PROF.stats, wall) + [""]
    transfers = defaultdict(lambda: [0.0, 0, 0.0])
    for path, (sec, calls, amount, _) in PROF.stats.items():
        if path[-1] in ("H2D", "D2H", "P2P", "copy on device"):
            t = transfers[path[-1]]
            t[0], t[1], t[2] = t[0] + sec, t[1] + calls, t[2] + amount
    if transfers:
        lines.append("transfers: kind, seconds, calls, GB, GB/s")
        lines += [f"  {k:16s} {s:9.2f} {c:8d} {b / GB:10.2f} {b / GB / max(s, 1e-12):8.2f}" for k, (s, c, b) in sorted(transfers.items())]
        lines.append("")
    if PROF.samples:
        lines += ["fixed cost per call (least squares over calls):"] + fixed_cost_lines(PROF.samples) + [""]
    if PROF.allocs:
        sites = defaultdict(lambda: [0, 0, None])
        for size, device, path, frames in PROF.allocs:
            s = sites[(path, tuple(frames))]
            s[0], s[1] = max(s[0], size), s[1] + 1
        lines.append("allocations >= 1 GB: largest, count, call path, GEM frames")
        for (path, frames), (size, count, _) in sorted(sites.items(), key=lambda kv: -kv[1][0])[:25]:
            lines.append(f"  {size / GB:7.2f} GB x{count:<6d} {path}\n      {' > '.join(frames)}")
        lines.append("")
    if sampler.samples:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        lines.append(f"GPU utilization % (mean of 100 ms samples; physical ids, this run: {visible})")
        for where, rows in sampler.samples.items():
            if where == "error":
                lines.append(f"  unavailable: {rows[0]}")
                continue
            mean = np.mean(np.array(rows), axis=0)
            lines.append(f"  {where:30s} {len(rows) * sampler.dt:8.1f} s  " + "  ".join(f"GPU{i} {u:5.1f}" for i, u in enumerate(mean)))
        lines.append("")
    if prof_text:
        lines += ["cProfile (cumulative, top 40):", prof_text]
    text = "\n".join(lines)
    print(text)
    out = os.path.join(args.out or os.path.dirname(os.path.abspath(args.config)),
                       f"profile_{os.path.splitext(os.path.basename(args.config))[0]}_{'plain' if args.plain else 'instrumented'}"
                       f"{'_v' + str(args.vertices) if args.vertices else ''}.txt")
    with open(out, "w") as f:
        f.write(text + "\n")
    print(f"report written to {out}")
    return text


# ---- bench ------------------------------------------------------------------------------------------------------------

def bench(out_dir):
    import cupy as cp
    import cupyx

    out = []

    def say(line):
        print(line, flush=True)
        out.append(line)

    def best(fn, repeat=3):
        times = []
        for _ in range(repeat + 1):                                   # first call warms up
            for d in range(cp.cuda.runtime.getDeviceCount()):
                cp.cuda.Device(d).synchronize()
            t0 = time.perf_counter()
            fn()
            for d in range(cp.cuda.runtime.getDeviceCount()):
                cp.cuda.Device(d).synchronize()
            times.append(time.perf_counter() - t0)
        return min(times[1:])

    n_gpus = cp.cuda.runtime.getDeviceCount()
    say(f"visible GPUs: {n_gpus} (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}), CuPy {cp.__version__}")
    n = 1 << 27                                                       # 1.07 GB of float64
    with cp.cuda.Device(0):
        a0 = cp.random.rand(n)
    if n_gpus > 1:
        say(f"peer access possible 1->0: {cp.cuda.runtime.deviceCanAccessPeer(0, 1)}, 0->1: {cp.cuda.runtime.deviceCanAccessPeer(1, 0)}")
        with cp.cuda.Device(1):
            a1 = cp.random.rand(n)

        def p2p():
            with cp.cuda.Device(0):
                cp.array(a1)
        say(f"P2P GPU1->GPU0 (cp.array, as GEM): {a1.nbytes / GB / best(p2p):6.2f} GB/s")
        for src, dst in ((0, 1), (1, 0)):
            try:
                with cp.cuda.Device(src):
                    cp.cuda.runtime.deviceEnablePeerAccess(dst)
                say(f"peer access {src}->{dst} enabled now (was off)")
            except cp.cuda.runtime.CUDARuntimeError as exc:
                say(f"peer access {src}->{dst}: {exc}")
        say(f"P2P GPU1->GPU0 with peer access:   {a1.nbytes / GB / best(p2p):6.2f} GB/s")

    with cp.cuda.Device(0):
        host = np.random.rand(n)
        pinned = cupyx.empty_pinned(host.shape, host.dtype)
        pinned[...] = host
        say(f"H2D pageable: {host.nbytes / GB / best(lambda: cp.asarray(host)):6.2f} GB/s, "
            f"pinned: {host.nbytes / GB / best(lambda: cp.asarray(pinned)):6.2f} GB/s")
        say(f"D2H pageable: {host.nbytes / GB / best(lambda: a0.get()):6.2f} GB/s, "
            f"pinned: {host.nbytes / GB / best(lambda: a0.get(out=pinned)):6.2f} GB/s")
        del host

        T = 174
        for dtype in (cp.float64, cp.float32):
            for V in (159, 372, 1000, 4000):
                N = max(1, (256 << 20) // (V * 8))                    # GridFit's column slice for V vertices
                Y, S = cp.random.rand(T, V).astype(dtype), cp.random.rand(T, N).astype(dtype)
                t = best(lambda: Y.T @ S)
                say(f"GEMM {np.dtype(dtype).name} V={V:5d} N={N:7d}: {2 * T * V * N / t / 1e12:6.2f} TFLOP/s ({1e3 * t:7.2f} ms)")
                del Y, S

        from gem.fitting.hpc_grid_fit import GridFit
        e = cp.random.rand(159, 4_200_000)
        say(f"V=159 x N=4.2M float64 ({e.nbytes / GB:.1f} GB): fold +inf {1e3 * best(lambda: GridFit._fold_positive_infinity(e)):7.1f} ms, "
            f"nanargmax {1e3 * best(lambda: cp.nanargmax(e, axis=1)):7.1f} ms, argmax {1e3 * best(lambda: cp.argmax(e, axis=1)):7.1f} ms, "
            f"one read at 900 GB/s: {1e3 * e.nbytes / 900e9:5.1f} ms")
        del e

        P = cp.random.rand(372, 1_600_000)
        cols = cp.asarray(np.random.default_rng(0).integers(0, P.shape[1], 65536))
        PT = cp.ascontiguousarray(P.T)
        say(f"gather 65536 of 1.6M (V=372): columns of (V, N) {1e3 * best(lambda: P[:, cols]):7.2f} ms, "
            f"rows of (N, V) {1e3 * best(lambda: PT[cols]):7.2f} ms")
        del P, PT

        rows = 28_700_000                                             # 20 GB of float32 signals, as the host cache
        cache = np.empty((rows, T), dtype=np.float32)
        for s in range(0, rows, 1 << 20):
            cache[s:s + (1 << 20)] = 1.0
        rng = np.random.default_rng(1)
        idx = rng.integers(0, rows, 1_000_000)
        for label, ix in (("random", idx), ("sorted", np.sort(idx))):
            t = best(lambda: cache[ix], repeat=2)
            say(f"host gather 1M rows from 20 GB float32 ({label}): {ix.size / t / 1e6:6.2f} M rows/s, {ix.size * T * 4 / GB / t:6.2f} GB/s")
        from concurrent.futures import ThreadPoolExecutor
        dest = np.empty((idx.size, T), dtype=np.float32)
        parts = np.array_split(np.arange(idx.size), 8)

        def threaded():
            with ThreadPoolExecutor(8) as pool:
                list(pool.map(lambda p: np.take(cache, idx[p], axis=0, out=dest[p]), parts))
        t = best(threaded, repeat=2)
        say(f"host gather 1M rows, 8 threads (np.take): {idx.size / t / 1e6:6.2f} M rows/s, {idx.size * T * 4 / GB / t:6.2f} GB/s")
        del cache

        # Overlap: a GEMM on one stream, a copy on another; GEM today runs both on the default stream, one after the other.
        Y, S = cp.random.rand(T, 1000), cp.random.rand(T, 262144)
        side, main = cp.cuda.Stream(non_blocking=True), cp.cuda.Stream(non_blocking=True)
        reps = max(1, int(0.5 / best(lambda: Y.T @ S)))
        dst = cp.empty(n)

        def gemms():
            with main:
                for _ in range(reps):
                    Y.T @ S
        copies = {"pinned H2D": lambda: dst.set(pinned, stream=side)}
        if n_gpus > 1:
            copies["P2P GPU1->GPU0"] = lambda: cp.cuda.runtime.memcpyPeerAsync(dst.data.ptr, 0, a1.data.ptr, 1, a1.nbytes, side.ptr)
        for label, copy in copies.items():
            t_g, t_c = best(gemms, 2), best(copy, 2)
            t_both = best(lambda: (gemms(), copy()), 2)
            say(f"overlap {label}: GEMMs {t_g:6.3f} s, copy {t_c:6.3f} s, sum {t_g + t_c:6.3f} s, on two streams {t_both:6.3f} s")
    path = os.path.join(out_dir, "profile_bench.txt")
    with open(path, "w") as f:
        f.write("\n".join(out) + "\n")
    print(f"bench written to {path}")


# ---- main -------------------------------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--plain", action="store_true", help="only GEM's phases and the GPU utilization: the true wall time")
    ap.add_argument("--vertices", type=int, default=None, help="first M vertices of each input only")
    ap.add_argument("--batch-size", type=int, default=None, help="fixed Y-batch size")
    ap.add_argument("--cprofile", action="store_true", help="host-side Python profile as well")
    ap.add_argument("--out", default=None, help="directory of the report (default: the config's, for --bench the current one)")
    args = ap.parse_args(argv)
    if args.bench:
        return bench(args.out or os.getcwd())
    if not args.config:
        ap.error("a config is needed unless --bench")

    import gem
    from gem.utils import workers
    workers.count = lambda cfg, inputs: 1             # the profile is of this process: no workers, whatever the config
    global PROF
    PROF = Profile(sync=not args.plain)
    instrument_phases(args.vertices, args.batch_size)
    if not args.plain:
        instrument()
    sampler = GpuSampler()
    sampler.start()
    hook = allocation_hook() if not args.plain else contextlib.nullcontext()
    profiler = cProfile.Profile() if args.cprofile else None
    t0 = time.perf_counter()
    with hook:
        if profiler:
            profiler.enable()
        gem.run(config_filepath=args.config)
        if profiler:
            profiler.disable()
    wall = time.perf_counter() - t0
    sampler.stop.set()
    text = ""
    if profiler:
        s = io.StringIO()
        pstats.Stats(profiler, stream=s).sort_stats("cumulative").print_stats(40)
        text = s.getvalue()
    return report(args, wall, sampler, text)


if __name__ == "__main__":
    main()

"""GEM's grid search without the (vertices x grid) score matrix, and the scores at given grid points.

The model's signals are read a block of columns at a time: ``fetch(cols)`` -> (T, len(cols)) on the default GPU. Per
block the scores are formed and reduced at once to each vertex's best so far; nothing of size (V, N) is kept. GEM used
to form the whole (V, N) matrix on the default GPU, copy the other GPUs' parts to it and take its argmax: on coimbra24
(CSS, 8.4M signals, 2026-11-10 profile, gem/tests/sim/profile_fit.py) that held a Y-batch to 159 vertices and cost
805 GB of GPU-to-GPU copies per input; the DoG pair search spent 208 of its 241 s in separate array operations over
(V, chunk) temporaries.

* ``one_amplitude_search``: y . s' by GEMM per block, best per vertex (in float64, or float32: config
  grid_search/@precision, only the winner taken from it).
* ``two_amplitude_search``: per block of grid points the projections of its regressors' unique signals by GEMM, then
  one kernel scores every grid point from (p_1, p_2, r) as gem.core.two_amplitudes.score does and keeps the best.
* ``dots``: y_v . s_c for each (vertex, column) pair asked for -- the fine fit's neighbours, the staged search's
  candidates -- each unique column fetched once, no (V, unique columns) product.
"""
import numpy as np
import cupy as cp

from gem.utils.gem_gpu_manager import GemGpuManager as ggm

#: bytes of the score block formed per GEMM (V x columns); fixed, so a batch's peak does not grow with the grid
BLOCK_BYTES = 512 * 1024 ** 2

# Per row v of a score block e (V, width; C order): the first maximum, with +inf (a degenerate signal, gem.signals: its
# column is set to +inf) and NaN losing as GridFit._fold_positive_infinity and nanargmax made them, replaces the running
# best of v (best, win) if it is above it -- as folding the block, cp.argmax and comparing did in three passes over it
# (coimbra24 CSS: 512 MB per block), in one. One block of 256 threads per row; ties keep the first column.
_FOLD_ARGMAX = r'''
extern "C" __global__ void gem_fold_argmax_{name}(const {T}* e, const long long width, const long long lo,
                                                  double* best, long long* win) {{
    const double lose = __longlong_as_double(0xfff0000000000000ULL);
    const {T}* row = e + blockIdx.x * width;
    double bv = lose;
    long long bk = width;
    for (long long j = threadIdx.x; j < width; j += blockDim.x) {{
        double x = (double)row[j];
        if (isnan(x) || (isinf(x) && x > 0)) x = lose;
        if (x > bv || (x == bv && j < bk)) {{ bv = x; bk = j; }}
    }}
    __shared__ double sv[256];
    __shared__ long long sk[256];
    sv[threadIdx.x] = bv;
    sk[threadIdx.x] = bk;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {{
        if (threadIdx.x < s) {{
            const double ov = sv[threadIdx.x + s];
            const long long ok = sk[threadIdx.x + s];
            if (ov > sv[threadIdx.x] || (ov == sv[threadIdx.x] && ok < sk[threadIdx.x])) {{
                sv[threadIdx.x] = ov;
                sk[threadIdx.x] = ok;
            }}
        }}
        __syncthreads();
    }}
    if (threadIdx.x == 0 && sv[0] > best[blockIdx.x]) {{
        best[blockIdx.x] = sv[0];
        win[blockIdx.x] = sk[0] + lo;
    }}
}}'''
_fold_argmax = {np.dtype(d): cp.RawKernel(_FOLD_ARGMAX.format(name=n, T=t), f"gem_fold_argmax_{n}")
                for d, n, t in ((np.float64, "f64", "double"), (np.float32, "f32", "float"))}

_dot = cp.ElementwiseKernel(
    'raw float64 Yt, raw float64 St, int64 v, int64 u, int64 T', 'float64 out',
    'double s = 0.0; for (long long t = 0; t < T; ++t) s += Yt[v * T + t] * St[u * T + t]; out = s;',
    'gem_dot_pairs')

# One thread per vertex, a group of grid points per blockIdx.y; the score is two_amplitudes.score's: b_1, b_2 share
# the positive denominator, so their signs are those of the numerators. Ties keep the first grid point (argmax).
_pair_best = cp.RawKernel(r'''
extern "C" __global__ void gem_pair_best(const double* Pt, const int* c, const int* s, const double* r,
                                         const long long n, const long long V, const long long group,
                                         const double second_sign, double* best, long long* arg) {
    const long long v = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (v >= V) return;
    const long long k0 = blockIdx.y * group, k1 = min(k0 + group, n);
    double bv = __longlong_as_double(0xfff0000000000000ULL);
    long long bk = k0;
    for (long long k = k0; k < k1; ++k) {
        const double pc = Pt[c[k] * V + v], ps = Pt[s[k] * V + v], rk = r[k];
        const double den = 1.0 - rk * rk;
        const double safe = den > 1e-12 ? den : 1.0;
        const double E = (pc * pc + ps * ps - 2.0 * rk * pc * ps) / safe;
        const bool both = den > 1e-12 && (pc - rk * ps) > 0 && second_sign * (ps - rk * pc) >= 0;
        double e = both ? sqrt(fmax(E, 0.0)) : pc;
        if (!isfinite(e)) e = __longlong_as_double(0xfff0000000000000ULL);
        if (e > bv) { bv = e; bk = k; }
    }
    best[blockIdx.y * V + v] = bv;
    arg[blockIdx.y * V + v] = bk;
}''', 'gem_pair_best', options=('--fmad=false',))


def _device():
    return cp.cuda.Device(ggm.get_instance().default_gpu_id)


def on_gpu(a, device_id):
    """``a`` on GPU ``device_id``: itself if it is there, else a copy that is complete when this returns. A copy from
    another GPU is queued on the target GPU's stream, which waits neither for the work that wrote ``a`` on its own GPU
    nor stops that GPU's memory pool from handing ``a``'s memory out again once it is released; so wait for both
    (2 GPUs in one process, 2026-11-10: the DoG setup's gathers of its pair terms left the next cudaFree hanging, not so
    with CUDA_LAUNCH_BLOCKING=1)."""
    if a.device.id == device_id:
        return a
    with a.device:
        cp.cuda.get_current_stream().synchronize()
    with cp.cuda.Device(device_id):
        out = cp.array(a)
        cp.cuda.get_current_stream().synchronize()
    return out


def on_default_gpu(a):
    return on_gpu(a, ggm.get_instance().default_gpu_id)


def _keep_better(best, win, val, arg):
    better = val > best                                          # ties keep the earlier column, as argmax does
    return cp.where(better, val, best), cp.where(better, arg, win)


def search_precision(cfg):
    """The dtype of the grid search's products (config grid_search/@precision)."""
    return np.float32 if getattr(cfg, "search_precision", "float64") == "float32" else np.float64


def _as(a, dtype):
    return a if a.dtype == dtype else a.astype(dtype)


def one_amplitude_search(Y, fetch, num_columns, dtype=np.float64):
    """Best column (V,) and its score y . s' (V,) over the signal columns 0..num_columns, on the default GPU; the
    products in ``dtype`` (float32: the score is float32-rounded, the caller recomputes the winner's)."""
    with _device():
        V = Y.shape[1]
        width = max(1, BLOCK_BYTES // (8 * V))
        best, win = cp.full(V, -cp.inf), cp.zeros(V, dtype=cp.int64)
        Yt = _as(Y.T, dtype)
        for lo in range(0, num_columns, width):
            e = cp.ascontiguousarray(Yt @ _as(fetch(np.arange(lo, min(lo + width, num_columns))), dtype))
            _fold_argmax[e.dtype]((V,), (256,), (e, np.int64(e.shape[1]), np.int64(lo), best, win))
        return win, best


class PairPlan:
    """The grid points of a two-amplitude model in blocks, each with its regressors' unique signal columns, for
    ``two_amplitude_search``; built once per block width (host work over every grid point)."""

    def __init__(self, cols_1, cols_2, r, width):
        """cols_1, cols_2 (N,): each grid point's two signal columns; r (N,): their correlation, on the default GPU;
        width: unique signal columns per block (the GEMM's width)."""
        per_point = max(len(np.unique(np.concatenate([cols_1[:4096], cols_2[:4096]]))) / min(4096, len(cols_1)), 1e-3)
        step = max(1, int(width / per_point))
        self.blocks = []
        with _device():
            for lo in range(0, len(cols_1), step):
                hi = min(lo + step, len(cols_1))
                unique, inverse = np.unique(np.concatenate([cols_1[lo:hi], cols_2[lo:hi]]), return_inverse=True)
                local = cp.asarray(inverse.astype(np.int32))
                self.blocks.append((lo, hi, unique, local[:hi - lo], local[hi - lo:], r[lo:hi]))


def two_amplitude_search(Y, fetch, plan, second_sign, group=256, dtype=np.float64):
    """Best grid point (V,) and its score (V,) of a two-amplitude model (gem.core.two_amplitudes), on the default GPU;
    the projections in ``dtype`` (float32: as one_amplitude_search)."""
    with _device():
        V = Y.shape[1]
        best, win = cp.full(V, -cp.inf), cp.zeros(V, dtype=cp.int64)
        Yq = _as(Y, dtype)
        for lo, hi, unique, c, s, r in plan.blocks:
            Pt = cp.ascontiguousarray(_as(_as(fetch(unique), dtype).T @ Yq, np.float64))   # (unique columns, V)
            n = hi - lo
            groups = (n + group - 1) // group
            vals, args = cp.empty((groups, V)), cp.empty((groups, V), dtype=cp.int64)
            _pair_best(((V + 127) // 128, groups), (128,),
                       (Pt, c, s, r, np.int64(n), np.int64(V), np.int64(group), np.float64(second_sign), vals, args))
            g = cp.argmax(vals, axis=0)                                # first group on ties
            cols = cp.arange(V)
            best, win = _keep_better(best, win, vals[g, cols], args[g, cols] + lo)
        return win, best


def dots(Y, fetch, columns, chunk=1 << 16):
    """y_v . s for each set of signals ``fetch(cols)`` returns ([(T, len(cols))] on the default GPU), at the per-vertex
    signal columns ``columns`` (V, n; -1: none, gives 0): (k, V, n). Each unique column is fetched once, ``chunk``
    columns at a time; the bookkeeping over the (V, n) entries runs on the GPU (the staged search asks for millions)."""
    with _device():
        cols = cp.asarray(columns)
        flat = cp.flatnonzero(cols.ravel() >= 0)
        unique, inverse = cp.unique(cols.ravel()[flat], return_inverse=True)
        order = cp.argsort(inverse)
        bounds = cp.asnumpy(cp.searchsorted(inverse[order], cp.arange(0, len(unique) + chunk, chunk)))
        unique_host = cp.asnumpy(unique)
        if len(unique_host) == 0:                                      # nothing asked for: zeros, k from one column
            return cp.zeros((len(fetch(np.zeros(1, dtype=np.int64))),) + cols.shape)
        Yt, out = cp.ascontiguousarray(Y.T), None
        n = cols.shape[1]
        for i, start in enumerate(range(0, len(unique), chunk)):
            sets = fetch(unique_host[start:start + chunk])
            if out is None:
                out = cp.zeros((len(sets),) + cols.shape)
            entries = order[bounds[i]:bounds[i + 1]]
            v, u, at = flat[entries] // n, inverse[entries] - start, flat[entries]
            for k, S in enumerate(sets):
                out[k].ravel()[at] = _dot(Yt, cp.ascontiguousarray(S.T), v, u, np.int64(Y.shape[0]))
        return out


def batch_fetcher(batches):
    """``fetch(cols)`` over column-major signal batches (T, n_k) on any GPUs, as one (T, len(cols)) array on the default
    GPU; a contiguous ``cols`` is sliced, not gathered. Returns (fetch, number of columns)."""
    starts = np.cumsum([0] + [b.shape[1] for b in batches])

    def fetch(cols):
        cols = np.asarray(cols)
        # a range: slice each batch it crosses (every step checked: DoG's columns repeat and are not sorted, so the
        # ends alone can look like a range)
        if len(cols) and cols[-1] - cols[0] == len(cols) - 1 and np.all(np.diff(cols) == 1):
            lo, hi, parts = int(cols[0]), int(cols[-1]) + 1, []
            for k, b in enumerate(batches):
                a, z = max(lo, starts[k]), min(hi, starts[k + 1])
                if a < z:
                    with cp.cuda.Device(b.device.id):
                        part = cp.ascontiguousarray(b[:, a - starts[k]:z - starts[k]])
                    parts.append(on_default_gpu(part))
            with _device():
                return parts[0] if len(parts) == 1 else cp.concatenate(parts, axis=1)
        from gem.fitting.derivatives import take_columns
        return take_columns(batches, cols)

    return fetch, int(starts[-1])


def refine_bytes_per_vertex(prf_space, T):
    """Device memory per vertex of the fine fit and the scores at its neighbours (several (n, d + 1) and (n, coefficients)
    arrays per vertex), for sizing a Y-batch."""
    d = prf_space.num_total_dimensions
    n = 3 ** prf_space.num_spatial_dimensions * 3 ** prf_space.num_extra_dimensions
    return 8 * (8 * T + 8 * n * (d + 1) + 4 * n * (d + 1) * (d + 2) // 2)

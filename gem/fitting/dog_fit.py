"""Difference-of-Gaussians fit on the GPU, built entirely from the Gaussian basis.

A DoG grid point (x, y, sigma_c, sigma_s) is the pair of basis signals (x, y, sigma_c) and (x, y, sigma_s), so no
DoG signal is synthesized for the grid search or the fine fit: the scores come from the basis scores y . s' and
the correlation of each pair (gem.core.two_amplitudes). Only the refined estimates are synthesized, two Gaussians each.
"""
import numpy as np
import cupy as cp

from gem.core import two_amplitudes
from gem.core._xp import array_namespace
from gem.fitting.hpc_grid_fit import GridFit
from gem.signals.signal_synthesizer import SignalSynthesizer
from gem.utils.gem_gpu_manager import GemGpuManager as ggm

#: a DoG's second amplitude (the surround) is suppressive
SURROUND = -1


def pair_terms(s_c, s_s, ds_c, ds_s, xp=None):
    """r = s'_c . s'_s and its derivatives with respect to (x, y, sigma_c, sigma_s).

    s_c, s_s (..., T): the two signals; ds_c, ds_s (3, ..., T): their derivatives with respect to (x, y, sigma).
    Returns r (...) and dr (..., 4).
    """
    xp = xp or array_namespace(s_c, s_s)
    dot = lambda a, b: xp.sum(a * b, axis=-1)                                      # noqa: E731
    r = dot(s_c, s_s)
    dr = xp.stack([dot(ds_c[0], s_s) + dot(s_c, ds_s[0]), dot(ds_c[1], s_s) + dot(s_c, ds_s[1]),
                   dot(ds_c[2], s_s), dot(s_c, ds_s[2])], axis=-1)
    return r, dr


def neighbour_vectors(p_c, p_s, r, dp_c3, dp_s3, dr, xp=None):
    """[e, de/dx, de/dy, de/dsigma_c, de/dsigma_s] (..., 5) for the fine fit.

    p_c, p_s, r (...): projections and correlation; dp_c3, dp_s3 (..., 3): derivatives of p_c (centre signal)
    and p_s (surround signal) with respect to their Gaussian's (x, y, sigma); dr (..., 4) from pair_terms.
    """
    xp = xp or array_namespace(p_c, p_s, r)
    zero = xp.zeros_like(p_c)[..., None]
    dp_c = xp.concatenate([dp_c3, zero], axis=-1)                                   # sigma_s does not move s_c
    dp_s = xp.concatenate([dp_s3[..., :2], zero, dp_s3[..., 2:]], axis=-1)          # sigma_c does not move s_s
    e, _, _, de = two_amplitudes.score(p_c, p_s, r, dp_c, dp_s, dr, second_sign=SURROUND, xp=xp)
    return xp.concatenate([e[..., None], de], axis=-1)


class DoGFit:
    CHUNK = 1 << 16

    def __init__(self, dog_space, basis_space, basis_model, S_batches, dS_batches_list):
        self.basis_model = basis_model
        self.S, self.dS = S_batches, dS_batches_list
        self.batch_starts = np.cumsum([0] + [b.shape[1] for b in S_batches])
        self.centre_cols, self.surround_cols = self.basis_columns(dog_space, basis_space)
        with cp.cuda.Device(ggm.get_instance().default_gpu_id):
            self.centre_cols_gpu = cp.asarray(self.centre_cols)
            self.surround_cols_gpu = cp.asarray(self.surround_cols)
            self.r = cp.concatenate([cp.sum(self.take(self.S, self.centre_cols[i:i + self.CHUNK])
                                            * self.take(self.S, self.surround_cols[i:i + self.CHUNK]), axis=0)
                                     for i in range(0, len(self.centre_cols), self.CHUNK)])

    @staticmethod
    def basis_columns(dog_space, basis_space):
        """Basis column of each DoG point's centre and surround Gaussian (host int64 arrays)."""
        sig_c, sig_s = (np.asarray(d) for d in dog_space.extra_dimensions)
        sig_b = np.asarray(basis_space.extra_dimensions[0])
        xy, rest = np.divmod(dog_space.validated_full_indices, len(sig_c) * len(sig_s))
        i_c, i_s = np.divmod(rest, len(sig_s))
        valid_b = basis_space.validated_full_indices
        cols = [np.searchsorted(valid_b, xy * len(sig_b) + np.searchsorted(sig_b, s)) for s in (sig_c[i_c], sig_s[i_s])]
        return cols[0].astype(np.int64), cols[1].astype(np.int64)

    def take(self, batches, cols):
        """Columns ``cols`` (host ints) of column-major signal batches, as one (T, len(cols)) array on the default GPU."""
        cols = np.asarray(cols)
        with cp.cuda.Device(ggm.get_instance().default_gpu_id):
            out = cp.empty((batches[0].shape[0], len(cols)), dtype=cp.float64)
            batch = np.searchsorted(self.batch_starts, cols, side="right") - 1
            for b in np.unique(batch):
                sel = np.flatnonzero(batch == b)
                with cp.cuda.Device(batches[b].device.id):
                    part = batches[b][:, cp.asarray(cols[sel] - self.batch_starts[b])]
                out[:, cp.asarray(sel)] = cp.array(part)          # cp.array copies across devices
        return out

    def grid_search(self, P):
        """Winning DoG grid point (V,) and its score (V,) from the basis score matrix P (V, N_basis).

        Scored in chunks of DoG points sized so that each (V, chunk) temporary stays ~128 MB."""
        chunk = max(1024, (1 << 24) // max(1, P.shape[0]))
        return two_amplitudes.grid_search(P, self.centre_cols_gpu, self.surround_cols_gpu, self.r,
                                         second_sign=SURROUND, chunk=chunk, xp=cp)

    def neighbour_vectors(self, Y, P, columns):
        """[e, de/dtheta] (V, n, 5) at the DoG grid points ``columns`` (V, n; -1 = no neighbour)."""
        valid = columns >= 0
        c0 = np.where(valid, columns, 0)
        cb, sb = self.centre_cols[c0], self.surround_cols[c0]
        rows = cp.arange(P.shape[0])[:, None]
        p_c, p_s = P[rows, cp.asarray(cb)], P[rows, cp.asarray(sb)]
        dp_c, dp_s = (cp.moveaxis(GridFit.accumulate_derivative_neighbour_terms(Y, self.dS, np.where(valid, c, -1)), 0, -1)
                      for c in (cb, sb))
        pairs, inverse = np.unique(np.stack([cb[valid], sb[valid]]), axis=1, return_inverse=True)
        r_u, dr_u = [], []
        for i in range(0, pairs.shape[1], self.CHUNK // 8):
            uc, us = pairs[0, i:i + self.CHUNK // 8], pairs[1, i:i + self.CHUNK // 8]
            ds_c = cp.stack([self.take(d, uc).T for d in self.dS])
            ds_s = cp.stack([self.take(d, us).T for d in self.dS])
            r, dr = pair_terms(self.take(self.S, uc).T, self.take(self.S, us).T, ds_c, ds_s, xp=cp)
            r_u.append(r)
            dr_u.append(dr)
        r = cp.zeros(columns.shape)
        dr = cp.zeros(columns.shape + (4,))
        flat = cp.asarray(np.flatnonzero(valid))
        r.ravel()[flat] = cp.concatenate(r_u)[cp.asarray(inverse.ravel())]
        dr.reshape(-1, 4)[flat] = cp.concatenate(dr_u)[cp.asarray(inverse.ravel())]
        return neighbour_vectors(p_c, p_s, r, dp_c, dp_s, dr, xp=cp)

    def score_at(self, Y, O_gpu, params, stimulus, cfg):
        """Score (V,) and surround/centre amplitude ratio (V,) of DoG estimates ``params`` (V, 4, host).

        The ratio is in data units, for peak-1 Gaussians: the surround amplitude over the centre amplitude
        (negative for a suppressive surround, 0 where the centre alone fits best).
        """
        (s_c, n_c), (s_s, n_s) = (self._unit_signals(params[:, cols], O_gpu, stimulus, cfg) for cols in ([0, 1, 2], [0, 1, 3]))
        e, b_c, b_s, _ = two_amplitudes.score(cp.sum(Y * s_c, 0), cp.sum(Y * s_s, 0), cp.sum(s_c * s_s, 0),
                                             second_sign=SURROUND, xp=cp)
        return e, (b_s / n_s) / (b_c / n_c)

    def _unit_signals(self, points, O_gpu, stimulus, cfg):
        batches = SignalSynthesizer.compute_signals_batches(np.ascontiguousarray(points), None, self.basis_model, stimulus, None, cfg=cfg)
        with cp.cuda.Device(ggm.get_instance().default_gpu_id):
            raw = O_gpu @ cp.concatenate([cp.array(b) for b in batches], axis=0).T
            norm = cp.sqrt(cp.sum(raw ** 2, axis=0))
            return raw / norm, norm

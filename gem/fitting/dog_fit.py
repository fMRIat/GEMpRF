"""Difference-of-Gaussians fit on the GPU, built entirely from the Gaussian basis.

A DoG grid point (x, y, sigma_c, sigma_s) is the pair of basis signals (x, y, sigma_c) and (x, y, sigma_s), so no
DoG signal is synthesized for the grid search or the fine fit: the scores come from the basis scores y . s' and
the correlation of each pair (gem.core.dog). Only the refined estimates are synthesized, two Gaussians each.
"""
import numpy as np
import cupy as cp

from gem.core import dog
from gem.fitting.hpc_grid_fit import GridFit
from gem.signals.signal_synthesizer import SignalSynthesizer
from gem.utils.gem_gpu_manager import GemGpuManager as ggm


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
        return dog.grid_search(P, self.centre_cols_gpu, self.surround_cols_gpu, self.r, chunk=chunk, xp=cp)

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
            r, dr = dog.pair_terms(self.take(self.S, uc).T, self.take(self.S, us).T, ds_c, ds_s, xp=cp)
            r_u.append(r)
            dr_u.append(dr)
        r = cp.zeros(columns.shape)
        dr = cp.zeros(columns.shape + (4,))
        flat = cp.asarray(np.flatnonzero(valid))
        r.ravel()[flat] = cp.concatenate(r_u)[cp.asarray(inverse.ravel())]
        dr.reshape(-1, 4)[flat] = cp.concatenate(dr_u)[cp.asarray(inverse.ravel())]
        return dog.neighbour_vectors(p_c, p_s, r, dp_c, dp_s, dr, xp=cp)

    def score_at(self, Y, O_gpu, params, stimulus, cfg):
        """Score (V,) and surround/centre amplitude ratio (V,) of DoG estimates ``params`` (V, 4, host).

        The ratio is in data units, for peak-1 Gaussians: the surround amplitude over the centre amplitude
        (negative for a suppressive surround, 0 where the centre alone fits best).
        """
        (s_c, n_c), (s_s, n_s) = (self._unit_signals(params[:, cols], O_gpu, stimulus, cfg) for cols in ([0, 1, 2], [0, 1, 3]))
        e, b_c, b_s, _ = dog.score(cp.sum(Y * s_c, 0), cp.sum(Y * s_s, 0), cp.sum(s_c * s_s, 0), xp=cp)
        return e, (b_s / n_s) / (b_c / n_c)

    def _unit_signals(self, points, O_gpu, stimulus, cfg):
        batches = SignalSynthesizer.compute_signals_batches(np.ascontiguousarray(points), None, self.basis_model, stimulus, None, cfg=cfg)
        with cp.cuda.Device(ggm.get_instance().default_gpu_id):
            raw = O_gpu @ cp.concatenate([cp.array(b) for b in batches], axis=0).T
            norm = cp.sqrt(cp.sum(raw ** 2, axis=0))
            return raw / norm, norm

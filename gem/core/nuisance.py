"""Nuisance basis and projection.

GEM removes low-frequency drift by projecting the ``2*nDCT + 1`` cosines
``cos(f * linspace(0, 2pi, T))``, ``f = 0, 0.5, ..., nDCT``, out of the model signals and the data
(`gem.signals.orthogonalization_matrix.OrthoMatrix`). This module builds the same basis for any backend,
and accepts any other nuisance design (e.g. prfmodel's ``AdditiveRegressors`` columns) as well.
"""
import numpy as np

from ._xp import array_namespace


def dct_basis(num_frames, nDCT):
    """(T, 2*nDCT+1) orthonormal basis, sign fixed so the first entry is positive (as GEM)."""
    tc = np.linspace(0.0, 2.0 * np.pi, num_frames)[:, None]
    trends = np.cos(tc.dot(np.arange(0, nDCT + 0.5, 0.5)[None, :]))
    q, _ = np.linalg.qr(trends)
    return q * np.sign(q[0, 0])


def orthonormal_basis(design, xp=None):
    """Orthonormal basis (T, r) of the column span of a (T, m) nuisance design."""
    xp = xp or array_namespace(design)
    q, r = xp.linalg.qr(xp.asarray(design, dtype=xp.float64))
    keep = xp.abs(xp.diagonal(r)) > 1e-12 * xp.abs(r).max()
    return q[:, keep]


def project_out(signals, Q, xp=None):
    """Remove span(Q) from signals (..., T): x - (x Q) Q^T, without forming the T x T projector."""
    xp = xp or array_namespace(signals, Q)
    return signals - (signals @ Q) @ Q.T


def normalise(signals, xp=None, eps=1e-300):
    """Unit-norm along the last axis; returns (normalised, norms)."""
    xp = xp or array_namespace(signals)
    norms = xp.sqrt(xp.sum(signals ** 2, axis=-1))
    return signals / xp.maximum(norms, eps)[..., None], norms

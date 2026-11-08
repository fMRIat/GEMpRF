"""GEM's fine fit: a least-squares quadratic around each vertex's grid winner, solved for its maximum.

Per Y-batch the run asks for the winners' neighbourhoods (``get_neighbour_columns``), gathers the score
and its gradient there (GridFit), and hands both back to ``get_refined_fit_results``, which fits
e(theta) = theta^T A theta + b^T theta + c to them and returns the stationary point (gem.core.quadratic_refine).

Everything is computed for the batch's winners only. Until 2026-11 the neighbourhoods and the
pseudo-inverse of every grid point's design matrix were precomputed at setup (~27 s and ~8 GB on a
942k-point grid, and only possible for exactly three parameters). The fit is now done in coordinates
centred on the winner, which is the same quadratic but far better conditioned.
"""
import numpy as np
import cupy as cp

from gem.core import quadratic_refine
from gem.space.PRFSpace import PRFSpace


class RefineFit:

    @classmethod
    def _as_host_indices(cls, best_fit_proj):
        return cp.asnumpy(best_fit_proj) if isinstance(best_fit_proj, cp.ndarray) else np.asarray(best_fit_proj)

    @classmethod
    def get_neighbour_columns(cls, prf_space: PRFSpace, best_fit_proj):
        """Columns of the error/derivative matrices that the refinement will read.

        Returns a host (num_Y_signals, max_neighbours) int array of validated-grid column indices for
        the neighbourhood of each y-signal's winning grid point, padded with -1.
        """
        return prf_space.neighbour_columns(cls._as_host_indices(best_fit_proj))

    @classmethod
    def get_refined_fit_results(cls, prf_space: PRFSpace, best_fit_proj, refine_input_vecs, neighbour_columns):
        """Solve the local quadratic for every y-signal.

        ``refine_input_vecs`` is (num_Y_signals, max_neighbours, num_params + 1): the score and its
        gradient, gathered at ``neighbour_columns`` by GridFit; (..., 1) for a model without derivatives. Runs on the side ``refine_input_vecs``
        lives on (NumPy or CuPy) and returns (num_Y_signals, num_params) refined parameters there.
        """
        on_gpu = isinstance(refine_input_vecs, cp.ndarray)
        xp = (np, cp)[on_gpu]
        points_all = prf_space.multi_dim_points_gpu if on_gpu else prf_space.multi_dim_points_cpu

        columns = xp.asarray(neighbour_columns)
        mask = columns >= 0
        points = points_all[xp.where(mask, columns, 0)]                           # (V, n, d)
        centre = points_all[xp.asarray(cls._as_host_indices(best_fit_proj))]      # (V, d)

        gradients = refine_input_vecs[..., 1:] if refine_input_vecs.shape[-1] > 1 else None    # None: values only
        out = quadratic_refine.solve(points, refine_input_vecs[..., 0], gradients, mask=mask, center=centre, xp=xp)
        return out["theta"]

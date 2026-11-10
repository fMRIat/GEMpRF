# -*- coding: utf-8 -*-
"""

Created on Mon Feb 19 16:08:11 2024

"@Author  :   Siddharth Mittal",
"@Version :   1.0",
"@Contact :   siddharth.mittal@meduniwien.ac.at",
"@License :   (C)Copyright 2024, Siddharth Mittal",
"@Desc    :   None",
        
"""

import itertools
import numpy as np
import cupy as cp
# from sklearn.neighbors import KDTree
from numba_kdtree import KDTree
from typing import Callable

from gem.utils.gem_gpu_manager import GemGpuManager as ggm

################################---------------------------------PRFSPACE CLASS---------------------------------################################
class PRFSpace:
    """
    Represents a class for handling PRF (Population Receptive Field) points.

    Args:
        points_xy (numpy.ndarray): Array of XY points.
        additional_dimensions (list): List of additional dimensions.

    Attributes:
        kdtree (scipy.spatial.KDTree): KDTree for efficient nearest neighbor search.
        extra_dimensions (list): List of additional dimensions.
        num_extra_dimensions (int): Number of additional dimensions.
        num_total_dimensions (int): Total number of dimensions.
        num_spatial_dimensions (int): Number of spatial dimensions (i.e., dimensions of XY plane).

    Properties:
        points_xy (numpy.ndarray): Array of XY points.
        multi_dim_points_cpu / multi_dim_points_gpu: the validated grid (x, y, extra dimensions...).

    Methods:
        convert_spatial_to_multidim(): Builds the full grid (xy points x every extra-dimension combination).
        keep_validated_sampling_points(fn): Keeps only the points the model accepts.
        neighbour_columns(winners): The refine's neighbourhood of given grid points, computed on demand.
    """
    
    def __init__(self, points_xy : np.ndarray, additional_dimensions : tuple):
        self._points_xy = points_xy
        # # self.kdtree = KDTree(points_xy, leaf_size=30, metric='euclidean') # NOTE: orginal KDTree
        self.kdtree = KDTree(points_xy, leafsize=30) # Numba compatible KDTree
        self.extra_dimensions = additional_dimensions
        self.num_extra_dimensions = len(self.extra_dimensions)
        self.num_total_dimensions = points_xy.shape[1] + len(additional_dimensions)
        self.num_spatial_dimensions = points_xy.shape[1] # i.e. the dimensions of XY plane i.e. 2
        # self.__multi_dim_points_arr_cpu = []
        self.__all_multi_dim_points_arr_cpu = None # these are possible multi-dimensional points WITHOUT validation

        # NOTE: Validation of multi-dimensional points. None until keep_validated_sampling_points() is
        # called, which means every grid point is valid.
        self.__validated_multidim_indices = None
        self._reset_derived()

        self.__grid_steps = None  # cached per-dimension grid spacing (see get_grid_steps)

    @property
    def points_xy(self):
        """
        Array of XY points.

        Returns:
            numpy.ndarray: Array of XY points.
        """
        return self._points_xy
    
    @property
    def multi_dim_points_cpu(self)->np.ndarray:
        """
        Get the multi-dimensional points array allocated on CPU.

        Returns:
            numpy.ndarray: The multi-dimensional points array.
        """
        if self._points_cpu is None:
            self._points_cpu = (self.__all_multi_dim_points_arr_cpu if self.__validated_multidim_indices is None
                                else self.__all_multi_dim_points_arr_cpu[self.__validated_multidim_indices])
        return self._points_cpu
    
    @property
    def multi_dim_points_gpu(self)->cp.ndarray:
        """
        Get the multi-dimensional points array allocated on GPU.

        Returns:
            cupy.ndarray: The multi-dimensional points array.
        """
        if self._points_gpu is None:
            self._points_gpu = ggm.get_instance().execute_cupy_func_on_default(cp.asarray, cupy_func_args=(self.multi_dim_points_cpu,))
        return self._points_gpu

    def _reset_derived(self):
        """Forget what is derived from the grid and its validation; rebuilt on first use. The validated points used to
        be gathered from the full grid on every access, several times per Y-batch: 268 MB per access for CSS on
        coimbra24's grid (2026-11-10: 30 s per input), 3.5 GB for DN."""
        self._points_cpu = self._points_gpu = self._full_to_validated = self._full_to_validated_gpu = None
        self._neighbour_lookup = None

    @property
    def full_to_validated(self) -> np.ndarray:
        """Validated-grid column of every full-grid point (-1: not validated)."""
        if self._full_to_validated is None:
            self._full_to_validated = np.full(len(self.__all_multi_dim_points_arr_cpu), -1, dtype=np.int64)
            self._full_to_validated[self.validated_full_indices] = np.arange(len(self.validated_full_indices))
        return self._full_to_validated
    
    def get_grid_steps(self)->np.ndarray:
        """
        Per-dimension spacing between adjacent grid points, in the column order of
        ``multi_dim_points_cpu`` (i.e. [x, y, sigma, ...]).

        Computed once (cached) as the median of the diffs between the sorted unique
        values of each column. This is exact for the default uniform ``linspace`` grids
        and robust to a non-uniform / file-defined sigma grid.

        Returns:
            numpy.ndarray: 1-D array of length ``num_total_dimensions`` with the grid step
            of each dimension. A dimension with a single unique value yields a step of 0.
        """
        if self.__grid_steps is not None:
            return self.__grid_steps

        steps = [float(np.median(np.diff(a))) if a.size > 1 else 0.0 for a in self.get_grid_axes()]
        self.__grid_steps = np.array(steps, dtype=np.float64)
        return self.__grid_steps

    def get_grid_axes(self):
        """Sorted unique grid values per dimension ([x, y, extra dimensions...]), from the small 1-D generators
        (spatial x/y columns + each extra dimension), NOT from a full copy of the multi-dim point cloud."""
        return ([np.unique(np.asarray(self.points_xy[:, col]).ravel()) for col in range(self.points_xy.shape[1])]
                + [np.unique(np.asarray(dim).ravel()) for dim in self.extra_dimensions])

    @staticmethod
    def make_extra_dimensions(*args):
        """
        Create extra dimensions based on the given arguments.

        Args:
            *args: Variable number of arguments.

        Returns:
            Tuple: A tuple containing the input arguments.

        """
        return args

    def convert_spatial_to_multidim(self):
        """
        Converts spatial points to multidimensional points.

        Returns:
            numpy.ndarray: Array of multidimensional points.
        """
        # every xy point crossed with every combination of the extra dimensions, xy-major and the extra dimensions in C
        # order (the last fastest). This was a Python loop over all grid points: seconds for a Gaussian grid, but ~22M
        # iterations for a CSS and ~133M for an elliptical grid on a 301^2 real-data grid (2026-11-08).
        extra = np.stack(np.meshgrid(*[np.asarray(d, dtype=np.float64) for d in self.extra_dimensions], indexing="ij"),
                         axis=-1).reshape(-1, len(self.extra_dimensions))
        points = np.empty((len(self.points_xy) * len(extra), self.num_total_dimensions), dtype=np.float64)
        points[:, :self.num_spatial_dimensions] = np.repeat(np.asarray(self.points_xy, dtype=np.float64), len(extra), axis=0)
        points[:, self.num_spatial_dimensions:] = np.tile(extra, (len(self.points_xy), 1))
        self.__all_multi_dim_points_arr_cpu = points
        self._reset_derived()
        return self.__all_multi_dim_points_arr_cpu

    def neighbour_columns(self, winners, num_neighbors: int = None) -> np.ndarray:
        """Neighbourhood of each winning grid point, computed on demand for these points only.

        ``winners`` are indices into ``multi_dim_points_cpu`` (the validated grid). Returns a host
        (len(winners), num_neighbors * 3**num_extra_dimensions) int64 array of validated-grid indices
        (``num_neighbors`` defaults to 3**num_spatial_dimensions),
        padded with -1 where a neighbour falls outside the grid or was not validated.

        The neighbourhood is GEM's: the ``num_neighbors`` nearest xy grid points (KD-tree, so custom,
        irregular xy grids work), crossed with the -1/0/+1 index steps along every extra dimension. It
        used to be precomputed for every grid point at setup (and the refine's pseudo-inverse with it):
        ~27 s and ~8 GB on a 942k-point grid, and infeasible for grids with more extra dimensions.

        NOTE: extra-dimension indices are flattened in C order, the order convert_spatial_to_multidim
        builds the grid in. The former precompute used Fortran order (multidim2flatIdx), which agrees
        only while there is a single extra dimension.
        """
        if num_neighbors is None:
            num_neighbors = 3 ** self.num_spatial_dimensions    # 3 x 3 block in 2-D, 3 positions in 1-D
        if getattr(self, "_neighbour_lookup", None) is None or self._neighbour_lookup[0] != num_neighbors:
            _, xy_nn, _ = self.kdtree.query(self.points_xy, k=num_neighbors)
            validated, full_to_validated = self.validated_full_indices.astype(np.int64), self.full_to_validated
            shape_extra = tuple(len(dim) for dim in self.extra_dimensions)
            offsets = np.array(list(itertools.product((-1, 0, 1), repeat=len(shape_extra))), dtype=np.int64)
            self._neighbour_lookup = (num_neighbors, np.asarray(xy_nn, dtype=np.int64).reshape(len(self.points_xy), -1),
                                      validated, full_to_validated, shape_extra, offsets)
        _, xy_nn, validated, full_to_validated, shape_extra, offsets = self._neighbour_lookup

        full = validated[np.asarray(winners, dtype=np.int64).ravel()]
        per_xy = int(np.prod(shape_extra)) if shape_extra else 1
        xy_row, extra_flat = np.divmod(full, per_xy)
        if shape_extra:
            extra_idx = np.stack(np.unravel_index(extra_flat, shape_extra), axis=1)            # (W, k)
            cand = extra_idx[:, None, :] + offsets[None, :, :]                                   # (W, 3^k, k)
            inside = np.all((cand >= 0) & (cand < np.asarray(shape_extra)), axis=2)            # (W, 3^k)
            cand_flat = np.ravel_multi_index(tuple(np.moveaxis(np.clip(cand, 0, np.asarray(shape_extra) - 1), 2, 0)),
                                             shape_extra)                                        # (W, 3^k)
        else:
            inside = np.ones((len(full), 1), dtype=bool)
            cand_flat = np.zeros((len(full), 1), dtype=np.int64)
        neighbours_full = xy_nn[xy_row][:, :, None] * per_xy + cand_flat[:, None, :]          # (W, nn, 3^k)
        columns = full_to_validated[neighbours_full]
        columns = np.where(inside[:, None, :], columns, -1)
        return columns.reshape(len(full), -1)

    def _xy_lattice(self):
        """Lattice position of every xy point and the xy row at each lattice cell (-1: none), computed once."""
        if getattr(self, "_lattice", None) is None:
            steps = self.get_grid_steps()[:self.points_xy.shape[1]]
            origin = self.points_xy.min(axis=0)
            lattice = np.rint((self.points_xy - origin) / np.where(steps > 0, steps, 1.0)).astype(np.int64)
            if not np.allclose(origin + lattice * steps, self.points_xy, atol=1e-6 * max(1.0, steps.max())):
                raise NotImplementedError("staged search needs a regular xy grid")
            row_at = np.full(tuple(lattice.max(axis=0) + 1), -1, dtype=np.int64)
            row_at[tuple(lattice.T)] = np.arange(len(lattice))
            self._lattice = (lattice, row_at)
        return self._lattice

    def window_columns(self, xy_rows, first_axis_idx, window, xp=np):
        """Candidates of GEM's staged search: for each (xy row, index on the first extra axis), the validated columns
        of the grid points within +-``window`` grid steps in x, y and on the first extra axis, crossed with every value
        of the other extra axes. Returns a (len(xy_rows), m) int64 array padded with -1 (outside the grid, or not
        validated), on the host or (``xp`` CuPy) on the current GPU. The xy points must form a regular lattice (GEM's
        default grid). On the host this was ~3 s per batch on coimbra24's elliptical grid (2026-11-10)."""
        lattice, row_at = (xp.asarray(a) for a in self._xy_lattice())
        shape_xy = np.array(row_at.shape)
        shape_extra = tuple(len(dim) for dim in self.extra_dimensions)
        centres, k = xp.asarray(first_axis_idx).reshape(-1, 1), 1
        # a window wider than the grid is the whole grid: cap it, or the candidate arrays grow with the window
        w_xy = min(window, int(shape_xy.max()) - 1)
        offsets = xp.asarray(list(itertools.product(range(-w_xy, w_xy + 1), repeat=lattice.shape[1])), dtype=np.int64)
        cell = lattice[xp.asarray(xy_rows)][:, None, :] + offsets[None]                          # (V, O, dims)
        inside = xp.all((cell >= 0) & (cell < xp.asarray(shape_xy)), axis=2)
        clipped = xp.clip(cell, 0, xp.asarray(shape_xy - 1))
        rows = xp.where(inside, row_at[tuple(clipped[..., j] for j in range(lattice.shape[1]))], -1)   # (V, O)

        # the first extra axis: +-w steps around the centre; the other axes: every value. Flat extra index: the
        # C-order strides of the extra axes (ravel_multi_index, written out for NumPy and CuPy alike)
        strides = np.cumprod((1,) + shape_extra[:0:-1])[::-1]
        steps_k = xp.asarray(list(itertools.product(*(range(-min(window, n - 1), min(window, n - 1) + 1)
                                                      for n in shape_extra[:k]))), dtype=np.int64)     # (A, k)
        idx = centres[:, None, :] + steps_k[None]                                                     # (V, A, k)
        first_ok = xp.all((idx >= 0) & (idx < xp.asarray(shape_extra[:k])), axis=2)                   # (V, A)
        idx = xp.clip(idx, 0, xp.asarray(shape_extra[:k]) - 1)
        rest = np.array(list(itertools.product(*(range(n) for n in shape_extra[k:]))), dtype=np.int64).reshape(-1, len(shape_extra) - k)
        extra = (idx * xp.asarray(strides[:k])).sum(axis=2)[:, :, None] + xp.asarray(rest @ strides[k:])[None, None, :]
        full = rows[:, :, None, None] * int(np.prod(shape_extra)) + extra[:, None, :, :]         # (V, O, A, R)
        full_to_validated = self.full_to_validated if xp is np else self.full_to_validated_gpu
        ok = (rows >= 0)[:, :, None, None] & first_ok[:, None, :, None]
        columns = xp.where(ok, full_to_validated[xp.where(ok, full, 0)], -1)
        return columns.reshape(len(rows), -1)

    @property
    def full_to_validated_gpu(self):
        """full_to_validated on the default GPU (the staged search's candidate windows)."""
        if self._full_to_validated_gpu is None:
            self._full_to_validated_gpu = ggm.get_instance().execute_cupy_func_on_default(cp.asarray, cupy_func_args=(self.full_to_validated,))
        return self._full_to_validated_gpu

    # validate the multi-dimensional points (e.g. in case of DoG model, sigma2 should be greater than sigma1)
    @property
    def validated_full_indices(self) -> np.ndarray:
        """Position of every validated point in the full grid (xy-major, extra dimensions in C order)."""
        if self.__validated_multidim_indices is None:
            return np.arange(len(self.__all_multi_dim_points_arr_cpu))
        return np.asarray(self.__validated_multidim_indices)

    def keep_points(self, mask) -> None:
        """Keep only the grid points where ``mask`` (one bool per point of multi_dim_points_cpu) is True."""
        self.__validated_multidim_indices = self.validated_full_indices[np.asarray(mask, dtype=bool)]
        self._reset_derived()

    def keep_validated_sampling_points(self, validation_function: Callable)->None:
        """
        Extracts validated sampling points and updates the original multi-dimensional points array to keep ONLY the validated points 
        (i.e., checks that the pRF point fulfills the requirement of the selected model).

        Args:
            validation_function (Callable): A function that validates the sampling points. This is varies based on the selected pRF model.

        Returns:
            numpy.ndarray: Array of validated sampling points.
        """
        #self.__multi_dim_points_arr_cpu = validation_function(self.__multi_dim_points_arr_cpu) # update the computed multi-dimensional points array
        self.__validated_multidim_indices = validation_function(self.__all_multi_dim_points_arr_cpu) # update the computed multi-dimensional points array
        self._reset_derived()  # everything derived maps into the validated grid: rebuild after validation

        return self.__validated_multidim_indices

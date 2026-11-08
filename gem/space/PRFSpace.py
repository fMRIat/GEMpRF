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
        self.__multi_dim_points_arr_gpu = None

        # NOTE: Validation of multi-dimensional points. None until keep_validated_sampling_points() is
        # called, which means every grid point is valid.
        self.__validated_multidim_indices = None
        self._neighbour_lookup = None  # built by neighbour_columns() on first use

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
        if self.__validated_multidim_indices is None:
            return self.__all_multi_dim_points_arr_cpu

        return self.__all_multi_dim_points_arr_cpu[self.__validated_multidim_indices]
    
    @property
    def multi_dim_points_gpu(self)->cp.ndarray:
        """
        Get the multi-dimensional points array allocated on GPU.

        Returns:
            cupy.ndarray: The multi-dimensional points array.
        """
        if self.__multi_dim_points_arr_gpu is None:
            self.__multi_dim_points_arr_gpu = ggm.get_instance().execute_cupy_func_on_default(cp.asarray, cupy_func_args=(self.__all_multi_dim_points_arr_cpu,))

        if self.__validated_multidim_indices is None:
            return self.__multi_dim_points_arr_gpu

        return self.__multi_dim_points_arr_gpu[self.__validated_multidim_indices]    
    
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
        num_replications_per_extra_dimension = np.array([len(dim) for dim in self.extra_dimensions])
        num_multi_dim_points_per_xy_point = np.prod(num_replications_per_extra_dimension)
        self.__all_multi_dim_points_arr_cpu = np.zeros((len(self.points_xy) * num_multi_dim_points_per_xy_point, self.num_total_dimensions), dtype=np.float64)

        for point_idx in range(len(self.points_xy)):
            current_point_xy = self.points_xy[point_idx]
            total_replications = np.prod(num_replications_per_extra_dimension)
            current_point_replications = np.zeros((total_replications, self.num_total_dimensions))
            counter = 0

            # Nested loops to generate all combinations of extra dimension indices
            dim_indices = [0] * len(self.extra_dimensions)
            for i in range(total_replications):
                for j in range(len(self.extra_dimensions)):
                    dim_indices[j] = (i // np.prod(num_replications_per_extra_dimension[j+1:])) % num_replications_per_extra_dimension[j]

                # Fill the replicated points
                current_point_replications[counter, :self.num_spatial_dimensions] = current_point_xy
                current_point_replications[counter, self.num_spatial_dimensions:] = [self.extra_dimensions[k][dim_indices[k]] for k in range(len(self.extra_dimensions))]
                counter += 1
            self.__all_multi_dim_points_arr_cpu[point_idx * num_multi_dim_points_per_xy_point : (point_idx + 1) * num_multi_dim_points_per_xy_point] = current_point_replications
                    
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
            num_all = len(self.__all_multi_dim_points_arr_cpu)
            validated = (np.arange(num_all) if self.__validated_multidim_indices is None
                         else np.asarray(self.__validated_multidim_indices, dtype=np.int64))
            full_to_validated = np.full(num_all, -1, dtype=np.int64)
            full_to_validated[validated] = np.arange(len(validated))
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

    def window_columns(self, xy_rows, first_axis_idx, window) -> np.ndarray:
        """Candidates of GEM's staged search: for each (xy row, index on the first extra axis), the validated columns
        of the grid points within +-``window`` grid steps in x, y and on the first extra axis, crossed with every value
        of the other extra axes. Returns a host (len(xy_rows), m) int64 array padded with -1 (outside the grid, or not
        validated). The xy points must form a regular lattice (GEM's default grid)."""
        steps = self.get_grid_steps()[:self.points_xy.shape[1]]
        origin = self.points_xy.min(axis=0)
        lattice = np.rint((self.points_xy - origin) / np.where(steps > 0, steps, 1.0)).astype(np.int64)
        if not np.allclose(origin + lattice * steps, self.points_xy, atol=1e-6 * max(1.0, steps.max())):
            raise NotImplementedError("staged search needs a regular xy grid")
        shape_xy = lattice.max(axis=0) + 1
        row_at = np.full(tuple(shape_xy), -1, dtype=np.int64)
        row_at[tuple(lattice.T)] = np.arange(len(lattice))
        shape_extra = tuple(len(dim) for dim in self.extra_dimensions)
        centres, k = np.asarray(first_axis_idx).reshape(-1, 1), 1
        # a window wider than the grid is the whole grid: cap it, or the candidate arrays grow with the window
        w_xy = min(window, int(shape_xy.max()) - 1)
        offsets = np.array(list(itertools.product(range(-w_xy, w_xy + 1), repeat=lattice.shape[1])), dtype=np.int64)
        cell = lattice[np.asarray(xy_rows)][:, None, :] + offsets[None]                          # (V, O, dims)
        inside = np.all((cell >= 0) & (cell < shape_xy), axis=2)
        rows = np.where(inside, row_at[tuple(np.moveaxis(np.clip(cell, 0, shape_xy - 1), 2, 0))], -1)   # (V, O)

        # the first extra axis: +-w steps around the centre; the other axes: every value
        steps_k = np.array(list(itertools.product(*(range(-min(window, n - 1), min(window, n - 1) + 1)
                                                    for n in shape_extra[:k]))), dtype=np.int64)       # (A, k)
        idx = centres[:, None, :] + steps_k[None]                                                     # (V, A, k)
        first_ok = np.all((idx >= 0) & (idx < np.asarray(shape_extra[:k])), axis=2)                   # (V, A)
        idx = np.clip(idx, 0, np.asarray(shape_extra[:k]) - 1)
        rest = np.array(list(itertools.product(*(range(n) for n in shape_extra[k:]))), dtype=np.int64).reshape(-1, len(shape_extra) - k)
        extra = np.ravel_multi_index((*(idx[:, :, None, j] for j in range(k)), *(r[None, None, :] for r in rest.T)), shape_extra)
        per_xy = int(np.prod(shape_extra))
        full = rows[:, :, None, None] * per_xy + extra[:, None, :, :]                             # (V, O, A, R)
        validated = self.validated_full_indices
        full_to_validated = np.full(len(self.__all_multi_dim_points_arr_cpu), -1, dtype=np.int64)
        full_to_validated[validated] = np.arange(len(validated))
        ok = (rows >= 0)[:, :, None, None] & first_ok[:, None, :, None]
        columns = np.where(ok, full_to_validated[np.where(ok, full, 0)], -1)
        return columns.reshape(len(rows), -1)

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
        self._neighbour_lookup = None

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
        self._neighbour_lookup = None  # neighbour_columns() maps into the validated grid: rebuild after validation

        return self.__validated_multidim_indices

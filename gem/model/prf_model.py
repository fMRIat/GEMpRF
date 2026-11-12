# -*- coding: utf-8 -*-
"""
Created on Tue Feb 20 11:14:23 2024

"@Author  :   Siddharth Mittal",
"@Version :   1.0",
"@Contact :   siddharth.mittal@meduniwien.ac.at",
"@License :   (C)Copyright 2024, Medical University of Vienna",
"@Desc    :   None",
        
"""
import abc
import cupy as cp
import numpy as np
from typing import List
from enum import Enum


import gem.model.selected_prf_model as SelectedPRFModel
import gem.space.PRFSpace as PRFSpace
import gem.model.prf_stimulus as Stimulus

class PRFModel(metaclass=abc.ABCMeta):
    """Base class of the pRF models.

    Besides the abstract interface below, a model tells the generic fitting machinery how to treat its
    parameter columns. The defaults describe the 2-D Gaussian (x, y, sigma); other models override them.
    A new model is one subclass plus one line in gem.model.registry: it declares its config name, its grid
    (spatial_points, grid_axes), how many linear amplitudes the fit solves, and which signals it is computed
    from (signal_models); the fit pipeline (GEMpRFAnalysis.get_pRF_estimations) is the same for every model.
    """

    #: the model's name in the config (pRF_model_details/model); gem.model.registry maps it to the class
    config_name = None
    #: linear amplitudes solved per vertex: 1 (score y . s') or 2 (gem.core.two_amplitudes with ``second_sign``)
    linear_amplitudes = 1
    #: sign the second amplitude must have (two-amplitude models; -1: subtracted, as a DoG surround)
    second_sign = None
    #: results field for the second / first amplitude ratio (two-amplitude models)
    amplitude_ratio_output = None
    #: parameter columns that shape only the second regressor: undefined where its fitted amplitude is 0 (the sign rule
    #: fell back to the first regressor alone), so they are written as NaN there
    second_amplitude_columns = ()
    #: False for a model without derived derivatives: no derivative signals, the fine fit uses the score values alone
    has_derivatives = True
    #: whether refine_fitting/@derivatives="auto" gives the fine fit derivative signals; False where the simulated
    #: recovery is as good or better from the neighbour scores alone (an explicit mode in the config overrides it)
    auto_derivatives = True
    #: True for a model that may use the staged search (config staged_search; gem.fitting.staged_fit): its first extra
    #: axis is a pRF size, so a Gaussian search over (positions x those sizes) seeds it
    stageable = False

    #: dimensions of the pRF centre (2: x, y; 1: a position on a 1-D stimulus axis)
    num_spatial_dimensions = 2
    #: parameter columns that are sizes: the model is even in them, so they are stored as magnitudes
    size_columns = (2,)
    #: grid-fallback reason bit name for each parameter column (see GEMpRFAnalysis.FALLBACK_REASON_BITS)
    fallback_axis_bits = ("x_too_far", "y_too_far", "sigma_too_far")
    #: results-file field for each output column (to_output)
    output_columns = ("Centerx0", "Centery0", "sigmaMajor")
    #: parameter columns whose fine-fit step may run without limit outward from the grid edge (None: all)
    unbounded_columns = None
    #: parameters per point the CUDA kernels read (x, y, sigma)
    kernel_num_dimensions = 3
    #: True for a model that is nonlinear before the HRF (CSS, DN): its signals are built from the stimulus before
    #: the HRF through ``neural_response(us, dus, params, derivative_wrt, pixel_area)`` (us: the drive u = G . S of
    #: each of its Gaussians, kernel_point_sets; dus: their derivatives as du_kernel says, or None), see
    #: SignalSynthesizer.compute_signals_batches
    nonlinear_before_hrf = False
    #: Gaussians per point of a model that is nonlinear before the HRF (kernel_point_sets)
    num_kernel_sets = 1
    #: True where the model's regressors (signal_models: the model on one grid, once per regressor) are built from the
    #: same Gaussian drives at a grid point, so that one pass synthesizes all of them (DN)
    shared_drives = False

    @classmethod
    def spatial_points(cls, cfg):
        """(N, 2) grid centres (x, y): default_spatial_grid's num_horizontal x num_vertical square."""
        radius = float(cfg.default_spatial_grid["visual_field_radius"])
        xx = np.linspace(-radius, radius, int(cfg.default_spatial_grid["num_horizontal_prfs"]))
        yy = np.linspace(-radius, radius, int(cfg.default_spatial_grid["num_vertical_prfs"]))
        x_mesh, y_mesh = np.meshgrid(xx, yy)
        return np.column_stack((x_mesh.ravel(), y_mesh.ravel()))

    @classmethod
    def from_config(cls, cfg, spatial_points_xy):
        """The model for this config and grid centres."""
        return cls(visual_field_radius=np.max(spatial_points_xy))

    def grid_axes(self, cfg):
        """The grid's dimensions beyond the position, as PRFSpace.make_extra_dimensions."""
        raise NotImplementedError

    def signal_models(self, prf_space):
        """[(model, space)] whose signals the fit is computed from: by default the model on its own grid. A DoG is
        computed from a Gaussian basis; a model with two amplitudes may list one signal model per amplitude."""
        return [(self, prf_space)]

    def infeasible(self, params):
        """(N,) bool: refined parameters outside the model's definition; the fine fit reverts those to the grid."""
        return np.zeros(len(params), dtype=bool)

    def kernel_points(self, points):
        """Grid/refined points (N, num_dimensions) as the CUDA kernels read them (N, kernel_num_dimensions)."""
        return points

    def kernel_point_sets(self, points):
        """The Gaussians (N, kernel_num_dimensions) of each point, for a model that is nonlinear before the HRF."""
        return [self.kernel_points(points)]

    def to_output_xy_sigma(self, params):
        """(N, num_dimensions) parameters as the results files' (Centerx0, Centery0, sigmaMajor) columns."""
        return params

    @property
    def fit_columns(self):
        """Names of the fitted parameter columns (grid, fine fit, fallback records); the output columns unless the
        model is fitted in other coordinates (CSS)."""
        return self.output_columns

    def to_output(self, params):
        """(N, num_dimensions) fitted parameters as the ``output_columns``."""
        return params

    def output_grid_steps(self, steps):
        """Grid steps (num_dimensions,) as the results files' x, y, sigma steps."""
        return self.to_output_xy_sigma(np.atleast_2d(steps))[0]

    @classmethod
    def __subclasshook__(cls, subclass):
        return (
                # create_model
                hasattr(subclass, 'create_model') and 
                callable(subclass.create_model) and 

                # extract_text
                hasattr(subclass, 'extract_text') and 
                callable(subclass.extract_text) and 
                
                # model_type
                hasattr(subclass, 'model_type') and 
                callable(subclass.model_type)  and

                # keep valditaed sample points
                hasattr(subclass, 'get_validated_sampling_points_indices') and 
                callable(subclass.get_validated_sampling_points_indices)  and
                
                # get_model_curves_kernel
                hasattr(subclass, 'get_model_curves_kernel') and
                callable(subclass.get_model_curves_kernel) and

                # get_derivatives_kernels_list
                hasattr(subclass, 'get_derivatives_kernels_list') and
                callable(subclass.get_derivatives_kernels_list) 
                
                # and

                # # prf_points
                # hasattr(subclass, 'prf_points') and
                # callable(subclass.prf_points)

                or NotImplemented)

    #-------Abtract Methods-------------------------------------------------------------------------------------------------
    @abc.abstractmethod
    def create_model(self, model_name: str, file_name: str):
        """Load in the data set"""
        raise NotImplementedError
    
    @abc.abstractmethod
    def get_validated_sampling_points_indices(self, model_name: str, file_name: str):
        """Get the indices of the validated sampling points (i.e. check that the pRF point fullfills the requirement of the selected model)"""
        raise NotImplementedError    

    @abc.abstractmethod
    def extract_text(self, full_file_path: str):
        """Extract text from the data set"""
        raise NotImplementedError
        
    #-------Abtract Properties------------------------------------------------------------------------------------------------------------
    @abc.abstractproperty
    def model_type(self) -> SelectedPRFModel:
            """Get the model type"""
            raise NotImplementedError     

    @abc.abstractproperty
    def num_dimensions(self) -> int:
            """Get the model type"""
            raise NotImplementedError  

#     @abc.abstractproperty
#     def prf_points(self) -> PRFPoints:
#             """Get the model type"""
#             raise NotImplementedError   
    
    # Properties
    @abc.abstractproperty
    def model_curves_kernel(self) -> cp.RawKernel:
            """Get the CUDA kernel for the model curves"""
            raise NotImplementedError

    @abc.abstractproperty
    def derivatives_kernels_list(self) -> List[cp.RawKernel]:
            """Get the CUDA kernels for the derivatives"""
            raise NotImplementedError
    
#     @abc.abstractproperty
#     def stimulus(self) -> Stimulus:
#             """Get the stimulus used for the model"""
#             raise NotImplementedError
    
    @abc.abstractproperty
    def model_parameters_list(self) -> list:
            """Get the model parameters"""
            raise NotImplementedError

#     @abc.abstractproperty
#     def model_parameters_enum(self) -> Enum:
#             """Get the model parameters"""
#             raise NotImplementedError
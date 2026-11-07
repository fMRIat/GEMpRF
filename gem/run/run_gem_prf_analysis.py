# -*- coding: utf-8 -*-
"""

"@Author  :   Siddharth Mittal",
"@Version :   1.0",
"@Contact :   siddharth.mittal@meduniwien.ac.at",
"@License :   (C)Copyright 2024-2025, Medical University of Vienna",
"@Desc    :   None",
        
"""
import math
import shutil
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import numpy as np
import cupy as cp
import os
import datetime
import cProfile
import pstats
import pandas as pd
import time
import datetime

# gem
from gem.model.prf_model import PRFModel
from gem.model.prf_gaussian_model import PRFGaussianModel
from gem.space.PRFSpace import PRFSpace
from gem.fitting.hpc_grid_fit import GridFit
from gem.fitting.hpc_refine_fit import RefineFit
from gem.fitting.dog_fit import DoGFit
from gem.analysis.prf_analysis import PRFAnalysis
from gem.utils.hpc_cupy_utils import HpcUtils as gpu_utils
from gem.utils import oom_retry
from gem.model.selected_prf_model import SelectedPRFModel
from gem.signals.signal_synthesizer import SignalSynthesizer
from gem.model.prf_stimulus import Stimulus
from gem.utils.logger import Logger
from gem.utils.gem_write_to_file import GemWriteToFile
from gem.analysis.prf_r2_variance_explain import R2
from gem.data.observed_data import ObservedData, DataSource
from gem.signals.orthogonalization_matrix import OrthoMatrix
from gem.data.bids_handler import GemBidsHandler
from gem.data.gem_bids_concatenation_data_info import BidsConcatenationDataInfo
from gem.data.gem_stimulus_file_info import StimulusFileInfo
from gem.tools.json_file_operations import JsonMgr
from gem.tools.result_file_writer import ResultFileWriter
from gem.utils.gem_gpu_manager import GemGpuManager as ggm
from gem.utils.logger import Logger
from gem.core.quadratic_refine import trust_region_clip
from gem.core.coverage import stimulus_coverage
from gem.utils.gem_errors import InputFileMissingError
from gem.utils.stimulus_timing import validate_stimulus_timing
from gem.utils.phase_timer import PhaseTimer
from gem.utils.gem_h5_file_handler import H5FileManager
from gem.signals.hrf_generator import spm_hrf_compat

class GEMpRFAnalysis:
    __selected_prf_model = SelectedPRFModel.NoneType

    # A refined fit is not trusted (and the vertex reverts to its coarse grid point) once it moves
    # more than this many grid steps away from the grid point in x, y or sigma.
    MAX_GRID_STEPS_AWAY = 10

    # Bit values for the per-vertex rejection reason stored in the h5 /grid_fallback group.
    # A vertex can trip several reasons at once, so the reasons are OR-ed into a single uint8.
    # This dict is the single source of truth: the writer emits its bit->name legend into the file.
    FALLBACK_REASON_BITS = {
        "worse_error":   1,   # refinement increased the error (individual-run path only)
        "nan_refined":   2,   # refined params came out NaN (degenerate solve)
        "x_too_far":     4,   # |refined - coarse| in x     > MAX_GRID_STEPS_AWAY * x_step
        "y_too_far":     8,   # |refined - coarse| in y     > MAX_GRID_STEPS_AWAY * y_step
        "sigma_too_far": 16,  # |refined - coarse| in sigma > MAX_GRID_STEPS_AWAY * sigma_step
        "zero_signal":   32,  # refined model timecourse all-zero -> R2 = -2 (individual-run path only)
        "exponent_too_far": 64,  # |refined - coarse| in the CSS log exponent > MAX_GRID_STEPS_AWAY * its step
    }
    #: per-run fallback counters (the reason bits plus totals)
    FALLBACK_STAT_KEYS = ("total", "worse_error", "nan_refined", "x_too_far", "y_too_far", "sigma_too_far",
                          "exponent_too_far", "zero_signal", "on_grid")

    @classmethod
    def get_hrf_curve(cls, cfg, stimulus : Stimulus):
        if cfg.optional_analysis_params['enable'] and cfg.optional_analysis_params['hrf']['use_from_file']:
            hrf_curve = H5FileManager.get_key_value(cfg.optional_analysis_params['filepath'], cfg.optional_analysis_params['hrf']['key'])
            if hrf_curve is None:
                Logger.print_red_message(f"Could not load HRF curve from file: {cfg.optional_analysis_params['filepath']} with key: {cfg.optional_analysis_params['hrf']['key']}", print_file_name=False)
                sys.exit(1)
        else:
            # get TR
            if cfg.default_hrf["TR"] is None:                
                TR = stimulus.Header['pixdim'][4]  # now we need to get TR from stimulus # assuming 4th dimension is time
                Logger.print_yellow_message(f"\nSetting HRF 't' step value to stimulus ({stimulus.StimulusTaskName}) TR: {TR:.3f} seconds.", print_file_name=False)
            else:
                TR = cfg.default_hrf["TR"]
            
            # spm "t" (start, stop, step/TR)
            t_start, t_stop = cfg.default_hrf["t"]
            hrf_t = (t_start, t_stop, TR)

            # generate HRF curve using SPM parameters
            hrf_params = (np.arange(*hrf_t),
                          cfg.default_hrf["peak_delay"], 
                          cfg.default_hrf["under_shoot_delay"], 
                          cfg.default_hrf["peak_disp"], 
                          cfg.default_hrf["under_disp"], 
                          cfg.default_hrf["peak_to_undershoot"], 
                          cfg.default_hrf["normalize"])
            hrf_curve = spm_hrf_compat(*hrf_params)
        return hrf_curve

    @classmethod
    def load_config(cls, config_filepath : str = None):        
        from gem.configs.config_manager import ConfigurationWrapper as cfg
        cfg.load_configuration(run_type=None, config_filepath=config_filepath)

        return cfg

    @classmethod
    def load_stimulus(cls, cfg, stimulus_info : StimulusFileInfo = None)-> Stimulus:
        # ...stimulus
        stim_width = int(cfg.stimulus["width"])
        stim_height = int(cfg.stimulus["height"])  
        binarize = True if cfg.stimulus["binarization"].get("@enable") == "True" else False
        binarize_threshold = float(cfg.stimulus["binarization"].get("@threshold"))
        high_temporal_resolution_info = cfg.stimulus_high_temporal_resolution if cfg.stimulus_high_temporal_resolution['enable'] else None

        stimulus = Stimulus(os.path.join(stimulus_info.stimulus_dir, 
                                         stimulus_info.stimulus_filename), 
                                         size_in_degrees=float(cfg.stimulus["visual_field"]), 
                                         stim_config = cfg.stimulus, 
                                         binarize=binarize, 
                                         binarize_threshold=binarize_threshold,
                                         high_temporal_resolution_info=high_temporal_resolution_info,
                                         stimulus_task_name=stimulus_info.stimulus_task)

        # get HRF curve
        hrf_curve = cls.get_hrf_curve(cfg, stimulus)
        GemWriteToFile.get_instance().write_array_to_h5(hrf_curve, variable_path=['hrf'], append_to_existing_variable=False)

        stimulus.compute_resample_stimulus_data((stim_height, stim_width, stimulus.org_data.shape[2])) #stimulus.org_data.shape[2]
        stimulus.compute_hrf_convolved_stimulus_data(hrf_curve=hrf_curve)
        GemWriteToFile.get_instance().write_array_to_h5(stimulus.resampled_data, variable_path=[f'stimulus', f'{stimulus_info.stimulus_task}', 'resampled_data'], append_to_existing_variable=False)
        GemWriteToFile.get_instance().write_array_to_h5(stimulus.stimulus_data_cpu, variable_path=[f'stimulus', f'{stimulus_info.stimulus_task}', 'stimulus_data_hrf_convolved'], append_to_existing_variable=False)

        return stimulus
        
    @classmethod
    def get_prf_spatial_points(cls, cfg)-> np.ndarray:
        search_space_xx = np.linspace(-float(cfg.default_spatial_grid["visual_field_radius"]), float(cfg.default_spatial_grid["visual_field_radius"]), int(cfg.default_spatial_grid["num_horizontal_prfs"])) # nCols
        search_space_yy = np.linspace(-float(cfg.default_spatial_grid["visual_field_radius"]), float(cfg.default_spatial_grid["visual_field_radius"]), int(cfg.default_spatial_grid["num_vertical_prfs"])) # nRows
        x_mesh, y_mesh = np.meshgrid(search_space_xx, search_space_yy) # NOTE: (col, row)
        spatial_points_xy = np.column_stack((y_mesh.ravel(), x_mesh.ravel())) # (col i.e. x, row i.e. y)        
        return spatial_points_xy
    
    @classmethod
    def get_additional_dimensions(cls, cfg, selected_prf_model : SelectedPRFModel):
        if selected_prf_model in (SelectedPRFModel.GAUSSIAN, SelectedPRFModel.GAUSSIAN_1D):
            if cfg.optional_analysis_params['enable'] and cfg.optional_analysis_params['sigmas']['use_from_file']: # Get user defined custom values for sigma from H5 file
                search_space_sigma_range = H5FileManager.get_key_value(filepath=cfg.optional_analysis_params['filepath'], key = cfg.optional_analysis_params['sigmas']['key'])
                if search_space_sigma_range is None:
                    Logger.print_red_message(f"Could not load sigma range from file: {cfg.optional_analysis_params['filepath']} with key: {cfg.optional_analysis_params['sigmas']['key']}", print_file_name=False)
                    sys.exit(1)
            else: # if user hasn't specifed anything, use default values
                search_space_sigma_range = np.linspace(float(cfg.default_sigmas['min_sigma']), float(cfg.default_sigmas['max_sigma']), int(cfg.default_sigmas['num_sigmas'])) # 0.5 to 1.5

            additional_dimensions = PRFSpace.make_extra_dimensions(search_space_sigma_range)
        elif selected_prf_model == SelectedPRFModel.CSS:          # Kay's (size, log n), see PRFCSSModel
            sizes = np.linspace(float(cfg.default_sigmas['min_sigma']), float(cfg.default_sigmas['max_sigma']), int(cfg.default_sigmas['num_sigmas']))
            ex = cfg.default_exponents
            log_n = () if ex.get('fixed_exponent') is not None else (np.log(np.geomspace(ex['min_exponent'], ex['max_exponent'], ex['num_exponents'])),)
            additional_dimensions = PRFSpace.make_extra_dimensions(sizes, *log_n)
        elif selected_prf_model == SelectedPRFModel.DoG:
            centre = np.linspace(float(cfg.default_sigmas['min_sigma']), float(cfg.default_sigmas['max_sigma']), int(cfg.default_sigmas['num_sigmas']))
            sur = cfg.default_surround_sigmas
            additional_dimensions = PRFSpace.make_extra_dimensions(centre, np.geomspace(sur['min_sigma'], sur['max_sigma'], sur['num_sigmas']))
        else:
            raise ValueError("Invalid PRF Model")

        return additional_dimensions

    @classmethod
    def get_selected_prf_model(cls, cfg):
        if cfg.pRF_model_details['model'] == "2d_gaussian":
            cls.__selected_prf_model = SelectedPRFModel.GAUSSIAN
        elif cfg.pRF_model_details['model'] == "1d_gaussian":
            cls.__selected_prf_model = SelectedPRFModel.GAUSSIAN_1D
        elif cfg.pRF_model_details['model'] == "dog":
            cls.__selected_prf_model = SelectedPRFModel.DoG
        elif cfg.pRF_model_details['model'] == "css":
            cls.__selected_prf_model = SelectedPRFModel.CSS
        else:
            raise ValueError("Invalid PRF Model")

        return cls.__selected_prf_model

    @classmethod    
    def compute_orthonormalized_signals(cls, O_gpu, prf_space : PRFSpace, prf_model : PRFModel, stimulus : Stimulus, cfg, stimulus_task_name : str = None):
        # model signals
        S_batches = SignalSynthesizer.compute_signals_batches(prf_multi_dim_points_cpu=prf_space.multi_dim_points_cpu, points_indices_mask=None, prf_model=prf_model, stimulus=stimulus, derivative_wrt=None, cfg=cfg)

        subcat = f"{stimulus_task_name}" if stimulus_task_name is not None else ""

        # model derivatives signals
        dS_dtheta_batches_list = []
        if cfg.refine_fitting_enabled:
            num_theta = prf_model.num_dimensions
            for theta_idx in range(num_theta):
                dS_dtheta_batches = SignalSynthesizer.compute_signals_batches(prf_multi_dim_points_cpu=prf_space.multi_dim_points_cpu, points_indices_mask=None, prf_model=prf_model, stimulus=stimulus, derivative_wrt=theta_idx, cfg=cfg)
                dS_dtheta_batches_list.append(dS_dtheta_batches)
                GemWriteToFile.get_instance().write_array_to_h5(dS_dtheta_batches, variable_path=[f'model', f'{subcat}', f'model_signals_derivative_d{theta_idx}'], append_to_existing_variable=False)

        # Write debug info for the raw signals BEFORE orthonormalizing: the orthonormalization is
        # allowed to release each raw batch as it consumes it (see release_inputs), which otherwise
        # keeps the raw and the orthonormalized set alive side by side -- with three derivatives that
        # is eight copies of the whole grid, and on a single GPU they all sit on the same card. The
        # derivative batches are already written out per theta in the loop above.
        GemWriteToFile.get_instance().write_array_to_h5(S_batches, variable_path=[f'model', f'{subcat}', 'model_signals'], append_to_existing_variable=False)

        # Orthonormalized model + derivatives signals
        orthonormalized_S_cm_gpu_batches, orthonormalized_dervatives_signals_batches_list = SignalSynthesizer.orthonormalize_modelled_signals(O_gpu=O_gpu,
                                                                                                                                        model_signals_rm_batches= S_batches,
                                                                                                                                        dS_dtheta_rm_batches_list = dS_dtheta_batches_list,
                                                                                                                                        release_inputs = True)
        GemWriteToFile.get_instance().write_array_to_h5(orthonormalized_S_cm_gpu_batches, variable_path=[f'model', f'{subcat}', 'orthonormalized_model_signals'], append_to_existing_variable=False)
        if orthonormalized_dervatives_signals_batches_list is not None:
            for theta_idx in range(len(orthonormalized_dervatives_signals_batches_list)):
                GemWriteToFile.get_instance().write_array_to_h5(orthonormalized_dervatives_signals_batches_list[theta_idx], variable_path=[f'model', f'{subcat}', f'orthonormalized_model_signals_derivative_d{theta_idx}'], append_to_existing_variable=False)
        return orthonormalized_S_cm_gpu_batches, orthonormalized_dervatives_signals_batches_list    

    @classmethod
    def get_single_run_data_files_info(cls, cfg):
        # List of input measured data filepaths
        measured_data_list = None
        if cfg.bids['@enable'] == "True":
            measured_data_info_list = GemBidsHandler.get_input_filepaths(bids_config=cfg.bids, stimuli_dir_path= cfg.stimulus['directory'])
            measured_data_list = (lambda x: np.array(x)[:, 0] if x else np.array([]))(measured_data_info_list)  # extract only filepaths from the list of tuples
        else:
            measured_data_list = cfg.fixed_paths['measured_data_filepath']['filepath']
            if isinstance(measured_data_list, str):
                measured_data_list = [measured_data_list] # Ensure it is always an array
            
        # List of result filepaths
        result_filepaths_list = []
        for data_idx in range(len(measured_data_list)):
            if cfg.bids['@enable'] == "True":
                result_file = GemBidsHandler.inputpath2resultpath(cfg.bids, measured_data_info_list[data_idx], analysis_id=cfg.bids["results_anaylsis_id"]["#text"], output_format=(cfg.results or {}).get('output_format', 'hdf5'))
            else:
                file = os.path.basename(measured_data_list[data_idx])
                filename = (file.split("."))[0]
                filename = (str(str(datetime.date.today()) + '_') if cfg.results['prepend_date'] == "True" else '') + filename
                result_base_path = cfg.results['basepath']                
                custom_postfix = cfg.results['custom_filename_postfix'] if cfg.results['custom_filename_postfix'] is not None else ""
                ext = '.h5' if (cfg.results or {}).get('output_format', 'hdf5') in ('hdf5', 'h5') else '.json'
                result_file = os.path.join(result_base_path, filename.replace("bold", "estimates") + custom_postfix + ext)
            
            # append to list
            result_filepaths_list.append(result_file)
        
        return measured_data_list, result_filepaths_list

    @classmethod
    def get_concatenated_runs_data_files_info(cls, cfg):
        # List of input measured data filepaths
        if cfg.bids['@enable'] == "True":
            measured_data_info_list = GemBidsHandler.get_input_filepaths(bids_config=cfg.bids, stimuli_dir_path= cfg.stimulus['directory'])
        else:
            raise ValueError("Invalid Configuration: Concatenation runs are only supported for BIDS data")
            
        # compute result filepaths for the concatenated items
        num_specified_concatenated_items = len(cfg.bids.get("concatenated").get("concatenate_item"))
        num_found_concatenated_items = len(measured_data_info_list)
        if num_specified_concatenated_items != num_found_concatenated_items:
            raise ValueError(f"Number of specified concatenated items ({num_specified_concatenated_items}) does not match the number of found concatenated items ({num_found_concatenated_items})")

        # Making sure that each measured_data_info_list is sorted based on the filepath
        for sublist in measured_data_info_list:            
            sublist.sort(key=lambda x: x[0]) # Sort each sublist based on the filepath (sublist[i][0])

        required_concatenations_info = []
        for items_to_be_concatenated_info in zip(*measured_data_info_list):
            input_filepaths = [item[0] for item in items_to_be_concatenated_info]
            data_info_dictionaries_list = [item[1] for item in items_to_be_concatenated_info]    
            stimulus_info = [item[2] for item in items_to_be_concatenated_info]            
            # print(input_filepaths)
            # print(data_info_dictionaries_list)
            concatenation_result_info = BidsConcatenationDataInfo.compare_and_merge_data_info_dicts(data_info_dictionaries_list)
            concatenated_result_filename = GemBidsHandler.get_concatenated_result_filepath(cfg.bids, input_filepaths[0], concatenation_result_info, output_format=(cfg.results or {}).get('output_format', 'hdf5'))
            concatenation_data_info = BidsConcatenationDataInfo(input_filepaths, data_info_dictionaries_list, stimulus_info, concatenation_result_info, concatenated_result_filename)
            required_concatenations_info.append(concatenation_data_info)
        
        return required_concatenations_info

    @classmethod
    def get_refined_signals_cpu(cls, refined_prf_params_XY : np.ndarray, prf_model : PRFModel, stimulus : Stimulus, cfg):
        refined_S_batches_gpu = SignalSynthesizer.compute_signals_batches(prf_multi_dim_points_cpu=cp.asnumpy(refined_prf_params_XY), points_indices_mask=None, prf_model=prf_model, stimulus=stimulus, derivative_wrt=None, cfg=cfg)            
        
        refined_S_cpu = []
        # refined signal batches could be present on different GPUs
        for batch_idx in range(len(refined_S_batches_gpu)):
            device_id = refined_S_batches_gpu[batch_idx].device.id
            with cp.cuda.Device(device_id):
                refined_signal_batch_cpu = cp.asnumpy(refined_S_batches_gpu[batch_idx])
                refined_S_cpu.append(refined_signal_batch_cpu)
        
        refined_S_cpu = np.concatenate(refined_S_cpu, axis=0)
        # # refined_S_cpu = cp.asnumpy(cp.concatenate(refined_S_batches_gpu, axis=0))

        return refined_S_cpu

    @classmethod
    def cut_low_coverage_grid_points(cls, cfg, prf_space, prf_model, stimuli):
        """Drop grid points whose pRF lies less than ``min_coverage`` on the stimulus (0 = keep all).

        The data say almost nothing about a pRF the stimulus barely touches. Centres outside the
        stimulated field are kept as long as enough of the pRF overlaps it. CPU study of 2026-11-06 at 0.1:
        pRFs centred in the field unchanged, ~10% fewer grid points, pRFs centred outside the field
        somewhat more accurate at low CNR. Runs before any model signal is synthesized.
        """
        min_coverage = float(cfg.default_spatial_grid.get("min_coverage", 0.1))
        if min_coverage <= 0:
            return
        coverage = cls.compute_stimulus_coverage(prf_model.to_output_xy_sigma(prf_space.multi_dim_points_cpu), stimuli)
        if coverage is None:
            return
        keep = coverage >= min_coverage
        prf_space.keep_points(keep)
        Logger.print_green_message(f"Grid: {int(keep.sum())} of {keep.size} points have stimulus coverage >= {min_coverage:g}", print_file_name=False)

    @classmethod
    def compute_stimulus_coverage(cls, params_xy_host, stimuli):
        """Per-vertex ``stimulus_coverage`` (gem.core.coverage) for the final estimates, or None.

        ``stimuli`` is one Stimulus or a list (concatenated runs: a pixel counts as stimulated if any of
        the runs' stimuli reaches it). Computed on the host with a separable matrix product, so it adds
        no GPU memory. Auxiliary output: a failure here is reported and skipped, never fatal.
        """
        try:
            stimuli = stimuli if isinstance(stimuli, (list, tuple)) else [stimuli]
            stimulated = np.zeros(stimuli[0].resampled_data.shape[:2], dtype=bool)
            for stim in stimuli:
                stimulated |= np.any(np.asarray(stim.resampled_data) != 0, axis=2)
            return stimulus_coverage(np.asarray(params_xy_host), stimuli[0].x_range_cpu, stimuli[0].y_range_cpu, stimulated)
        except Exception as exc:  # noqa: BLE001 -- auxiliary output must not abort the analysis
            Logger.print_yellow_message(f"stimulus_coverage not written: {exc}", print_file_name=False)
            return None

    @classmethod
    def apply_trust_region(cls, refined_XY, coarse_XY, grid_steps, cfg, grid_bounds=None):
        """Shorten refined steps longer than ``cfg.refine_trust_region_steps`` grid steps (0 = off).

        Applied to the raw quadratic solution, before the sigma magnitude, the worse-error test and the
        grid fallback, in both the individual and the concatenated path. ``grid_bounds`` = (min, max) per
        parameter of the search grid: steps outward from the grid's edge are not limited (see
        gem.core.quadratic_refine.trust_region_clip for both rules and the measurement behind them).
        """
        radius = float(getattr(cfg, "refine_trust_region_steps", 1.0) or 0.0)
        if radius <= 0:
            return refined_XY
        lo, hi, axes = (None, None, None) if grid_bounds is None else grid_bounds
        clipped_XY, _ = trust_region_clip(coarse_XY, refined_XY, np.asarray(grid_steps, dtype=np.float64), radius,
                                          grid_min=lo, grid_max=hi, axes=axes)
        return clipped_XY

    @classmethod
    def grid_bounds(cls, prf_space, prf_model=None):
        """(min, max, axes) of the search grid for the trust region: min and max of every parameter over the grid's
        points (host arrays), NaN for the columns outside the model's ``unbounded_columns`` so that steps past the
        grid edge are limited there too, and the grid's values per parameter (local steps on non-uniform axes)."""
        points = prf_space.multi_dim_points_cpu
        lo, hi = points.min(axis=0), points.max(axis=0)
        cols = getattr(prf_model, "unbounded_columns", None)
        if cols is not None:
            bounded = np.setdiff1d(np.arange(len(lo)), cols)
            lo[bounded] = hi[bounded] = np.nan
        return lo, hi, prf_space.get_grid_axes()

    @classmethod
    def get_valid_refined_data(cls, refined_matching_results_XY, Y_signals_gpu, O_gpu, prf_model, stimulus, coarse_e,  best_fit_proj , coarse_pRF_estimations, cfg, grid_steps, grid_bounds=None):
        refined_matching_results_XY = cls.apply_trust_region(refined_matching_results_XY, coarse_pRF_estimations, grid_steps, cfg, grid_bounds)

        # refined S batches
        refined_S_batches_gpu = SignalSynthesizer.compute_signals_batches(prf_multi_dim_points_cpu=cp.asnumpy(refined_matching_results_XY), points_indices_mask=None, prf_model=prf_model, stimulus=stimulus, derivative_wrt=None, cfg=cfg)

        # refined S' batches
        orthonormalized_S_cm_gpu_batches, _ = SignalSynthesizer.orthonormalize_modelled_signals(O_gpu=O_gpu,
                                                                                                model_signals_rm_batches=refined_S_batches_gpu,
                                                                                                dS_dtheta_rm_batches_list=[])
        # refined error: only the matched pair y_i . s'_i is needed, so take the per-signal projection
        # directly instead of forming the full (num_Y_signals, num_Y_signals) product and reading its
        # diagonal (that product grew quadratically with the batch size for a linear amount of data)
        refined_error_vector = cp.asnumpy(GridFit.compute_matched_error_terms(Y_signals_gpu, orthonormalized_S_cm_gpu_batches))

        # ...get the locations where the errors are getting worse (ideally (refined - coarse) should be >0)
        coarse_error_vector = cp.asnumpy(coarse_e[cp.arange(coarse_e.shape[0]), cp.asarray(best_fit_proj)])
        diff = refined_error_vector - coarse_error_vector
        worse_error_mask = (~np.isnan(diff)) & (diff < 0)  # unchanged expression / behaviour
        worse_error_mask |= cp.asnumpy(prf_model.infeasible(refined_matching_results_XY))  # outside the model's definition

        # zero-signal reverts are handled implicitly (an all-zero refined timecourse means
        # the pRF drifted out of the aperture -> caught by the worse-error / too-far reasons, with
        # R2's own -2 sentinel as the final guard). We therefore do NOT scan the full signal matrix
        # on the device here (that temporary was doubling GPU memory in the hot batch loop); the
        # zero count for the report is read back cheaply from the R2 result instead.
        # returns (refined_XY, stats, records); callers use the records to build the h5 side table.
        return cls.apply_grid_fallback(refined_matching_results_XY, coarse_pRF_estimations, grid_steps,
                                       worse_error_mask=worse_error_mask, prf_model=prf_model)

    @classmethod
    def apply_grid_fallback(cls, refined_XY, coarse_XY, grid_steps, worse_error_mask=None, zero_mask=None, prf_model=None):
        """
        Revert a vertex completely to its coarse grid point whenever the refined fit is not
        trusted, and return ``(refined_XY, stats, records)``.

        Reasons (all evaluated on the ORIGINAL refined values, so the revert set is a strict
        superset of the historical "worse error" revert -- untriggered vertices are unchanged):
          * worse_error   -- refinement increased the error   (only when a mask is provided)
          * nan_refined   -- refined params are NaN            (degenerate solve, was R2 = -1)
          * x/y/sigma too far -- refined value moved > MAX_GRID_STEPS_AWAY grid steps from the point
          * zero_signal   -- refined model timecourse is all zeros (only when a mask is provided,
                             was R2 = -2)

        ``records`` is a small dict carrying the per-vertex rejection detail for the h5
        ``/grid_fallback`` group (the callers add the batch offset + the zero-signal reason, then
        select the flagged vertices):
          * ``reason``      -- uint8 per-point bitmask (see ``FALLBACK_REASON_BITS``)
          * ``refined_pre`` -- float32 copy of the ORIGINAL (pre-revert) refined params
        """
        bits = cls.FALLBACK_REASON_BITS
        # NOTE: sigma is a magnitude. The Gaussian is even in it -- exp(-r^2 / 2*sigma^2), and the x
        # and y derivative kernels divide by sigma^2 -- so +s and -s are the same pRF with the same
        # signal, the same error and the same R2. Nothing keeps the quadratic surrogate on the
        # positive branch, though, so a refinement can come back negative, and the distance check
        # below then measured |refined - coarse| across the sign: a fit sitting 0.28 deg from its
        # grid point looked 1.28 deg away. Whether that tripped the threshold depended on how large
        # sigma happened to be, so identical pRFs were judged differently. Normalising here, before
        # the check and before refined_XY is handed back, fixes the metric and the reported value in
        # one place. Fit quality is still guarded by worse_error, which cannot be affected: the model
        # signal does not depend on the sign. Column 2 is sigma, matching grid_steps and too_far[:, 2].
        # Which columns are sizes, and which reason bit each column's "too far" maps to, come from the
        # model (defaults: the 2-D Gaussian's x, y, sigma).
        size_columns = PRFModel.size_columns if prf_model is None else prf_model.size_columns
        axis_bits = PRFModel.fallback_axis_bits if prf_model is None else prf_model.fallback_axis_bits
        for col in size_columns:
            refined_XY[:, col] = abs(refined_XY[:, col]) # abs() dispatches for both numpy and cupy arrays

        # Force a real copy so the numpy path does not alias refined_XY (overwritten in place below).
        refined_np = np.array(cp.asnumpy(refined_XY))
        coarse_np  = cp.asnumpy(coarse_XY)
        num_points = refined_np.shape[0]

        if worse_error_mask is None:
            worse_error_mask = np.zeros(num_points, dtype=bool)
        if zero_mask is None:
            zero_mask = np.zeros(num_points, dtype=bool)

        nan_mask = np.isnan(refined_np).any(axis=1)

        delta = np.abs(refined_np - coarse_np)
        too_far = delta > (cls.MAX_GRID_STEPS_AWAY * np.asarray(grid_steps))  # grid_steps: [x_step, y_step, sigma_step]
        too_far_any = too_far.any(axis=1)

        revert_mask = worse_error_mask | nan_mask | too_far_any | zero_mask

        # np.argwhere mirrors the historical indexed-assignment (cupy/numpy compatible).
        revert_indices = np.argwhere(revert_mask)
        refined_XY[revert_indices, :] = coarse_XY[revert_indices, :]

        stats = {
            "total": int(num_points),
            "worse_error": int(worse_error_mask.sum()),
            "nan_refined": int(nan_mask.sum()),
            "x_too_far": 0,
            "y_too_far": 0,
            "sigma_too_far": 0,
            "exponent_too_far": 0,
            "zero_signal": int(zero_mask.sum()),
            "on_grid": int(revert_mask.sum()),
        }
        for col, name in enumerate(axis_bits):
            stats[name] += int(too_far[:, col].sum())

        # Per-point reason bitmask (cheap boolean-OR over the batch vertex axis).
        reason = np.zeros(num_points, dtype=np.uint8)
        reason[worse_error_mask] |= bits["worse_error"]
        reason[nan_mask]         |= bits["nan_refined"]
        for col, name in enumerate(axis_bits):
            reason[too_far[:, col]] |= bits[name]
        reason[zero_mask]        |= bits["zero_signal"]

        records = {"reason": reason, "refined_pre": refined_np.astype(np.float32, copy=False)}

        return refined_XY, stats, records

    @classmethod
    def _select_fallback_records(cls, records, offset, r2_batch=None):
        """Pick out the rejected vertices from one batch's ``apply_grid_fallback`` records.

        Optionally OR in the zero-signal reason where the batch R2 hit its -2 sentinel (the
        individual-run path passes ``r2_batch``; the concatenated path does not compute it), then
        offset the batch-local indices by the batch's global start.

        Returns ``(global_index int32, reason uint8, refined_params float32[K, D])`` for the
        flagged vertices only (``K`` is usually a tiny fraction of the batch).
        """
        reason = records["reason"]
        if r2_batch is not None:
            zero_local = np.flatnonzero(np.asarray(r2_batch).ravel() == -2.0)
            if zero_local.size:
                reason = reason.copy()  # don't mutate the array owned by apply_grid_fallback
                reason[zero_local] |= cls.FALLBACK_REASON_BITS["zero_signal"]
        local = np.flatnonzero(reason)
        return ((offset + local).astype(np.int32), reason[local], records["refined_pre"][local])

    @classmethod
    def _finalize_fallback_records(cls, index_parts, reason_parts, refined_parts, num_params, param_columns=None):
        """Concatenate the per-batch record pieces into the dict the h5 writer consumes.

        The reason legend + column names travel inside the dict so the writer stays decoupled from
        this (CuPy-importing) module and the h5 file is self-describing.
        """
        legend = {
            "reason_bits": dict(cls.FALLBACK_REASON_BITS),
            "param_columns": ",".join(param_columns or PRFModel.output_columns),
        }
        if index_parts:
            records = {
                "vertex_index": np.concatenate(index_parts).astype(np.int32),
                "reason": np.concatenate(reason_parts).astype(np.uint8),
                "refined_params": np.concatenate(refined_parts, axis=0).astype(np.float32),
            }
        else:
            records = {
                "vertex_index": np.empty(0, dtype=np.int32),
                "reason": np.empty(0, dtype=np.uint8),
                "refined_params": np.empty((0, num_params), dtype=np.float32),
            }
        records.update(legend)
        return records

    # ---- Y-batch sizing ---------------------------------------------------------------------
    # Fraction of the measured free VRAM a Y-batch is allowed to claim. The estimate below only
    # models the two largest arrays, so this leaves room for the refinement and R2 work that follows.
    BATCH_MEMORY_SAFETY_FRACTION = 0.6

    @classmethod
    def _resolve_batches_setting(cls, cfg):
        """``<batches>N</batches>`` -> (N, False); ``<batches auto="true">N</batches>`` -> (N, True)."""
        raw = cfg.measured_data["batches"]
        if isinstance(raw, dict):  # xmltodict wraps the text when the element carries attributes
            return int(raw.get("#text", 1)), str(raw.get("@auto", "false")).lower() == "true"
        return int(raw), False

    @classmethod
    def get_y_batch_size(cls, cfg, total_y_signals, num_model_signals, override=None):
        """Vertices per Y-batch, sized against the free VRAM actually available.

        ``override`` short-circuits everything below: it is the size an out-of-memory retry worked
        out from the failed allocation itself (see gem/utils/oom_retry.py), which beats any estimate
        made here because it knows which array actually ran out.

        ``<batches>`` stays the upper bound by default, so a config that already fits keeps exactly the
        batch size -- and therefore exactly the results -- it has today; the measurement can only make
        batches *smaller*, which is what turns an out-of-memory crash into a slower run. With
        ``auto="true"`` the batch size follows the measurement in both directions, which is worth it
        when the configured value is far more conservative than the hardware needs.
        """
        if override is not None:
            return cls._record_batch_size(max(1, min(int(override), total_y_signals)))

        num_batches, auto = cls._resolve_batches_setting(cfg)
        configured_batch_size = max(1, int(total_y_signals / max(1, num_batches)))

        try:
            num_gpus = max(1, int(gpu_utils.get_number_of_gpus()))
            free_bytes = gpu_utils.device_available_mem_bytes(device_id=ggm.get_instance().default_gpu_id)
        except Exception as exc:
            Logger.print_red_message(f"Could not measure free GPU memory ({exc}); using <batches> as given.",
                                     print_file_name=False)
            return cls._record_batch_size(configured_batch_size)

        # Per vertex on the default device: the error matrix over the whole grid (accumulated across
        # concatenated runs, so one copy regardless of how many runs there are) plus the transient
        # chunk copied back from one of the other devices.
        bytes_per_vertex = num_model_signals * 8 * (1.0 + 1.0 / num_gpus)
        affordable_batch_size = int((free_bytes * cls.BATCH_MEMORY_SAFETY_FRACTION) / max(1.0, bytes_per_vertex))
        affordable_batch_size = max(1, min(affordable_batch_size, total_y_signals))

        batch_size = affordable_batch_size if auto else min(configured_batch_size, affordable_batch_size)

        if batch_size != configured_batch_size:
            direction = "raised" if batch_size > configured_batch_size else "reduced"
            Logger.print_green_message(
                f"Y-batch size {direction} from {configured_batch_size} to {batch_size} vertices "
                f"({free_bytes / 1024 ** 3:.1f} GB free on GPU {ggm.get_instance().default_gpu_id}, "
                f"{num_model_signals} model signals).", print_file_name=False)

        return cls._record_batch_size(batch_size)

    # The batch size most recently handed out, so an out-of-memory retry knows what the failed
    # allocation was sized against. The fit loops work this out internally, so there is nothing for
    # the retry to read otherwise.
    last_y_batch_size = None

    @classmethod
    def _record_batch_size(cls, batch_size):
        cls.last_y_batch_size = batch_size
        return batch_size

    @classmethod
    def _run_with_oom_retry(cls, run_once, input_desc, default_gpu_id, report):
        """Run one input, shrinking its Y-batch and starting it over if the GPU runs out of memory.

        ``run_once(batch_size_override)`` must rebuild all of its own state, which both call sites do
        -- they are whole-file/whole-block functions whose accumulators are locals. Retrying
        therefore repeats that input's work rather than resuming it, which at ~1 minute per file is
        a fair trade against failing outright.

        Only out-of-memory is retried, and only around the fit: a shortfall during model-signal
        synthesis does not scale with the Y-batch, so shrinking it would just fail more slowly. When
        the attempts run out the original exception propagates untouched, so the run report still
        records the real failure.
        """
        override = None
        for attempt in range(oom_retry.MAX_OOM_RETRIES + 1):
            try:
                return run_once(override)
            except Exception as exc:
                if not oom_retry.is_out_of_memory(exc) or attempt == oom_retry.MAX_OOM_RETRIES:
                    raise
                used_batch_size = cls.last_y_batch_size
                if not used_batch_size:
                    raise  # the failure was not inside a sized fit loop; nothing to shrink
                requested_bytes, _ = oom_retry.parse_oom(exc)
                new_override = oom_retry.next_batch_size(used_batch_size, requested_bytes, default_gpu_id)
                if new_override is None or new_override >= used_batch_size:
                    raise
                oom_retry.announce(input_desc, used_batch_size, new_override, requested_bytes)
                report.add_oom_retry(input_desc, used_batch_size, new_override)
                override = new_override

    @classmethod
    def _load_measured_data(cls, stimulus, measured_data_filepath):
        """(frames, vertices) measured timecourses, after checking they match the stimulus in timepoints and duration."""
        y_data = ObservedData(data_source=DataSource.measured_data)
        Y_signals_cpu = y_data.get_y_signals(measured_data_filepath)
        Y_signals_cpu = Y_signals_cpu[:, None] if Y_signals_cpu.ndim == 1 else Y_signals_cpu # in case only one signal is present
        validate_stimulus_timing(stimulus, Y_signals_cpu.shape[0], y_data.repetition_time, measured_data_filepath)
        return Y_signals_cpu

    @classmethod
    def get_dog_estimations(cls, cfg, O_gpu, prf_space, prf_model, stimulus, prf_analysis, measured_data_filepath, timer=None, batch_size_override=None):
        """DoG counterpart of get_pRF_estimations: grid search, fine fit and fallback on the DoG grid, scored from
        the Gaussian basis (gem.fitting.dog_fit). Returns the same five values; the fifth holds sigma2 and the
        surround/centre amplitude ratio."""
        fit = prf_analysis.dog_fit
        timer = timer if timer is not None else PhaseTimer(enabled=False)
        grid_steps, grid_bounds = prf_space.get_grid_steps(), cls.grid_bounds(prf_space, prf_model)
        points = prf_space.multi_dim_points_cpu
        stats = {key: 0 for key in cls.FALLBACK_STAT_KEYS}
        fb_parts, params_parts, r2_parts, ratio_parts = ([], [], []), [], [], []

        Y_signals_cpu = cls._load_measured_data(stimulus, measured_data_filepath)
        total_y_signals = Y_signals_cpu.shape[1]
        batch_size = cls.get_y_batch_size(cfg, total_y_signals, int(fit.batch_starts[-1]), override=batch_size_override)
        for start in range(0, total_y_signals, batch_size):
            Y = ggm.get_instance().execute_cupy_func_on_default(cp.asarray, cupy_func_args=(Y_signals_cpu[:, start:start + batch_size],))
            with timer.phase("grid search"):
                P = GridFit.compute_error_matrix(Y, prf_analysis.orthonormalized_S_batches)
                winners, e_grid = fit.grid_search(P)
            winners = cp.asnumpy(winners)
            params = points[winners]
            if cfg.refine_fitting_enabled:
                with timer.phase("refine"):
                    columns = prf_space.neighbour_columns(winners)
                    refined = cp.asnumpy(RefineFit.get_refined_fit_results(prf_space, winners, fit.neighbour_vectors(Y, P, columns), columns))
                    refined = cls.apply_trust_region(refined, params, grid_steps, cfg, grid_bounds)
                    e_new, _ = fit.score_at(Y, O_gpu, refined, stimulus, cfg)
                    worse = cp.asnumpy(~(e_new >= e_grid))                        # NaN (no signal) counts as worse
                    worse |= prf_model.infeasible(refined)                        # no longer a DoG: surround not wider
                    params, batch_stats, records = cls.apply_grid_fallback(refined, params, grid_steps, worse_error_mask=worse, prf_model=prf_model)
                for key in stats:
                    stats[key] += batch_stats[key]
                for part, values in zip(fb_parts, cls._select_fallback_records(records, start)):
                    if len(values):
                        part.append(values)
            else:
                stats["total"] += len(params)
            e, ratio = fit.score_at(Y, O_gpu, params, stimulus, cfg)
            # R2 = explained / nuisance-projected energy: e^2 is the energy of the best fit (as y . s' squared is
            # for the Gaussian)
            r2_parts.append(cp.asnumpy(e ** 2 / cp.sum((O_gpu @ Y) ** 2, axis=0)))
            params_parts.append(params)
            ratio_parts.append(cp.asnumpy(ratio))
            del P, Y

        params = np.concatenate(params_parts)
        records = cls._finalize_fallback_records(*fb_parts, num_params=4, param_columns=prf_model.fit_columns)
        return params, np.concatenate(r2_parts)[:, None], stats, records, {"sigma2": params[:, 3], "surround_amplitude_ratio": np.concatenate(ratio_parts)}

    @classmethod
    def get_pRF_estimations(cls, cfg, O_gpu, prf_space, prf_model, stimulus, prf_analysis, measured_data_filepath, timer=None, batch_size_override=None):
        valid_refined_prf_points_XY = None
        r2_results = None
        timer = timer if timer is not None else PhaseTimer(enabled=False)

        # per-dimension grid spacing (cached on prf_space) and per-run fallback counters
        grid_steps = prf_space.get_grid_steps()
        grid_bounds = cls.grid_bounds(prf_space, prf_model)  # trust region: no limit outward from the grid edge
        grid_fallback_stats = {key: 0 for key in cls.FALLBACK_STAT_KEYS}
        # per-vertex rejection detail for the h5 /grid_fallback group (only flagged vertices)
        fb_index_parts, fb_reason_parts, fb_refined_parts = [], [], []

        Y_signals_cpu = cls._load_measured_data(stimulus, measured_data_filepath)
        total_y_signals = Y_signals_cpu.shape[1]
        batch_size = cls.get_y_batch_size(cfg, total_y_signals, len(prf_space.multi_dim_points_cpu),
                                          override=batch_size_override)
        for current_batch_idx in range(0, total_y_signals, batch_size):
            Y_signals_batch_gpu = ggm.get_instance().execute_cupy_func_on_default(cp.asarray, cupy_func_args=(Y_signals_cpu[:, current_batch_idx: current_batch_idx + batch_size],))

            # error: grid search over every model signal. The derivative error terms are NOT computed
            # here -- they are only read at the neighbourhood of the winner, which is not known until
            # the argmax below has run (see GridFit).
            isResultOnGPU = ((cfg.is_refinefit_on_gpu & cfg.refine_fitting_enabled) | (not cfg.refine_fitting_enabled))
            with timer.phase("grid search"):
                best_fit_proj, e = GridFit.get_error_terms(isResultOnGPU=isResultOnGPU,
                                                           Y_signals_gpu=Y_signals_batch_gpu,
                                                           S_prime_cm_batches_gpu=prf_analysis.orthonormalized_S_batches)

            # Logger.print_green_message(f"error computed for batch {current_batch_idx} - {current_batch_idx + min(batch_size, total_y_signals-current_batch_idx) }...", print_file_name=False)

            # NOTE: RefineFit produces results in (X, Y) format
            # perform refine search, the obtained refined results will be in the (X, Y) format
            if cfg.refine_fitting_enabled:
                # evaluate e and de/dtheta straight into the (num_Y_signals, max_neighbours) shape the
                # refinement reads, instead of over the whole grid
                with timer.phase("neighbour columns"):
                    neighbour_columns = RefineFit.get_neighbour_columns(prf_space, best_fit_proj)
                with timer.phase("derivative gather"):
                    e_neighbour_terms = GridFit.gather_neighbour_terms(e, neighbour_columns)
                    de_neighbour_terms = GridFit.accumulate_derivative_neighbour_terms(Y_signals_batch_gpu,
                                                                                       prf_analysis.orthonormalized_dS_dtheta_batches_list,
                                                                                       neighbour_columns)
                    refine_input_vecs = GridFit.build_refine_input_vectors(e_neighbour_terms, de_neighbour_terms, isResultOnGPU)
                    del e_neighbour_terms, de_neighbour_terms

                with timer.phase("refine solve"):
                    refined_matching_results_XY = RefineFit.get_refined_fit_results(prf_space,
                                                                                    best_fit_proj,
                                                                                    refine_input_vecs,
                                                                                    neighbour_columns)
                del refine_input_vecs
        
            # NOTE: The coarse_estimation values are in XY format (i.e. (col, row) format)
            coarse_pRF_estimations = (prf_space.multi_dim_points_cpu, prf_space.multi_dim_points_gpu)[isResultOnGPU][best_fit_proj]
            
            # validate if the refined pRF estimations are really improving the error value, and for the pRF points where error is getting worse, keep the coarse pRF estimations
            batch_fallback_records = None
            if cfg.refine_fitting_enabled:
                with timer.phase("fallback validation"):
                    valid_refined_prf_points_XY_batch, batch_fallback_stats, batch_fallback_records = GEMpRFAnalysis.get_valid_refined_data(refined_matching_results_XY,
                                                                                              Y_signals_gpu=Y_signals_batch_gpu,
                                                                                              O_gpu=O_gpu,
                                                                                              prf_model=prf_model,
                                                                                              stimulus=stimulus,
                                                                                              coarse_e=e,
                                                                                              best_fit_proj=best_fit_proj,
                                                                                              coarse_pRF_estimations=coarse_pRF_estimations,
                                                                                              cfg=cfg,
                                                                                              grid_steps=grid_steps,
                                                                                              grid_bounds=grid_bounds)
                for key in grid_fallback_stats:
                    grid_fallback_stats[key] += batch_fallback_stats[key]
            else:
                valid_refined_prf_points_XY_batch = coarse_pRF_estimations
                grid_fallback_stats["total"] += int(coarse_pRF_estimations.shape[0])

            # compute timecourses for refined pRF estimated params
            with timer.phase("refined signals"):
                valid_refined_S_cpu_batch = GEMpRFAnalysis.get_refined_signals_cpu(valid_refined_prf_points_XY_batch, prf_model, stimulus, cfg)

            # compute Variance Explained
            with timer.phase("R2"):
                r2_results_batch = R2.get_r2_num_den_method_with_epsilon_as_yTs(Y_signals_batch_gpu, O_gpu, valid_refined_prf_points_XY_batch, valid_refined_S_cpu_batch).reshape(-1, 1)

            # zero-signal vertices are flagged by R2 with the -2 sentinel (see prf_r2_variance_explain);
            # count them for the report without any extra signal scan.
            if cfg.refine_fitting_enabled:
                grid_fallback_stats["zero_signal"] += int(np.count_nonzero(r2_results_batch == -2.0))
                # per-vertex rejection detail: fold in the zero-signal reason (R2 == -2), offset the
                # batch-local indices to global vertex indices, keep only the flagged vertices.
                idx, rsn, ref = cls._select_fallback_records(batch_fallback_records, current_batch_idx, r2_batch=r2_results_batch)
                if idx.size:
                    fb_index_parts.append(idx)
                    fb_reason_parts.append(rsn)
                    fb_refined_parts.append(ref)

            # concatenate the batch results
            # NOTE: the refined timecourses are deliberately NOT accumulated. They are only needed to
            # compute this batch's R2 (just above); the one caller that wanted them across batches is
            # commented out in individual_run(), so growing a (num_vertices, num_frames) array by
            # repeated np.concatenate was several hundred MB of pure waste per file.
            if current_batch_idx == 0:
                valid_refined_prf_points_XY = valid_refined_prf_points_XY_batch
                r2_results = r2_results_batch
            else:
                valid_refined_prf_points_XY = np.concatenate((valid_refined_prf_points_XY, valid_refined_prf_points_XY_batch), axis = 0)                    
                r2_results = np.concatenate((r2_results, r2_results_batch), axis = 0)            

            # NOTE: release this batch's GPU arrays before the next iteration allocates its own. The
            # error matrix is (batch_size, num_model_signals) float64 -- 6.6 GiB at batch_size=1137 on
            # a 785k-point grid -- and `e` stayed bound across the loop boundary, so the next batch's
            # matrix was built while the previous one was still resident. That is a third full copy on
            # top of the two get_y_batch_size() budgets for, and it is what made <batches auto="true">
            # run out of memory: the sizing was right, the accounting was not.
            del e, best_fit_proj, Y_signals_batch_gpu

        grid_fallback_records = cls._finalize_fallback_records(fb_index_parts, fb_reason_parts, fb_refined_parts,
                                                               num_params=int(np.asarray(grid_steps).shape[0]),
                                                               param_columns=prf_model.fit_columns)
        params = prf_model.to_output(cp.asnumpy(valid_refined_prf_points_XY))
        extra_outputs = {name: params[:, col] for col, name in enumerate(prf_model.output_columns) if col >= 3}
        return valid_refined_prf_points_XY, r2_results, grid_fallback_stats, grid_fallback_records, extra_outputs

    ##########################################################---------------------------------RUN---------------------------------################################################
    @classmethod
    def _filter_existing_results(cls, cfg, items, get_result_path, report):
        """Drop the items whose result already exists (overwrite_mode == "skip").

        The skipped items are collected in the report instead of being printed one by one.
        Returns the items that still have to be analysed.
        """
        if getattr(cfg, "overwrite_mode", "false") != "skip":
            return items

        kept = []
        for item in items:
            result_filepath = get_result_path(item)
            if ResultFileWriter.result_exists(result_filepath):
                report.add_skipped(result_filepath)
            else:
                kept.append(item)

        if report.num_skipped:
            Logger.print_green_message(f"Skipping {report.num_skipped} analysis(es) - results already exist (see run report for the list).", print_file_name=False)

        return kept

    @classmethod
    def concatenated_run(cls, cfg, prf_model, prf_space, report):
        if prf_model.model_type in (SelectedPRFModel.DoG, SelectedPRFModel.CSS):
            raise NotImplementedError(f"the {cfg.pRF_model_details['model']} model supports individual runs only (concatenated runs: not yet)")
        # cfg = GEMpRFAnalysis.load_config(config_filepath=config_filepath) # load default config
        default_gpu_id = ggm.get_instance().default_gpu_id
        refinefit_on_gpu = cfg.is_refinefit_on_gpu & cfg.refine_fitting_enabled
        
        # data info
        required_concatenations_info = cls.get_concatenated_runs_data_files_info(cfg)

        # skip concatenations whose result already exists (in either hdf5 or json form)
        required_concatenations_info = cls._filter_existing_results(cfg, required_concatenations_info, lambda info: info.concatenation_result_filepath, report)
        if report.num_skipped and len(required_concatenations_info) == 0:
            Logger.print_green_message("All results already exist. Nothing to do.", print_file_name=False)
            return

        if len(required_concatenations_info) == 0:
            Logger.print_red_message("No data files found. Please check the specified paths in your XML configuration file. Aborting now...", print_file_name=False)
            return

        # dictionary to hold all the stimulus-task specific data
        task_specific_data_dict = {}
        class TaskSpecificData:
            def __init__(self, stimulus, O_gpu, prf_analysis):
                self.stimulus = stimulus
                self.O_gpu = O_gpu
                self.prf_analysis = prf_analysis

        # every task's stimulus first: the grid cut counts a pixel if any of the runs stimulates it
        stimuli = {}
        for concatenate_block_info in required_concatenations_info:
            for single_stimulus_info in concatenate_block_info.all_stimuli_info:
                if single_stimulus_info.stimulus_task not in stimuli:
                    stimuli[single_stimulus_info.stimulus_task] = GEMpRFAnalysis.load_stimulus(cfg, single_stimulus_info)
        cls.cut_low_coverage_grid_points(cfg, prf_space, prf_model, list(stimuli.values()))

        # NOTE: Compute TASK-SPECIFIC data, such as Stimulus, O_gpu, and Prediction signals (and their derivatives) for each stimulus
        for concatenate_block_info in required_concatenations_info:
            # NOTE: ----------------- STIMULUS SPECIFIC VARIABLES: load all the required stimulus for each participating input data in the concatenation
            for single_stimulus_info in concatenate_block_info.all_stimuli_info:
                stimulus_task_name = single_stimulus_info.stimulus_task 
                if stimulus_task_name not in task_specific_data_dict: 
                    task_specific_stimulus = stimuli[stimulus_task_name]
                    #...get Orthogonalization matrix
                    # NOTE: use the correct stimulus as the number of frames could be different!!!!!!!!!!!!!!
                    ortho_matrix_dim = task_specific_stimulus.NumFrames if (not task_specific_stimulus.HighTemporalResolutionEnabled) else task_specific_stimulus.NumFramesDownsampled
                    ortho_matrix = OrthoMatrix(nDCT=cfg.nDCT, num_frame_stimulus=ortho_matrix_dim) 
                    O_gpu = ortho_matrix.get_orthogonalization_matrix()
                    GemWriteToFile.get_instance().write_array_to_h5(O_gpu, variable_path=[f'model', f'{stimulus_task_name}', 'orthogonalization_matrix'], append_to_existing_variable=False)

                    prf_analysis = PRFAnalysis(prf_space=prf_space, stimulus=task_specific_stimulus) # to hold all the information about this analysis run,  # NOTE: PRFAnalysis class will be helpful for the concatenation runs, where you can store the results with different stimulus in corresponding objects (i.e. prf_analysis)                              
                    prf_analysis.orthonormalized_S_batches, prf_analysis.orthonormalized_dS_dtheta_batches_list = cls.compute_orthonormalized_signals(O_gpu=O_gpu, 
                                                                                                                                                prf_space= prf_space, 
                                                                                                                                                prf_model= prf_model, 
                                                                                                                                                stimulus= task_specific_stimulus,
                                                                                                                                                cfg = cfg,
                                                                                                                                                stimulus_task_name=stimulus_task_name) 

                    # add to dictionary
                    task_specific_data = TaskSpecificData(task_specific_stimulus, O_gpu, prf_analysis)
                    task_specific_data_dict[stimulus_task_name] = task_specific_data
                    # task_specific_data_dict[stimulus_task] = (stimulus, O_gpu, prf_analysis)
            
        # Same as in individual_run: release the synthesis transients before the fit starts asking
        # for its large contiguous error matrices.
        gpu_utils.release_pool_on_all_devices()

        # NOTE: Process each Concatenation Block
        class YSignalsInfo:
            def __init__(self, Y_signals_cpu, task_name):
                self.Y_signals_cpu = Y_signals_cpu
                self.task_name = task_name

        # grid spacing used by the refined-fit -> grid fallback (verbose only)
        grid_steps = prf_space.get_grid_steps()
        if cfg.refine_fitting_enabled:
            Logger.print_timing_message("Grid steps: " + ", ".join(f"{name}={step:.3f}" for name, step in zip(prf_model.fit_columns, grid_steps)) + f" (fallback threshold = {GEMpRFAnalysis.MAX_GRID_STEPS_AWAY}x)")

        counter = 0
        for concatenate_block_info in required_concatenations_info:
            counter += 1
            start_time = time.time()
            try:
                timer = PhaseTimer(enabled=cfg.write_debug_info)
                block_fallback_stats = cls._run_with_oom_retry(
                    lambda batch_size_override: cls._process_concatenation_block(
                        cfg, prf_model, prf_space, concatenate_block_info, task_specific_data_dict,
                        refinefit_on_gpu, default_gpu_id, YSignalsInfo,
                        counter, len(required_concatenations_info), start_time, timer=timer,
                        batch_size_override=batch_size_override),
                    input_desc=concatenate_block_info.concatenation_result_filepath,
                    default_gpu_id=default_gpu_id, report=report)
                timer.report()
                report.add_phase_timings(timer.totals)
            except Exception as exc:
                Logger.print_red_message(f"Analysis FAILED for {concatenate_block_info.concatenation_result_filepath}: {exc}", print_file_name=False)
                report.add_failed(concatenate_block_info.concatenation_result_filepath, exc)
                continue

            iteration_time = time.time() - start_time
            report.add_completed(concatenate_block_info.concatenation_result_filepath, iteration_time)
            if cfg.refine_fitting_enabled:
                report.add_grid_fallback(concatenate_block_info.concatenation_result_filepath, block_fallback_stats)
            print(f"Time taken for this analysis: {iteration_time}\n")

        print ("All files processed...")

    @classmethod
    def _process_concatenation_block(cls, cfg, prf_model, prf_space, concatenate_block_info, task_specific_data_dict,
                                     refinefit_on_gpu, default_gpu_id, YSignalsInfo,
                                     counter, num_concatenation_blocks, start_time, timer=None,
                                     batch_size_override=None):
        """Run a single concatenation block. Raises on failure; the caller records it in the run report.

        Returns ``(block_fallback_stats, block_fallback_records)``: the per-block grid-fallback stats
        dict (how many vertices reverted to the grid point and why) and the per-vertex rejection
        detail for the h5 /grid_fallback group. NOTE: the concatenated path deliberately does not
        recompute the per-task error for validation (too costly across all stimuli), so the
        parameter-based reasons (nan / too-far) are applied here before the model timecourses are
        synthesised; the worse-error and zero-signal reasons are not evaluated on this path
        (reported as 0).
        """
        estimate_parts, r2_parts = [], []
        timer = timer if timer is not None else PhaseTimer(enabled=False)
        grid_steps = prf_space.get_grid_steps()
        block_fallback_stats = {key: 0 for key in cls.FALLBACK_STAT_KEYS}
        # per-vertex rejection detail for the h5 /grid_fallback group (only flagged vertices)
        fb_index_parts, fb_reason_parts, fb_refined_parts = [], [], []
        # Collect Y-Signals
        arr_Y_signals_cpu = []
        num_concatenation_items = len(concatenate_block_info.filepaths_to_be_concatenated)
        for concat_item_idx in range(num_concatenation_items):
            input_data_filepath = concatenate_block_info.filepaths_to_be_concatenated[concat_item_idx]
            task_name = concatenate_block_info.input_data_info_to_be_concatenated[concat_item_idx].get("task")
            if not os.path.exists(input_data_filepath):
                raise InputFileMissingError(f"Input source file does not exist: {input_data_filepath}")

            Logger.print_green_message(f"Processing-{counter}/{num_concatenation_blocks} data file: {input_data_filepath}", print_file_name=False)
            measured_data_filepath = input_data_filepath

            # y-signals
            y_data = ObservedData(data_source=DataSource.measured_data)
            Y_signals_cpu = y_data.get_y_signals(measured_data_filepath)
            # every concatenated item is fitted against its own task's stimulus, so each one has to
            # be checked against that stimulus and its own input file
            validate_stimulus_timing(task_specific_data_dict[task_name].stimulus, Y_signals_cpu.shape[0],
                                     y_data.repetition_time, measured_data_filepath)
            y_signals_info = YSignalsInfo(Y_signals_cpu, task_name)
            arr_Y_signals_cpu.append(y_signals_info)
            # arr_Y_signals_cpu.append((Y_signals_cpu, task_name))

        ###################
        # process Y-BATCHES
        ###################               
        # json_data = None   
        total_y_signals = arr_Y_signals_cpu[0].Y_signals_cpu.shape[1]
        batch_size = cls.get_y_batch_size(cfg, total_y_signals, len(prf_space.multi_dim_points_cpu),
                                          override=batch_size_override)
        for current_batch_idx in range(0, total_y_signals, batch_size):    
            # go through all datasets and compute error terms for each run
            # arr_e_cpu = None #cp.empty((num_runs, batch_size, num_signals)) #[]
            # ...the runs are summed straight into one error matrix; the old code kept every run's
            # matrix alive, stacked them (a full extra copy) and only then summed
            concatenated_e = None
            Y_signals_batch_gpu_list = []
            for concat_item_idx in range(num_concatenation_items):                                
                # current Y-BATCH, for current dataset
                Y_signals_batch_gpu = ggm.get_instance().execute_cupy_func_on_default(cp.asarray, cupy_func_args=((arr_Y_signals_cpu[concat_item_idx].Y_signals_cpu)[:, current_batch_idx: current_batch_idx + batch_size],))                                        
                Y_signals_batch_gpu_list.append(Y_signals_batch_gpu)            
                Y_signals_batch_cpu = (arr_Y_signals_cpu[concat_item_idx].Y_signals_cpu)[:, current_batch_idx: current_batch_idx + batch_size]
                num_Y_signals_in_batch = Y_signals_batch_cpu.shape[1] # this is just the number of Y-signals in the current batch, it is independent of the task-name
                current_data_task = arr_Y_signals_cpu[concat_item_idx].task_name
                with timer.phase("grid search"):
                    concatenated_e = GridFit.compute_error_matrix(Y_signals_gpu=Y_signals_batch_gpu,
                                                                  S_prime_cm_gpu_batches=task_specific_data_dict[current_data_task].prf_analysis.orthonormalized_S_batches,
                                                                  out=concatenated_e,
                                                                  accumulate=concatenated_e is not None)

            # current Y-BATCH concatenated best fit.
            # NOTE: the index array has to live on the same side as multi_dim_points_[cpu|gpu] below,
            # so it follows isResultOnGPU -- not refinefit_on_gpu, which disagrees with it whenever
            # refine fitting is switched off.
            isResultOnGPU = ((cfg.is_refinefit_on_gpu & cfg.refine_fitting_enabled) | (not cfg.refine_fitting_enabled))
            with cp.cuda.Device(default_gpu_id):
                best_fit_proj = cp.nanargmax(concatenated_e, axis=1)
            if not isResultOnGPU:
                best_fit_proj = cp.asnumpy(best_fit_proj)

            #  current Y-BATCH refine fit
            refined_matching_results_XY = None
            coarse_pRF_estimations = None
            if cfg.refine_fitting_enabled:
                # gather e at the neighbourhood of each winner, then release the full matrix before
                # the derivative terms are evaluated into the same small shape
                with timer.phase("neighbour columns"):
                    neighbour_columns = RefineFit.get_neighbour_columns(prf_space, best_fit_proj)
                with timer.phase("derivative gather"):
                    e_neighbour_terms = GridFit.gather_neighbour_terms(concatenated_e, neighbour_columns)
                    del concatenated_e

                    de_neighbour_terms = None
                    for concat_item_idx in range(num_concatenation_items):
                        current_data_task = arr_Y_signals_cpu[concat_item_idx].task_name
                        de_neighbour_terms = GridFit.accumulate_derivative_neighbour_terms(
                            Y_signals_gpu=Y_signals_batch_gpu_list[concat_item_idx],
                            dS_prime_dtheta_cm_gpu_batches_list=task_specific_data_dict[current_data_task].prf_analysis.orthonormalized_dS_dtheta_batches_list,
                            neighbour_columns=neighbour_columns,
                            out=de_neighbour_terms)

                    refine_input_vecs = GridFit.build_refine_input_vectors(e_neighbour_terms, de_neighbour_terms, refinefit_on_gpu)
                    del e_neighbour_terms, de_neighbour_terms

                with timer.phase("refine solve"):
                    refined_matching_results_XY = RefineFit.get_refined_fit_results(prf_space=prf_space,
                                                                                    best_fit_proj=best_fit_proj,
                                                                                    refine_input_vecs=refine_input_vecs,
                                                                                    neighbour_columns=neighbour_columns)
                del refine_input_vecs
                # parameter-based fallback (nan / too-far) applied before signal synthesis,
                # so reverted vertices get the correct grid-point timecourse below.
                coarse_pRF_estimations = (prf_space.multi_dim_points_cpu, prf_space.multi_dim_points_gpu)[isResultOnGPU][best_fit_proj]
                refined_matching_results_XY = cls.apply_trust_region(refined_matching_results_XY, coarse_pRF_estimations, grid_steps, cfg,
                                                                     cls.grid_bounds(prf_space, prf_model))
                refined_matching_results_XY, batch_fallback_stats, batch_fallback_records = cls.apply_grid_fallback(refined_matching_results_XY, coarse_pRF_estimations, grid_steps, prf_model=prf_model)
                for key in block_fallback_stats:
                    block_fallback_stats[key] += batch_fallback_stats[key]
                # per-vertex rejection detail (nan / too-far only on this path; no zero-signal R2 here)
                idx, rsn, ref = cls._select_fallback_records(batch_fallback_records, current_batch_idx)
                if idx.size:
                    fb_index_parts.append(idx)
                    fb_reason_parts.append(rsn)
                    fb_refined_parts.append(ref)
            else:
                coarse_pRF_estimations = (prf_space.multi_dim_points_cpu, prf_space.multi_dim_points_gpu)[isResultOnGPU][best_fit_proj]
                block_fallback_stats["total"] += int(coarse_pRF_estimations.shape[0])
                                        
            # Refined-result validation is skipped here: it would require recomputing with every task's stimulus, which is expensive.
            # # coarse_pRF_estimations = prf_space.multi_dim_points_cpu[best_fit_proj_cpu]
            # # valid_refined_prf_points_XY_batch = GEMpRFAnalysis.get_valid_refined_data(refined_matching_results_XY, 
            # #                                                                           Y_signals_gpu=Y_signals_batch_gpu, # NOTE: here we would need to pass the list of signals for all concatenated_item
            # #                                                                           O_gpu=O_gpu, 
            # #                                                                           prf_model=prf_model, 
            # #                                                                           stimulus=stimulus,  # NOTE: here we would need to pass the list of stimuli required for each concatenated_item
            # #                                                                           coarse_e_cpu=e_cpu, 
            # #                                                                           best_fit_proj_cpu=best_fit_proj_cpu, 
            # #                                                                           coarse_pRF_estimations=coarse_pRF_estimations)

            # Final results 
            valid_refined_prf_points_XY_batch = (coarse_pRF_estimations, refined_matching_results_XY)[cfg.refine_fitting_enabled]

            valid_refined_S_cpu_batch_list = []
            for concat_item_idx in range(num_concatenation_items):
                stimulus_task_name = arr_Y_signals_cpu[concat_item_idx].task_name
                task_specific_stimulus = task_specific_data_dict[stimulus_task_name].stimulus
                valid_refined_S_cpu_batch = GEMpRFAnalysis.get_refined_signals_cpu(valid_refined_prf_points_XY_batch, prf_model, task_specific_stimulus, cfg)
                valid_refined_S_cpu_batch_list.append(valid_refined_S_cpu_batch)

            # current Y-BATCH compute concatenated R2        
            numerators_gpu = cp.empty((num_concatenation_items, num_Y_signals_in_batch))
            denominators_gpu = cp.empty((num_concatenation_items, num_Y_signals_in_batch))
            # ...compute the numerator and denominator terms for each run's dataset individually using the above computed Refinement results. 
            # ...The O_gpu signals depend on the Stimulus so, send the correct one !!!
            for concat_item_idx in range(num_concatenation_items):
                stimulus_task_name = arr_Y_signals_cpu[concat_item_idx].task_name
                task_specific_stimulus = task_specific_data_dict[stimulus_task_name].stimulus
                task_specific_O_gpu = task_specific_data_dict[stimulus_task_name].O_gpu
                num_gpu, den_gpu = R2.get_r2_numerator_denominator_terms(Y_signals_batch_gpu_list[concat_item_idx], 
                                                                         task_specific_O_gpu, 
                                                                         valid_refined_prf_points_XY_batch, 
                                                                         valid_refined_S_cpu_batch_list[concat_item_idx])
                numerators_gpu[concat_item_idx] = num_gpu
                denominators_gpu[concat_item_idx] = den_gpu

            ## ...compute overall r2 for current Y-BATCH
            r2_numerator_term = cp.sum(numerators_gpu, axis=0)
            r2_inverse_term = (cp.sum(denominators_gpu, axis=0)) ** (-1)
            r2_result_batch = cp.where(r2_numerator_term>0, 1 - r2_numerator_term * r2_inverse_term, r2_numerator_term) 
            estimate_parts.append(np.asarray(cp.asnumpy(valid_refined_prf_points_XY_batch)))
            r2_parts.append(np.asarray(cp.asnumpy(r2_result_batch)).ravel())

            # print ("Refined fitting done...")

        block_fallback_records = cls._finalize_fallback_records(fb_index_parts, fb_reason_parts, fb_refined_parts,
                                                                num_params=int(np.asarray(grid_steps).shape[0]),
                                                                param_columns=prf_model.fit_columns)

        # Write the full results of the current concatenation block to file
        block_params_xy = prf_model.to_output_xy_sigma(np.concatenate(estimate_parts, axis=0))
        coverage = cls.compute_stimulus_coverage(block_params_xy, [d.stimulus for d in task_specific_data_dict.values()])
        ResultFileWriter.write(
            filepath=concatenate_block_info.concatenation_result_filepath,
            params_xy=block_params_xy,
            r2=np.concatenate(r2_parts),
            cfg=cfg,
            input_filepaths=concatenate_block_info.filepaths_to_be_concatenated,
            stimulus_filepath=cfg.stimulus.get('directory', cfg.stimulus.get('filepath', '')),
            run_type='concatenated',
            duration_sec=time.time() - start_time,
            grid_steps=prf_model.output_grid_steps(grid_steps),
            grid_fallback_records=block_fallback_records,
            extra_params=None if coverage is None else {"stimulus_coverage": coverage},
        )

        Logger.print_green_message(f"Results written to file: {concatenate_block_info.concatenation_result_filepath}", print_file_name=False)

        return block_fallback_stats

    @classmethod
    def individual_run(cls, cfg, prf_model, prf_space, report):
        # time
        start_time = time.time()

        # data info
        measured_data_list, result_filepaths_list = cls.get_single_run_data_files_info(cfg)

        # skip inputs whose result already exists (in either hdf5 or json form)
        kept_pairs = cls._filter_existing_results(cfg, list(zip(measured_data_list, result_filepaths_list)), lambda pair: pair[1], report)
        measured_data_list = [pair[0] for pair in kept_pairs]
        result_filepaths_list = [pair[1] for pair in kept_pairs]
        if report.num_skipped and len(measured_data_list) == 0:
            Logger.print_green_message("All results already exist. Nothing to do.", print_file_name=False)
            return

        if len(measured_data_list) == 0:
            Logger.print_red_message("No data files found. Please check the specified paths in your XML configuration file. Aborting now...", print_file_name=False)
            return

        GemWriteToFile.get_instance().write_array_to_h5(np.array(measured_data_list), variable_path=['input_data', 'measured_data_list'], append_to_existing_variable=False)

        # stimulus
        _t_stimulus = time.time()
        if cfg.bids['@enable'] == "True":
            stimulus_info = GemBidsHandler.get_stimulus_info(stimulus_dir = cfg.stimulus['directory'], stimulus_name = cfg.bids['individual']['task'])
        else:
            stimulus_info = GemBidsHandler.get_non_bids_stimulus_info(cfg)
        stimulus = GEMpRFAnalysis.load_stimulus(cfg, stimulus_info)
        report.set_setup_timing(stimulus_sec=time.time() - _t_stimulus)
        cls.cut_low_coverage_grid_points(cfg, prf_space, prf_model, stimulus)

        #...get Orthogonalization matrix
        ortho_matrix_dim = stimulus.NumFrames if (not stimulus.HighTemporalResolutionEnabled) else stimulus.NumFramesDownsampled
        ortho_matrix = OrthoMatrix(nDCT=cfg.nDCT, num_frame_stimulus=ortho_matrix_dim)
        O_gpu = ortho_matrix.get_orthogonalization_matrix() # (cp.eye(stim_frames)  - cp.dot(R_gpu, R_gpu.T))
        GemWriteToFile.get_instance().write_array_to_h5(O_gpu, variable_path=['model', 'orthogonalization_matrix'], append_to_existing_variable=False)


        #...compute Model Signals
        _t_model_signals = time.time()
        # the DoG is evaluated from a Gaussian basis: its signals are the ones synthesized
        is_dog = prf_model.model_type == SelectedPRFModel.DoG
        signal_model, signal_space = prf_model.basis(prf_space) if is_dog else (prf_model, prf_space)
        prf_analysis = PRFAnalysis(prf_space=signal_space, stimulus=stimulus) # to hold all the information about this analysis run,  # NOTE: PRFAnalysis class will be helpful for the concatenation runs, where you can store the results with different stimulus in corresponding objects (i.e. prf_analysis)
        prf_analysis.orthonormalized_S_batches, prf_analysis.orthonormalized_dS_dtheta_batches_list = cls.compute_orthonormalized_signals(O_gpu=O_gpu,
                                                                                                                                    prf_space= signal_space,
                                                                                                                                    prf_model= signal_model,
                                                                                                                                    stimulus= stimulus,
                                                                                                                                    cfg = cfg)
        if is_dog:
            prf_analysis.dog_fit = DoGFit(prf_space, signal_space, signal_model, prf_analysis.orthonormalized_S_batches,
                                          prf_analysis.orthonormalized_dS_dtheta_batches_list)
        estimate = cls.get_dog_estimations if is_dog else cls.get_pRF_estimations
        report.set_setup_timing(model_signals_sec=time.time() - _t_model_signals)
        # Synthesis reserves far more pool than the fit keeps (a 15k model-curve chunk is 10.1 GiB at
        # 301x301). Give those blocks back now, or the pool holds ~98% of the card in fragments and
        # the first error matrix fails to allocate while free memory still reads in the tens of GB.
        gpu_utils.release_pool_on_all_devices()
        Logger.print_green_message("model signals computed...", print_file_name=False)

        # # end time
        # end_time = time.time()
        # iteration_time = end_time - start_time     
        # print(iteration_time)  
        # iteration_times = []       
        
        # grid spacing used by the refined-fit -> grid fallback (verbose only)
        grid_steps = prf_space.get_grid_steps()
        if cfg.refine_fitting_enabled:
            Logger.print_timing_message("Grid steps: " + ", ".join(f"{name}={step:.3f}" for name, step in zip(prf_model.fit_columns, grid_steps)) + f" (fallback threshold = {GEMpRFAnalysis.MAX_GRID_STEPS_AWAY}x)")

        # pRF Estimations
        file_processed_counter = 1
        data_src = []
        # data_idx = 0
        # for i in range(10):
        for data_idx in range(len(measured_data_list)):
            measured_data_filepath = measured_data_list[data_idx]

            # check if input file exists
            if not os.path.exists(measured_data_filepath):
                exc = InputFileMissingError(f"Input source file does not exist: {measured_data_filepath}")
                Logger.print_red_message(str(exc), print_file_name=False)
                report.add_failed(measured_data_filepath, exc)
                file_processed_counter += 1
                continue

            start_time = time.time()
            Logger.print_green_message(f"Processing file ({file_processed_counter}/{len(measured_data_list)}): {measured_data_filepath}", print_file_name=False)
            file_processed_counter += 1

            try:
                timer = PhaseTimer(enabled=cfg.write_debug_info)
                valid_refined_prf_points_XY, r2_results, grid_fallback_stats, grid_fallback_records, extra_outputs = GEMpRFAnalysis._run_with_oom_retry(
                    lambda batch_size_override: estimate(
                        cfg, O_gpu, prf_space, prf_model, stimulus, prf_analysis,
                        measured_data_filepath, timer=timer,
                        batch_size_override=batch_size_override),
                    input_desc=measured_data_filepath,
                    default_gpu_id=ggm.get_instance().default_gpu_id, report=report)
                # profiler.disable()
                # stats = pstats.Stats(profiler, stream=profile_stream)
                # stats.strip_dirs().sort_stats("cumulative").print_stats(20)  # Top 20 most time-consuming calls
                # print(profile_stream.getvalue())


                # write results to file.
                # NOTE: to store the refined timecourses too, re-add the per-batch accumulation of
                # valid_refined_S_cpu in get_pRF_estimations() and pass it as modelpred=.
                _t_write = time.time()
                # ResultFileWriter is deliberately numpy-only (it must not import anything that pulls
                # in cupy), and these come back on the device whenever the refinement ran on the GPU.
                params_xy_host = prf_model.to_output_xy_sigma(cp.asnumpy(valid_refined_prf_points_XY))
                coverage = GEMpRFAnalysis.compute_stimulus_coverage(params_xy_host, stimulus)
                ResultFileWriter.write(
                    filepath=result_filepaths_list[data_idx],
                    params_xy=params_xy_host,
                    r2=cp.asnumpy(r2_results),
                    cfg=cfg,
                    input_filepaths=[measured_data_filepath],
                    stimulus_filepath=os.path.join(stimulus_info.stimulus_dir, stimulus_info.stimulus_filename),
                    run_type='individual',
                    duration_sec=time.time() - start_time,
                    grid_steps=prf_model.output_grid_steps(grid_steps),
                    grid_fallback_records=grid_fallback_records,
                    extra_params={**extra_outputs, **({} if coverage is None else {"stimulus_coverage": coverage})},
                )
                timer.add("result write", time.time() - _t_write)
                timer.report()
                report.add_phase_timings(timer.totals)
            except Exception as exc:
                Logger.print_red_message(f"Analysis FAILED for {measured_data_filepath}: {exc}", print_file_name=False)
                report.add_failed(measured_data_filepath, exc)
                continue

            # information
            Logger.print_green_message(f"Results written to file: {result_filepaths_list[data_idx]}", print_file_name=False)
            data_src.append(measured_data_filepath)

            # end time
            end_time = time.time()
            iteration_time = end_time - start_time
            report.add_completed(measured_data_filepath, iteration_time)
            if cfg.refine_fitting_enabled:
                report.add_grid_fallback(measured_data_filepath, grid_fallback_stats)
            # iteration_times.append(iteration_time)
            print(f"Time taken for this analysis: {iteration_time}\n")

            # write the time taken for each iteration
            # csv_filepath = r"D:\results\gem-paper-simulated-data\analysis\05\BIDS\derivatives\time_records\v2_iteration_times_151x151x16.csv"
            # csv_filepath = r"/ceph/mri.meduniwien.ac.at/projects/physics/fmri/data/tests/gem-paper-simulated-data/analysis/05/BIDS/derivatives/time_records/v2_iteration_times_151x151x16--RefinefitScipy.csv"
            # df = pd.DataFrame({'DataSrc': data_src, 'Time (seconds)': iteration_times})
            # df.to_csv(csv_filepath, index=False)
        print ("All files processed...")

      

    @classmethod
    def run(cls, cfg, prf_model, prf_space, report):
        # Run the analysis (Concatenation or Individual Run)
        if cfg.bids['@enable'] == "True" and cfg.bids['@run_type'].lower() == "concatenated":
            GEMpRFAnalysis.concatenated_run(cfg, prf_model, prf_space, report)
        else:
            GEMpRFAnalysis.individual_run(cfg, prf_model, prf_space, report)

        return 0


# # ################################################---------------------------------MAIN---------------------------------################################################
# # # run the main function
# # if __name__ == "__main__":    
# #     start_time = datetime.datetime.now()

# #     print ("Running the GEM pRF Analysis...")
# #     # from gem.run.run_gem_prf_analysis import GEMpRFAnalysis
# #     # GEMpRFAnalysis.run()    
# #     # cProfile.run('GEMpRFAnalysis.run()', sort='cumulative')

# #     # Run the profiling
# #     # profiler = cProfile.Profile()
# #     # profiler.enable()

# #     config_filepath = os.path.join(os.path.dirname(__file__), '..', 'configs', 'analysis_configs', 'analysis_config.xml')

# #     # config_filepath = r'D:\code\sid-git\fmri\gem\configs\default_config\new_concatenationDummyTest_config.xml'
# #     # GEMpRFAnalysis.concatenated_run(config_filepath)
# #     print("Starting GEM analysis...")
# #     GEMpRFAnalysis.run(config_filepath)
# #     # profiler.disable()

# #     # print time taken
# #     print(f"Complete Time taken: {datetime.datetime.now() - start_time}")

# #     # # Specify the file name to save the profiling results
# #     # output_file = '/ceph/mri.meduniwien.ac.at/projects/physics/fmri/data/tests/gem-paper-simulated-data/analysis/05/BIDS/derivatives/prfanalyze-gem/analysis-05/sub-100000/ses-0n0/profiling_results.txt'

# #     # # Dump the profiling statistics to the specified file
# #     # with open(output_file, 'w') as f:
# #     #     stats = pstats.Stats(profiler, stream=f)
# #     #     stats.sort_stats('cumulative')
# #     #     stats.print_stats()
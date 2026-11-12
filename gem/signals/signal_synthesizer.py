# -*- coding: utf-8 -*-

"""
"@Author  :   Siddharth Mittal",
"@Version :   1.0",
"@Contact :   siddharth.mittal@meduniwien.ac.at",
"@License :   (C)Copyright 2024-2025, Siddharth Mittal",
"@Desc    :   None",     
"""

import math
from concurrent.futures import ThreadPoolExecutor
import os
import sys
from typing import List
import numpy as np
import cupy as cp
from enum import Enum

from gem.model.prf_stimulus import Stimulus
from gem.model.prf_model import PRFModel
from gem.space.PRFSpace import PRFSpace
from gem.utils.hpc_cupy_utils import HpcUtils as gpu_utils
from gem.utils.gem_write_to_file import GemWriteToFile
from gem.utils.logger import Logger
from gem.utils.gem_gpu_manager import GemGpuManager as ggm


#: model curves (and their timecourses) synthesized per chunk, at most
CHUNK_BYTES = 2 * 1024 ** 3


class SignalSynthesizer:
    # CUDA allows at most 65535 blocks along the y dimension of a grid. The kernels stride over
    # blockIdx.y, so a chunk with more curves than this is covered in several passes.
    MAX_GRID_DIM_Y = 65535

    @classmethod
    def __set_kernel_config(cls, num_model_curves : int, num_pixels : int):
        """Block and grid for the model-curve kernels: threads along pixels, blocks along curves.

        This used to launch one thread per pRF point (`num_xThreads = num_model_curves`, blocks of
        512), which for a 15,000-curve chunk is ceil(15000/512) = 30 blocks -- fewer blocks than a
        V100 has SMs, leaving five eighths of the device idle, with far too few resident warps to
        hide memory latency. Each thread then walked its entire curve, so lanes within a warp wrote
        addresses `num_pixels` doubles apart and every store became its own memory transaction.

        Mapping consecutive threads to consecutive pixels instead makes the writes coalesced and
        gives the launch ceil(num_pixels / 256) x num_curves blocks, which fills the device. The
        arithmetic per output element is unchanged, so the model curves are identical.
        """
        block_dim = (256, 1, 1)
        blocks_over_pixels = max(1, (num_pixels + block_dim[0] - 1) // block_dim[0])
        blocks_over_curves = max(1, min(num_model_curves, cls.MAX_GRID_DIM_Y))
        grid_dim = (blocks_over_pixels, blocks_over_curves, 1)
        return block_dim, grid_dim

    """Compute the model curves (Gaussian curves, DoG curves, etc.) based on the selected PRF model"""
    @classmethod
    def compute_signals_on_gpu(cls, stimulus_data_selected_gpu, pixel_x, pixel_y, cuda_kernel, multi_dim_points_gpu, num_dimension):
        """Model signals (curves, frames): the kernel's model curves at the pixels (pixel_x, pixel_y), times the stimulus
        at those pixels (pixels, frames)."""
        num_model_curves, num_pixels = len(multi_dim_points_gpu), len(pixel_x)
        # every element is written by the kernel (threads over pixels, a grid-stride over curves): no memset
        model_curves = cp.empty((num_model_curves, num_pixels), dtype=cp.float64)
        block_dim, grid_dim = SignalSynthesizer.__set_kernel_config(num_model_curves=num_model_curves, num_pixels=num_pixels)
        cuda_kernel(grid_dim, block_dim, (model_curves, multi_dim_points_gpu.ravel(), pixel_x, pixel_y,
                                          np.int32(num_dimension), np.int32(num_pixels), np.int32(num_model_curves)))
        return cp.dot(model_curves, stimulus_data_selected_gpu)

    @classmethod
    def get_stimulus_data_on_selected_gpu(cls, stimulus : Stimulus, selected_device_id : int, neural : bool = False):
        """The stimulus at the pixels it ever reaches, (pixels, frames) -- before the HRF if ``neural`` (models
        nonlinear before the HRF) -- and those pixels' x and y, cached per device on the stimulus. The others add
        exactly 0 to every signal, so the model curves are only evaluated here (coimbra24: 56% of the 301^2 pixels).
        The cache lives on the stimulus, so it is released with it; uploading on every call grew with the batch count
        (hundreds of GB per hemisphere)."""
        cache = stimulus.__dict__.setdefault("_per_device_stimulated_data", {})
        key = (selected_device_id, bool(neural))
        if key not in cache:
            idx, pixel_x, pixel_y = stimulus.stimulated_pixels
            data = stimulus.neural_data_cpu if neural else stimulus.stimulus_data_cpu
            with cp.cuda.Device(selected_device_id):
                cache[key] = (cp.asarray(data[idx]), cp.asarray(pixel_x), cp.asarray(pixel_y))
        return cache[key]

    @classmethod
    def hrf_convolve(cls, timecourses, hrf_curve):
        """Causal convolution of (n, T) timecourses with the HRF, truncated to T -- the convolution that
        Stimulus.compute_hrf_convolved_stimulus_data applies to the stimulus -- as one product with the (T, T)
        convolution matrix (NumPy or CuPy). An FFT per chunk was ~70% of CSS's synthesis (coimbra24, 2026-11-10)."""
        return timecourses @ cls.hrf_matrix(hrf_curve, timecourses.shape[1], cp.get_array_module(timecourses)).T

    @staticmethod
    def hrf_matrix(hrf_curve, T, xp):
        """The (T, T) causal convolution matrix H[t, s] = hrf[t - s] (0 <= t - s < len(hrf)) of hrf_convolve."""
        hrf = xp.asarray(hrf_curve, dtype=xp.float64)
        lag = xp.arange(T)[:, None] - xp.arange(T)[None, :]
        return xp.where((lag >= 0) & (lag < len(hrf)), hrf[xp.clip(lag, 0, len(hrf) - 1)], 0.0)

    @classmethod
    def downsample_frame_indices(cls, stimulus : Stimulus, stim_frames : int):
        """Frame indices kept when a high-temporal-resolution stimulus is downsampled, or None.

        They depend only on the stimulus -- not on the signals, and not on which chunk a signal was
        synthesized in -- so they can be computed once up front and applied to each finished chunk.
        """
        if not stimulus.HighTemporalResolutionEnabled:
            return None

        if stim_frames < stimulus.NumFramesDownsampled: # i.e. if the number of frames in stimulus is less than the downsampled length
            Logger.print_red_message(f"Number of frames in provided stimulus ({stim_frames}) is less than the specified downsampled length ({stimulus.NumFramesDownsampled}).\
                                     \nPlease check your config file (high_temporal_resolution) and/or stimulus.", print_file_name=False)
            sys.exit(1)

        idx = np.linspace(0, stim_frames, stimulus.NumFramesDownsampled, endpoint=False, dtype=int)
        slice_time_ref_adjusted_step_size = (np.diff(idx).mean() * stimulus.SliceTimeRef).round().astype(int)
        return (idx + slice_time_ref_adjusted_step_size).astype(int)

    @classmethod
    def get_available_gpus(cls, total_model_signals, cfg):
        if( total_model_signals > 1) & (gpu_utils.get_number_of_gpus() > 1):
            # NOTE: CUDA_VISIBLE_DEVICES need not be set -- CuPy then sees every device. Reading it
            # unguarded raised KeyError on a multi-GPU box that was simply started without it.
            visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
            if visible_devices:
                available_gpus = list(map(int, visible_devices.split(',')))
            else:
                available_gpus = list(range(gpu_utils.get_number_of_gpus()))
            num_gpus = len(available_gpus)
        else:
            # we don't need to use multiple GPUs for a single signal
            num_gpus = 1
            available_gpus = [0]

        return available_gpus, num_gpus



    @classmethod
    def compute_signals_batches(cls, prf_multi_dim_points_cpu : np.ndarray, points_indices_mask : np.ndarray,  prf_model : PRFModel, stimulus : Stimulus, derivative_wrt=None, orthonormalized_model_signals : cp.ndarray = None, cfg = None, outputs=None):
        """Model signals (``derivative_wrt`` None) or their derivative w.r.t. parameter ``derivative_wrt``, as row-major
        batches (one per GPU). ``outputs``: a list of such ``derivative_wrt`` values computed in one pass over the
        chunks -- the chunking, the points and, for a model nonlinear before the HRF, the Gaussians' drives are shared
        -- returning one list of batches per output. ``prf_model`` may be a list: the regressors of one model that
        share its Gaussians' drives (PRFModel.shared_drives: DN), all computed from the same drives -- then one list of
        batches per (regressor, output), regressor by regressor."""
        single = outputs is None
        outputs = [derivative_wrt] if single else list(outputs)
        models = list(prf_model) if isinstance(prf_model, (list, tuple)) else [prf_model]
        prf_model = models[0]
        # select the points for which the signals needs to be computed: apply the mask to the points
        if points_indices_mask is None:
            multi_dim_points_cpu = prf_multi_dim_points_cpu # prf_space.multi_dim_points_cpu
        else:
            multi_dim_points_cpu = prf_multi_dim_points_cpu[points_indices_mask] # prf_space.multi_dim_points_cpu[points_indices_mask]

        stim_frames = stimulus.data_shape()[2]
        single_timecourse_length = stim_frames
        model_curve_length = len(stimulus.stimulated_pixels[0])           # the curves are evaluated at these pixels only

        # Every model signal is synthesized across the stimulus' full frame count -- the whole point
        # of high_temporal_resolution is that the HRF-convolved stimulus and the model timecourses
        # are formed on the fine time grid -- and only the finished signal is thinned out to the
        # frames the scanner sampled.
        # NOTE: that thinning now happens per chunk instead of once the whole per-GPU buffer had been
        # filled. A chunk holds complete signals, so it is the same operation on the same finished
        # timecourses; what changes is that only one chunk, rather than the entire buffer, is ever
        # held at the full frame count. On a single GPU the buffer is the whole grid: 942k signals x
        # 2400 frames = 18.1 GB had to be alive to produce 2.9 GB of downsampled signals.
        downsampled_frame_indices = cls.downsample_frame_indices(stimulus, stim_frames)
        output_timecourse_length = single_timecourse_length if downsampled_frame_indices is None else len(downsampled_frame_indices)

        # # total_signals = len(prf_space.multi_dim_points_cpu)             
        total_signals = len(prf_multi_dim_points_cpu)             
        # A model that is nonlinear before the HRF (CSS: (G . S)^n; DN) cannot use the HRF-convolved stimulus. Its
        # chunks sum each of its Gaussians over the stimulus itself (u = G . S, and dG . S for a derivative), map them
        # through the model's nonlinearity (neural_response) and only then convolve with the HRF: two curve sets and
        # ~4 timecourses per Gaussian and signal.
        nonlinear = getattr(prf_model, "nonlinear_before_hrf", False)
        num_gaussians = getattr(prf_model, "num_kernel_sets", 1) if nonlinear else 1
        per_signal_and_model_curve_required_mem_gb = ((single_timecourse_length * (4 * num_gaussians if nonlinear else 1) + model_curve_length * (2 if nonlinear else 1)) * 8) / (1024 ** 3) # 8 bytes per float64
        pixel_area = stimulus.pixel_area if nonlinear else None
        
        # an output: None -> the model curves, k -> the derivative w.r.t. the model's k-th parameter
        kernel_of = lambda wrt: prf_model.model_curves_kernel if wrt is None or nonlinear else prf_model.derivatives_kernels_list[int(wrt)]  # noqa: E731

        available_gpus, num_gpus = SignalSynthesizer.get_available_gpus(total_signals, cfg)

        per_gpu_assigned_batch_size = np.max([1, int(total_signals / num_gpus) + 1]) # NOTE: "+1" to deal with the case where the division is fractional

        def synthesize_on(gpu_idx):
            """This GPU's share of the points: one batch per output.

            Everything the chunks read from the host -- the share's points as the kernels take them, the downsampled
            frames, the HRF matrix -- is copied once, before the chunks: a copy from pageable host memory waits until
            the GPU has finished all queued work, so copies inside the loop made the GPU idle while Python set up each
            next chunk (coimbra24 DN, 2026-11-11: 35k such copies, GPUs ~50% busy during the synthesis)."""
            selected_gpu_id = gpu_idx
            with cp.cuda.Device(selected_gpu_id):
                # get stimulus data on the selected GPU
                stimulus_data, pixel_x, pixel_y = SignalSynthesizer.get_stimulus_data_on_selected_gpu(stimulus=stimulus, selected_device_id=selected_gpu_id, neural=nonlinear)
                first_row = gpu_idx * per_gpu_assigned_batch_size
                rows_on_gpu = max(0, min(per_gpu_assigned_batch_size, total_signals - first_row))
                batches_current_gpu = [cp.zeros((rows_on_gpu, output_timecourse_length), dtype=cp.float64) for _ in models for _ in outputs]
                share =multi_dim_points_cpu[first_row:first_row + rows_on_gpu]
                upload = lambda a: cp.ascontiguousarray(cp.asarray(a))   # noqa: E731
                if nonlinear:
                    sets_gpu, params_gpu_all = [upload(s) for s in prf_model.kernel_point_sets(share)], upload(share)
                    H = SignalSynthesizer.hrf_matrix(stimulus.hrf_curve, single_timecourse_length, cp)
                else:
                    kernel_points_gpu = upload(prf_model.kernel_points(share))
                frames_gpu = None if downsampled_frame_indices is None else cp.asarray(downsampled_frame_indices)

                available_bytes = gpu_utils.device_available_mem_bytes(device_id=selected_gpu_id)                                
                possible_batch_size = int((available_bytes / (1024 ** 3)) / (per_signal_and_model_curve_required_mem_gb * 1.2)) # additional "1.2" because, we will also be needing memory for the signal timecourses so, better be safe !!!

                if possible_batch_size < 1 and num_gpus > 1: # if we have only 1 GPU, then usually the unified memory is used, so we can still compute the signals
                    raise ValueError(f"Not enough GPU memory available on device-{selected_gpu_id}.\nAvailable (Gigabytes) = {available_bytes / (1024 ** 3)}, Required (Gigabytes) = {per_signal_and_model_curve_required_mem_gb * 1.2}.\nGEM-pRF cannot compute further model signals !!!")

                selected_gpu_possible_signals_chunk_size = per_gpu_assigned_batch_size if per_gpu_assigned_batch_size <= possible_batch_size else possible_batch_size
                selected_gpu_possible_signals_chunk_size = min(15000, selected_gpu_possible_signals_chunk_size) # Dirty fix, to avoid illegal memory access error, if the selected_gpu_possible_signals_chunk_size is too large
                # and at most CHUNK_BYTES of model curves: sized from the free memory alone, a 15000-curve chunk (10.87 GB at
                # 301^2 pixels) was allocated next to a fit's own arrays and failed (coimbra24 DN, 2026-11-10: three OOM
                # retries per input); a smaller chunk only means more GEMMs of the same shape class
                selected_gpu_possible_signals_chunk_size = min(selected_gpu_possible_signals_chunk_size,
                                                               max(1, int(CHUNK_BYTES / (per_signal_and_model_curve_required_mem_gb * 1024 ** 3))))
                if selected_gpu_possible_signals_chunk_size < 1 and num_gpus == 1:
                    # NOTE: the single-GPU fallback relies on unified memory, so it does not fail --
                    # it silently drops to one kernel launch per signal, which for a dense grid means
                    # the run never finishes. Say so rather than letting it look like a hang.
                    Logger.print_red_message(f"Only {available_bytes / (1024 ** 3):.2f} GB free on device-{selected_gpu_id}, which is not enough for even one signal chunk "
                                             f"({per_signal_and_model_curve_required_mem_gb * 1.2 * 1024:.1f} MB each). Falling back to one signal at a time via unified memory; "
                                             f"expect this to be unusably slow for {total_signals} signals. Free GPU memory or use more GPUs.", print_file_name=False)
                    selected_gpu_possible_signals_chunk_size = 1

                summed = lambda kernel, points: SignalSynthesizer.compute_signals_on_gpu(  # noqa: E731
                    stimulus_data, pixel_x, pixel_y, kernel, points, prf_model.kernel_num_dimensions)
                for start in range(0, rows_on_gpu, selected_gpu_possible_signals_chunk_size):
                    end = min(start + selected_gpu_possible_signals_chunk_size, rows_on_gpu)
                    if nonlinear:
                        # each Gaussian's drive u (shared by all outputs) and, for a derivative, the Gaussian derivative
                        # its chain rule needs (du_kernel: per Gaussian and parameter, x / y / sigma or None)
                        sets = [s[start:end] for s in sets_gpu]
                        us = [summed(prf_model.model_curves_kernel, points) for points in sets]
                        params_gpu = params_gpu_all[start:end]
                    for out_idx, wrt in enumerate(outputs):
                        dus = None
                        if nonlinear and wrt is not None:
                            dus = [None if kernel_idx is None else summed(prf_model.derivatives_kernels_list[kernel_idx], points)
                                   for points, kernel_idx in zip(sets, (k[int(wrt)] for k in prf_model.du_kernel))]
                        for model_idx, model in enumerate(models):
                            if not nonlinear:
                                chunk_signal_rowmajor_batch_gpu = summed(kernel_of(wrt), kernel_points_gpu[start:end])
                            else:
                                neural = model.neural_response(us, dus, params_gpu, wrt, pixel_area)
                                chunk_signal_rowmajor_batch_gpu = neural @ H.T      # the HRF (hrf_convolve)
                                del neural

                            # the signal is complete at this point: downsample the finished timecourses
                            if frames_gpu is not None:
                                chunk_signal_rowmajor_batch_gpu = chunk_signal_rowmajor_batch_gpu[:, frames_gpu]
                            batches_current_gpu[model_idx * len(outputs) + out_idx][start:end] = chunk_signal_rowmajor_batch_gpu

                            # the full-resolution chunk is the transient this whole loop is sized around;
                            # drop it before the next one is allocated
                            del chunk_signal_rowmajor_batch_gpu
                        del dus
                    if nonlinear:
                        del us, params_gpu

                return batches_current_gpu

        # one thread per GPU, so that their kernels and GEMMs overlap (in turn, each GPU's synchronous copies held the
        # next one back)
        if num_gpus > 1:
            with ThreadPoolExecutor(num_gpus) as pool:
                per_gpu = list(pool.map(synthesize_on, range(num_gpus)))
        else:
            per_gpu = [synthesize_on(0)]
        result_batches = [list(batches) for batches in zip(*per_gpu)]

        return result_batches[0] if single else result_batches

    @classmethod
    def orthonormalize_modelled_signals(cls, O_gpu : cp.ndarray, model_signals_rm_batches : List[cp.ndarray], dS_dtheta_rm_batches_list : List[List[cp.ndarray]], release_inputs : bool = False) -> cp.ndarray:
        """Orthonormalize the model signals and their derivatives, batch by batch.

        ``release_inputs=True`` drops each raw batch as soon as its orthonormalized counterpart
        exists, by clearing the caller's list entry. Without it both the raw and the orthonormalized
        set are fully resident at the end -- eight copies of the grid with three derivatives, which
        on a single GPU is the largest allocation of the run. Only pass it when the raw batches are
        genuinely not needed afterwards (they are, for instance, still written out in debug mode).
        """
        # initialize
        #...S_prime_batches
        S_prime_batches, num_theta_params, orthonormalized_derivatives_signals_batches_list = [], 0, None
        #...the orthonormalized derivatives signals list
        if dS_dtheta_rm_batches_list is not None:
            num_theta_params = len(dS_dtheta_rm_batches_list)
            orthonormalized_derivatives_signals_batches_list = None if num_theta_params == 0 else [None] * num_theta_params

        # orthonormalize: model signal
        for batch_idx in range(len(model_signals_rm_batches)):
            gpu_device_id = model_signals_rm_batches[batch_idx].device.id
            with cp.cuda.Device(gpu_device_id):  
                O_gpu_current_device = O_gpu if gpu_device_id == ggm.get_instance().default_gpu_id else cp.array(O_gpu)
                S_star_columnmajor_gpu = cp.dot(O_gpu_current_device, model_signals_rm_batches[batch_idx].T)
                if release_inputs:
                    model_signals_rm_batches[batch_idx] = None # the raw batch is not read again below

                # need a take care the number of signals we have in the batch
                if S_star_columnmajor_gpu.shape[1] > 1: # i.e. we have more than one signal
                    S_star_S_star_invroot_gpu = ((S_star_columnmajor_gpu ** 2).sum(axis=0)) ** (-1/2) # single row vector: basically this is (s*.T @ s*) part but for all the signals, which is actually the square of a matrix and then summing up all the rows of a column (because our signals are along columns)
                else: # i.e. we have only one signal
                    S_star_S_star_invroot_gpu = ((S_star_columnmajor_gpu ** 2).sum()) ** (-1/2)
                
                # normalized, orthogonalized signals; in place where no derivative reads S* below: one grid-sized array
                # less at the peak (coimbra24 CSS, 2026-11-10: S*, S' and S'^2 were 3 x 11.7 GB on a 32 GB GPU)
                if num_theta_params:
                    S_prime_columnmajor_gpu = S_star_columnmajor_gpu * S_star_S_star_invroot_gpu
                else:
                    S_star_columnmajor_gpu *= S_star_S_star_invroot_gpu
                    S_prime_columnmajor_gpu = S_star_columnmajor_gpu

                # NOTE: due to numerical instability, some signals do not normalize to 1, and have values much greater than 1. We need to set all values of these signals to infinity
                # ...find columns in S_prime_columnmajor_gpu, whose Norm is not close to 1
                norm = ((S_prime_columnmajor_gpu ** 2).sum(axis=0)) ** (-1/2)
                max_values_idx = cp.where(~cp.isclose(norm, 1.0))[0] # max_values_idx = cp.where(max_values > 1.001)[0]                                  
                S_prime_columnmajor_gpu[:, max_values_idx] = cp.full((S_prime_columnmajor_gpu.shape[0], len(max_values_idx)), cp.inf) # ...set these columns to infinity

                # append results     
                S_prime_batches.append(S_prime_columnmajor_gpu)


                # orthogonalize: derivative signals                
                for theta in range(num_theta_params):
                    dS_star_dtheta_batch_cm_gpu = cp.dot(O_gpu_current_device, (dS_dtheta_rm_batches_list[theta])[batch_idx].T)
                    if release_inputs:
                        (dS_dtheta_rm_batches_list[theta])[batch_idx] = None
                    # NOTE: this is the same expression as before,
                    #   dS'/dtheta = dS*/dtheta * n - (S* * n^3) * (S* . dS*/dtheta),
                    # only evaluated so that no (num_timepoints, num_signals) array is allocated that
                    # is not part of the answer. Written as one line it built four of them, two of
                    # which existed only to be consumed by the very next operator; those two are now
                    # folded into their predecessor in place. Each product is still formed in the
                    # same order between the same operands, so every value is rounded exactly as
                    # before -- what drops is the peak, from four such arrays to two.
                    dS_prime_dtheta_batch_cm_gpu = dS_star_dtheta_batch_cm_gpu * S_star_S_star_invroot_gpu

                    # (S* . dS*/dtheta) per column. dS*/dtheta is not read again after this, so it
                    # doubles as the scratch space for the elementwise product that gets summed away
                    # -- that product used to be a full array of its own.
                    dS_star_dtheta_batch_cm_gpu *= S_star_columnmajor_gpu
                    projection_gpu = dS_star_dtheta_batch_cm_gpu.sum(axis=0)
                    del dS_star_dtheta_batch_cm_gpu

                    correction_gpu = S_star_columnmajor_gpu * (S_star_S_star_invroot_gpu ** 3)
                    correction_gpu *= projection_gpu # in place: same operands, same order, one array instead of two
                    dS_prime_dtheta_batch_cm_gpu -= correction_gpu
                    del correction_gpu

                    if orthonormalized_derivatives_signals_batches_list[theta] is None:
                        orthonormalized_derivatives_signals_batches_list[theta] = [dS_prime_dtheta_batch_cm_gpu]
                    else:
                        (orthonormalized_derivatives_signals_batches_list[theta]).append(dS_prime_dtheta_batch_cm_gpu) # column major

        return S_prime_batches, orthonormalized_derivatives_signals_batches_list
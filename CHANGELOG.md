# Changelog

## 0.3.1

Every config file needs `version="0.3.1"`; no other change to a 0.3.0 config is needed.

### Stimulus per run

BIDS inputs (individual and concatenated) look for their stimulus beside the data first, as prfprepare >= 9.0 writes
it: the run's own `sub-X/ses-Y/stimuli/sub-X_ses-Y_task-T_run-R_apertures.nii.gz` (e.g. corrected for eye movements),
then the analysis' `stimuli/task-T_apertures.nii.gz`, then the configured `<stimulus><directory>` as before. Inputs
with the same stimulus share one fit; every further stimulus costs its own signal synthesis. Each fit's grid is cut by
its own stimuli.

Prfprepare outputs from before 9.0 need no change and give the same estimates, with one exception: concatenated runs
whose blocks combine different tasks. Their grid was cut by the stimuli of all blocks together and is now cut by each
block's own, so estimates can differ from 0.3.0 where `min_coverage` is above 0.

- `metadata/input_files/stimulus_filepaths` in the results: the stimulus of each input file.
- A `visual_field` that contradicts the `VisualFieldRadius` in the apertures' JSON (prfprepare's border for gaze
  correction widens them) is refused.

## 0.3.0

**Stored estimates changed. Results from 0.2.x are not directly comparable.** Two new defaults move
the Gaussian fit itself: the refine trust region and the grid cut by stimulus coverage (both below).
Setting `trust_region_steps="0"` and `min_coverage="0"` restores the 0.2.x fit. Apart from these,
the restructured grid search gives the same estimates as before up to float32 rounding, with the
same grid fallbacks.

Every config file needs `version="0.3.0"`. All new settings are optional; a 0.2.x config with only
the version changed runs with the defaults listed here.

### New pRF models

`<pRF_model><model>` takes `2d_gaussian`, `1d_gaussian`, `dog`, `css`, `dn` and
`elliptical_gaussian`. All of them go through one fit pipeline (a model registry). Each has its own
grid settings in `<search_space>`, ignored by the other models:

- `dog`: difference of Gaussians, a centre and a suppressive surround. Both amplitudes are solved
  analytically. `default_surround_sigmas` (log-spaced; the grid keeps surround > centre). Where the
  surround amplitude is 0, `sigma_surround` is written as NaN: it has no effect on the fit there.
- `css`: compressive spatial summation (Kay 2013), fitted as x, y, size, log n. `default_exponents`;
  `fixed_exponent` holds n at a value instead of fitting it.
- `dn`: divisive normalization (Aqil 2021), x, y, sigma_a, sigma_n, log C. `default_normalization_gains`.
- `elliptical_gaussian`: fitted in log-covariance coordinates (x, y, size, e1, e2). It has no periodic
  or undefined angle and uses its own CUDA kernel. `default_ellipticities`.
- `1d_gaussian`: mu and sigma on a one-row stimulus.

`<staged_search enable="True">` (css, dn, elliptical_gaussian; off by default) runs the Gaussian grid
search first and then searches the model's grid only within `window_steps` grid steps of each
vertex's Gaussian winner. This is an approximation for grids too large to search in full: it equals
the full search inside the stimulus and loses accuracy at the aperture edge, most for DN.

### Fit changes (Gaussian included)

- **Refine trust region** (`refine_fitting/@trust_region_steps`, default 1). The refined fit moves
  at most this many grid steps per parameter from its grid point. A longer step is shortened along
  its direction before the worse-error test, and steps outward from the grid edge are not limited.
  On non-uniform axes the step is the local grid step. `0` = off (the 0.2.x behaviour).
- **Grid cut by stimulus coverage** (`default_spatial_grid/@min_coverage`, default 0.1). Grid points
  whose pRF lies less than this fraction on the stimulus are dropped. `0` keeps all of them (the
  0.2.x grid).
- **Fine fit derivatives** (`refine_fitting/@derivatives`, default `auto`). `auto` uses no
  derivatives for css and dn: the quadratic is fitted to the neighbour scores alone, and simulated
  recovery is as good or better without them (CSS errors beyond 2 SE: 0 vs 31). The other models use
  derivatives: precomputed on the GPUs where they fit, else in host memory, else per batch. You can
  also set `precomputed`, `host`, `on_demand` or `none` explicitly; that setting applies to every
  model.

### Output

- New per-vertex `stimulus_coverage` column.
- **Concatenated runs**: the per-run signals are stacked, with one shared amplitude across runs of
  any length and stimulus, and R² is reported per run. This works for every model. The old
  concatenation path is gone.

### Speed and memory

- **Grid search without the (vertices x grid) score matrix**: the best score per vertex is kept per
  GEMM block. On coimbra24 sub-002, per input: DoG 246 -> 14 s, CSS 189 -> 20 s, elliptical
  180 -> 74 s, DN ~9000 -> 447 s.
- **Signal synthesis only at stimulated pixels** (56% of a 301x301 aperture on coimbra24). Nonlinear
  models do the HRF convolution as one matrix product, and each GPU synthesizes in its own thread.
  This took elliptical 74 -> 55 s and DN 447 -> 249 s per input. A further speedup for DN (values-only
  fine fit) brought it to 66 s.
- **Automatic placement**: signals are kept on the GPUs if they fit, else in host memory (read block
  by block).
- **`<grid_search precision="float32">`** (default float64): signals and GEMMs are float32, which
  halves the memory and is 2x faster on a V100 and far faster on GeForce cards. Only the winner comes
  from float32; its score, the fine fit and R² stay float64. In simulated recovery, 0 (Gaussian) and
  1 (DoG) of 400 estimates moved. On noise-free data CSS misses the exact exponent, because signals
  closer than float32 rounding are not told apart.
- **`<gpu workers="auto">`** (default): individual runs with several GPUs and inputs run one worker
  process per GPU, each over every n-th input. Host-memory stores are shared in /dev/shm. Killed runs
  leave no store behind, and workers end with their parent. `workers="1"` keeps one process with its
  signals spread over the GPUs. Measured on coimbra24 with 2 GPUs: the whole Gaussian dataset took
  about 25 -> 13 min.
- The parameter grid is built vectorized (CSS 21.7M points in 0.9 s instead of minutes).
- The refine's neighbourhoods and quadratic are computed per batch for the winners only. The
  M-inverse lookup tables are gone.

### Fixed

- Stimulus width and height were swapped in signal synthesis, which broke every non-square stimulus.
- R² of a flat time series.
- DN: float32 r, a range fetch, and stale worker results.

### Tools

- A pRF simulation harness with frozen baselines per model (`gem/tests/sim`).
- `compare_results` / `compare_models`: compare result files or models vertex by vertex.
- A profiling run (timing, transfers, allocations, GPU utilization) and a hardware ceiling bench.

## 0.2.0

**Stored estimates changed. Results from 0.1.x are not directly comparable.** Expect differences up
to 5e-5 on essentially every parameter of every vertex, and a flipped sigma sign on 2-7% of them.
Nothing in the fit itself moved: the grid search, the refinement and R2 are unchanged.

The version check is a hard stop (`sys.exit(1)` on mismatch), so every config file needs
`version="0.2.0"` before it will run.

### Output format

- **Estimates are no longer rounded.** The record builder rounded every value to 4 decimals, and the
  HDF5 writer unpacks the same records, so the precise output format was quantised to 1e-4 -- far
  coarser than the float32 it stores. Rounding now happens only in the JSON writer, which is a
  human-readable dump. (The builder was called `args2jsonEntry`, which is how the rounding ended up
  there; it is now `args2estimate_record`.)
- **sigma is stored as a magnitude.** The Gaussian is even in sigma, so nothing kept the refinement
  on the positive branch and negative pRF sizes reached the results file. Anything downstream that
  averaged or thresholded on sigma mis-handled those vertices.
- **sigma is compared as a magnitude in the grid fallback.** `|refined - coarse|` measured across the
  sign, inflating the distance by `2|sigma|`, so whether a refinement was rejected as "too far"
  depended on how large sigma happened to be -- identical pRFs were judged differently. Measured
  impact on real data: 13 of 185,472 vertices change outcome.

### Fits that used to run out of memory

The fit and the signal synthesis now run on a single GPU. Peak device memory on a 785k-point grid
dropped from roughly 3x to 1x the error matrix in the assembly phase, and the model-signal buffers
from eight copies of the grid to about four. All of this is bit-identical -- verified over 185,472
vertices across both the individual and the concatenated path.

- the per-batch error matrix stayed alive while the next batch's was built (a third full copy)
- with one model-signal chunk the error matrix was assembled into a second array and copied
- the per-GPU signal buffer was held at the stimulus' full frame count until every chunk was written
- raw model signals stayed resident alongside their orthonormalized counterparts
- the derivative orthogonalization built four full arrays where two suffice

Batch sizes chosen by `<batches auto="true">` therefore differ from previous runs, which is the one
knob that can flip a vertex's grid winner or its refined-vs-grid decision (~0.05% of vertices).

### Fixed

- `gem.run(config)` raised `TypeError: 'module' object is not callable` on the second call in a
  process: importing the `gem.run` subpackage shadowed the entry point.
- A config living inside its own results directory was moved away by the backup step and then copied
  from a path that no longer existed.
- `CUDA_VISIBLE_DEVICES` being unset raised `KeyError` on a multi-GPU machine.
- The single-GPU fallback silently dropped to one signal per kernel launch instead of saying so.

## 0.1.15 and earlier

See the git history.

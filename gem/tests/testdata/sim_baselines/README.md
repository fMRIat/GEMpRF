# Simulation baselines

Metrics of GEM on the simulated datasets of `gem/tests/sim` (written by `python -m gem.tests.sim.evaluate`).
New results are compared against them with `evaluate --baseline` and by the tier-b tests
(`test_sim_recovery_*.py`). A baseline is only re-recorded for a deliberate change in behaviour.
Each re-recording is listed here with its reason.

| file | recorded | reason |
|---|---|---|
| `gaussian_2d_quick_metrics.json` | 2026-11-06 (ab190d1) | pre-change state; later changes passed against it unchanged |
| `gaussian_2d_standard_std_metrics.json` | 2026-11-06 | re-recorded for the grid cut (`min_coverage` 0.1). Versus the previous baseline, only pRFs at the aperture edge changed: in-field datasets 8 of 2,800 vertices (edge, eccentricity 9-9.5 deg), hard set 25-30% (truths centred outside the field), noise-free y RMSE there 0.24 -> 0.29 deg |
| `gaussian_2d_standard_hires_metrics.json` | 2026-11-06 | as above, 8x temporal resolution |
| `gaussian_1d_quick_metrics.json` | 2026-11-06 (40970f9) | first 1-D baseline, after fixing the swapped stimulus width/height |
| `gaussian_1d_standard_metrics.json` | 2026-11-06 | re-recorded for the grid cut |
| `dog_quick_metrics.json` | 2026-11-06 | first DoG baseline; truths in the measured range (Zuiderbaan et al. 2012, `scenarios.DOG_*`); on-grid convention check exact, every estimate feasible and consistent with its R2 |
| `dog_standard_metrics.json` | 2026-11-06 | as above, standard suite |

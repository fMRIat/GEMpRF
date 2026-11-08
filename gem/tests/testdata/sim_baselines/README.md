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
| `css_quick_metrics.json` | 2026-11-06 | first CSS baseline; truths in the measured range (Kay et al. 2013, `scenarios.CSS_*`); fitted and scored in Kay's coordinates (size, log n); on-grid convention check exact, every estimate feasible and consistent with its R2 |
| `css_standard_metrics.json` | 2026-11-06 | as above, standard suite |
| `dog_quick_metrics.json`, `dog_standard_metrics.json` | 2026-11-07 | re-recorded for local trust-region steps on non-uniform axes (the log-spaced surround axis; findings section 11). Off-grid interior position RMSE 0.115 -> 0.084 deg noise-free, 0.163 -> 0.145 at CNR 2.5; centre and surround sizes unchanged. Flagged: on-grid CNR 5 position 0.030 -> 0.043 deg and more reverts (the refine now moves further from the exact grid point); hard noise-free "huge surround" case fits better (R2 0.99900 -> 0.99988, position 0.11 -> 0.01 deg) but its surround moved 14.04 -> 15.1 deg (truth 14); Gaussian and CSS bit-identical |
| `dn_quick_metrics.json` | 2026-11-08 | first DN baseline; truths from measured DoG and CSS values through prfmodel's init_div_norm_from_dog_css (`scenarios.DN_*`), amplitude scaled to 100 (float32 storage, `scenarios.DN_AMPLITUDE`); derivatives on demand; on-grid convention check exact, every estimate feasible and consistent with its R2 |
| `dn_standard_metrics.json` | 2026-11-08 | as above, standard suite |
| `elliptical_gaussian_quick_metrics.json` | 2026-11-08 | first elliptical baseline; aspect ratios 1-2 (Lerma-Usabiaga et al. 2021, `scenarios.ELLIPSE_ASPECT_RATIO`), uniform orientation; scored in the fit coordinates (size, e1, e2) |
| `elliptical_gaussian_standard_metrics.json` | 2026-11-08 | as above, standard suite |

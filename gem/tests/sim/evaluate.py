"""Score GEM estimates against simulation truth, and compare against a frozen baseline (plan T3/T4).

    python -m gem.tests.sim.evaluate OUT_DIR                      # writes OUT_DIR/results/metrics.json
    python -m gem.tests.sim.evaluate OUT_DIR --baseline BASE.json  # also checks for regressions

Per dataset and parameter: bias, SD, RMSE, median and 95th-percentile absolute error, in parameter units
and in grid steps; the fraction of vertices with every parameter within half a grid step; R^2; grid
fallback (revert) counts per reason; run duration.

A regression is an RMSE (or within-half-step fraction) worse than the baseline by more than its Monte
Carlo error (two standard errors), or more revert decisions than the baseline beyond binomial noise.
Noise-free datasets are compared at a fixed tolerance instead, since they have no sampling error.
"""
import argparse
import glob
import json
import os
import sys

import h5py
import numpy as np

from . import reference as ref

#: GEM output field per reference parameter, per model
ESTIMATE_FIELDS = {
    "gaussian_2d": {"mu_x": "Centerx0", "mu_y": "Centery0", "sigma": "sigmaMajor"},
    "gaussian_1d": {"mu": "Centerx0", "sigma": "sigmaMajor"},
    "dog": {"mu_x": "Centerx0", "mu_y": "Centery0", "sigma_center": "sigmaMajor", "sigma_surround": "sigma2"},
    "css": {"mu_x": "Centerx0", "mu_y": "Centery0", "sigma": "sigmaMajor", "n": "exponent"},
    "dn": {"mu_x": "Centerx0", "mu_y": "Centery0", "sigma_activation": "sigmaMajor", "sigma_normalization": "sigma2",
           "normalization_gain": "normalization_gain"},
    "elliptical_gaussian": {"mu_x": "Centerx0", "mu_y": "Centery0", "sigma_major": "sigmaMajor", "sigma_minor": "sigmaMinor",
                            "theta": "Theta"},
}

#: coordinates GEM fits a model in, where they differ from its parameters: errors are scored there, against the
#: grid steps of those axes (CSS: Kay's size, well determined, and log n, hardly determined by a bar stimulus)
FIT_COORDINATES = {"css": (("mu_x", "mu_y", "size", "log_n"), ref.css_size_log_n),
                   "dn": (("mu_x", "mu_y", "sigma_activation", "sigma_normalization", "log_normalization_gain"),
                          lambda P: np.c_[P[:, :4], np.log(P[:, 4])]),
                   "elliptical_gaussian": (("mu_x", "mu_y", "size", "ellipticity_1", "ellipticity_2"), ref.elliptical_size_e)}

#: coverage below this marks an estimate as weakly identifiable (gem.core.coverage)
COVERAGE_THRESHOLD = 0.8

NOISE_FREE_TOL = dict(rmse_steps=0.02, within_half_step=0.005)


def read_estimates(path):
    out = {}
    if path.endswith(".h5"):
        with h5py.File(path, "r") as f:
            for k in f["parameters"]:
                if k != "modelpred":
                    out[k] = f["parameters"][k][()].astype(np.float64)
            if "grid_fallback" in f:
                g = f["grid_fallback"]
                out["_fallback_index"] = g["vertex_index"][()]
                out["_fallback_reason"] = g["reason"][()]
                out["_fallback_legend"] = g["reason_legend"][()].decode() if "reason_legend" in g else ""
            if "metadata/run_info/analysis_duration_sec" in f:
                out["_duration_sec"] = float(f["metadata/run_info/analysis_duration_sec"][()])
    else:
        with open(path) as fh:
            records = json.load(fh)
        for k in ("Centerx0", "Centery0", "Theta", "sigmaMajor", "sigmaMinor", "R2"):
            out[k] = np.array([r[k] for r in records], dtype=np.float64)
    return out


def decode_legend(legend):
    bits = {}
    for item in filter(None, (s.strip() for s in legend.split(","))):
        bit, name = item.split("=")
        bits[name] = int(bit)
    return bits


def interior_mask(model, P, stim_radius):
    """Truths whose pRF lies inside the stimulus (eccentricity + 2 * size <= stimulus radius).

    Outside it, position and size trade off almost perfectly (R^2 stays ~1 at wrong parameters), so the
    two regimes are scored separately: the interior measures the fitter, the edge its behaviour on
    weakly identifiable pRFs.
    """
    if model in ("gaussian_2d", "dog", "dn", "elliptical_gaussian"):   # DoG / DN: centre / activation; ellipse: major
        return np.hypot(P[:, 0], P[:, 1]) + 2.0 * P[:, 2] <= stim_radius
    if model == "css":                           # by Kay's pRF size sigma / sqrt(n)
        return np.hypot(P[:, 0], P[:, 1]) + 2.0 * P[:, 2] / np.sqrt(P[:, 3]) <= stim_radius
    if model == "gaussian_1d":
        return np.abs(P[:, 0]) + 2.0 * P[:, 1] <= stim_radius
    return np.ones(len(P), dtype=bool)


def _block(P, E, steps, names, reverted):
    """Error statistics of one subset. P, E: (n, d) truth and estimate."""
    n = len(P)
    m = {"n": int(n), "params": {}}
    if n == 0:
        m["within_half_step"] = float("nan")
        m["reverted"] = 0
        return m
    within = np.ones(n, dtype=bool)
    for i, name in enumerate(names):
        e = E[:, i] - P[:, i]
        a = np.abs(e)
        within &= a <= 0.5 * steps[i]
        rmse = float(np.sqrt(np.nanmean(e ** 2)))
        m["params"][name] = dict(
            step=float(steps[i]), bias=float(np.nanmean(e)), sd=float(np.nanstd(e, ddof=1)) if n > 1 else 0.0,
            max_abs=float(np.nanmax(a)), rmse=rmse, rmse_steps=rmse / steps[i],
            median_abs=float(np.nanmedian(a)), p95_abs=float(np.nanpercentile(a, 95)), nan=int(np.isnan(e).sum()))
    m["within_half_step"] = float(within.mean())
    m["reverted"] = int(reverted.sum())
    return m


def dataset_metrics(truth, est):
    """Metrics over all truths (top level, as before) plus ``interior`` and ``edge`` subsets."""
    model = str(truth["model"])
    names = [str(n) for n in truth["parameter_names"]]
    fields = ESTIMATE_FIELDS[model]
    P = truth["params"]
    n = len(P)
    E = np.stack([est[fields[k]][:n] for k in names], axis=1)
    radius = float(truth["stim_radius"]) if "stim_radius" in truth else 10.0
    inner = interior_mask(model, P, radius)
    if model in FIT_COORDINATES:
        names, to_fit = FIT_COORDINATES[model]
        P, E = to_fit(P), to_fit(E)
    steps = np.array([np.mean(np.diff(truth[f"axis_{k}"])) for k in names])
    reverted = np.zeros(n, dtype=bool)
    if "_fallback_index" in est:
        reverted[np.asarray(est["_fallback_index"], dtype=int)] = True

    m = _block(P, E, steps, names, reverted)
    m["interior"] = _block(P[inner], E[inner], steps, names, reverted[inner])
    m["edge"] = _block(P[~inner], E[~inner], steps, names, reverted[~inner])

    cov = est.get("stimulus_coverage")
    if cov is not None:
        cov = np.asarray(cov[:n], dtype=np.float64)
        miss = np.any(np.abs(E - P) > 0.5 * steps, axis=1)
        low = cov < COVERAGE_THRESHOLD
        m["coverage"] = dict(threshold=COVERAGE_THRESHOLD, frac_low=float(low.mean()),
                             miss_rate_high=float(miss[~low].mean()) if (~low).any() else float("nan"),
                             miss_rate_low=float(miss[low].mean()) if low.any() else float("nan"))

    r2 = est.get("R2")
    if r2 is not None:
        r2 = r2[:n]
        m["r2"] = dict(median=float(np.nanmedian(r2)), p05=float(np.nanpercentile(r2, 5)), min=float(np.nanmin(r2)),
                       nan=int(np.isnan(r2).sum()))
    if "_fallback_reason" in est:
        reasons = est["_fallback_reason"]
        legend = decode_legend(est.get("_fallback_legend", ""))
        m["fallback"] = {"total": int(len(reasons))}
        for name, bit in legend.items():
            m["fallback"][name] = int(np.count_nonzero(reasons & bit))
    else:
        m["fallback"] = {"total": 0}
    if "_duration_sec" in est:
        m["duration_sec"] = est["_duration_sec"]
    return m


#: GEM's R2 failure flags (prf_r2_variance_explain): -1 = refined parameters NaN, -2 = all-zero model signal
R2_FLAGS = (-1.0, -2.0)


def feasibility(model, est, n):
    """Count estimates that are not physically valid; every count should be 0."""
    out = {}
    # the DoG's surround size is NaN by design where its amplitude is 0 (no surround: undefined)
    undefined = {"sigma2": est["surround_amplitude_ratio"][:n] == 0} if model == "dog" else {}
    for name in ESTIMATE_FIELDS[model].values():
        out[f"nonfinite_{name}"] = int(np.count_nonzero(~np.isfinite(est[name][:n]) & ~np.asarray(undefined.get(name, False))))
    sizes = ["sigmaMajor"] + (["sigma2"] if model in ("dog", "dn") else []) + (["sigmaMinor"] if model == "elliptical_gaussian" else [])
    out["size_not_positive"] = int(sum(np.count_nonzero(est[k][:n] <= 0) for k in sizes))
    r2 = est["R2"][:n]
    flagged = np.isin(r2, R2_FLAGS)
    out["r2_outside_0_1"] = int(np.count_nonzero(~flagged & ((r2 < -1e-6) | (r2 > 1 + 1e-6) | ~np.isfinite(r2))))
    if "stimulus_coverage" in est:
        cov = est["stimulus_coverage"][:n]
        out["coverage_outside_0_1"] = int(np.count_nonzero((cov < 0) | (cov > 1) | ~np.isfinite(cov)))
    if model == "dog":
        out["surround_not_wider"] = int(np.count_nonzero(est["sigma2"][:n] <= est["sigmaMajor"][:n]))
        out["surround_not_suppressive"] = int(np.count_nonzero(est["surround_amplitude_ratio"][:n] > 0))
    if model == "elliptical_gaussian":
        out["minor_above_major"] = int(np.count_nonzero(est["sigmaMinor"][:n] > est["sigmaMajor"][:n] * (1 + 1e-6)))
        out["theta_outside_0_pi"] = int(np.count_nonzero((est["Theta"][:n] < 0) | (est["Theta"][:n] >= np.pi + 1e-6)))
    if model == "dn":
        out["normalization_not_wider"] = int(np.count_nonzero(est["sigma2"][:n] <= est["sigmaMajor"][:n]))
        out["gain_not_positive"] = int(np.count_nonzero(est["normalization_gain"][:n] <= 0))
        out["baseline_not_subtracted"] = int(np.count_nonzero(est["baseline_ratio"][:n] > 0))
    if model == "css":
        out["exponent_not_positive"] = int(np.count_nonzero(est["exponent"][:n] <= 0))
    out["r2_flagged"] = int(np.count_nonzero(flagged))                  # reported, not a violation by itself
    return out


def r2_consistency(truth, est, Y, out_dir):
    """Largest |R2 written by GEM - R2 of the best fit at GEM's written parameters|, the latter computed with
    the independent reference. Small means the written parameters and the written fit quality belong together."""
    from . import fixtures, reference as ref
    from gem.core import two_amplitudes

    with open(os.path.join(out_dir, "manifest.json")) as f:
        manifest = json.load(f)
    stim = fixtures.manifest_stimulus(manifest)
    model, n = str(truth["model"]), len(truth["params"])
    E = np.stack([est[f][:n] for f in ESTIMATE_FIELDS[model].values()], axis=1)
    Q = ref.dct_basis(stim.num_frames, 1)
    yp = ref.project_out(Y, Q)
    if model == "dog":
        s_c, _ = ref.unit_signals(E[:, [0, 1, 2]], stim)
        s_s, _ = ref.unit_signals(E[:, [0, 1, 3]], stim)
        e = two_amplitudes.score(np.sum(yp * s_c, 1), np.sum(yp * s_s, 1), np.sum(s_c * s_s, 1), second_sign=-1)[0]
    elif model == "dn":
        unit = lambda s: s / np.linalg.norm(s, axis=1, keepdims=True)                 # noqa: E731
        s_a, s_n = (unit(ref.project_out(r, Q)) for r in ref.dn_regressors(E, stim))
        e = two_amplitudes.score(np.sum(yp * s_a, 1), np.sum(yp * s_n, 1), np.sum(s_a * s_n, 1), second_sign=-1)[0]
    elif model in ("css", "elliptical_gaussian"):
        s = ref.project_out(ref.predict(model, E, np.ones((n, 1)), stim), Q)
        e = np.sum(yp * s, 1) / np.linalg.norm(s, axis=1)
    else:
        s, _ = ref.unit_signals(ref.as_2d_params(model, E), stim)
        e = np.sum(yp * s, 1)
    r2_ref = e ** 2 / np.sum(yp ** 2, 1)
    r2 = est["R2"][:n]
    ok = np.isfinite(r2_ref) & ~np.isin(r2, R2_FLAGS)
    return float(np.max(np.abs(r2[ok] - r2_ref[ok]))) if ok.any() else 0.0


def validity_problems(report, r2_tolerance=1e-5):
    """Infeasible estimates and R2 inconsistencies in a report (empty list = every fit is valid and consistent)."""
    problems = []
    for name, m in report.items():
        bad = {k: v for k, v in m.get("infeasible", {}).items() if v and k != "r2_flagged"}
        if bad:
            problems.append(f"{name}: infeasible estimates {bad}")
        if m.get("r2_consistency", 0.0) > r2_tolerance:
            problems.append(f"{name}: written R2 differs from the fit at the written parameters by {m['r2_consistency']:.2e}")
    return problems


def evaluate(out_dir):
    results_dir = os.path.join(out_dir, "results")
    report = {}
    for truth_path in sorted(glob.glob(os.path.join(out_dir, "*_truth.npz"))):
        name = os.path.basename(truth_path)[: -len("_truth.npz")]
        cands = [os.path.join(results_dir, f"{name}_estimates{ext}") for ext in (".h5", ".json")]
        est_path = next((c for c in cands if os.path.exists(c)), None)
        if est_path is None:
            print(f"missing estimates for {name}", file=sys.stderr)
            continue
        truth = dict(np.load(truth_path))
        est = read_estimates(est_path)
        m = dataset_metrics(truth, est)
        m["infeasible"] = feasibility(str(truth["model"]), est, len(truth["params"]))
        if "R2" in est and os.path.exists(os.path.join(out_dir, "manifest.json")):
            import nibabel as nib
            Y = np.asarray(nib.load(os.path.join(out_dir, f"{name}_bold.nii.gz")).dataobj, dtype=np.float64)
            m["r2_consistency"] = r2_consistency(truth, est, Y.reshape(len(truth["params"]), -1), out_dir)
        m.update(set=str(truth["set"]), cnr=float(truth["cnr"]), noise=str(truth["noise"]), model=str(truth["model"]))
        report[name] = m
    return report


def print_report(report):
    print(f"{'dataset':52s} {'subset':8s} {'n':>4s} {'in½step':>7s}  RMSE in grid steps (bias in steps)")
    for name, m in report.items():
        r2 = m.get("r2", {}).get("median", np.nan)
        for sub, b in (("all", m), ("interior", m.get("interior")), ("edge", m.get("edge"))):
            if not b or not b["n"]:
                continue
            cells = " ".join(f"{p}={v['rmse_steps']:.3f}(b{v['bias'] / v['step']:+.2f})" for p, v in b["params"].items())
            tail = f"  R2med={r2:.3f} revert={m['fallback']['total']}" if sub == "all" else f"  revert={b.get('reverted', 0)}"
            if sub == "all" and "coverage" in m:
                c = m["coverage"]
                tail += f"  cov<{c['threshold']:g}: {c['frac_low']:.2f} (miss {c['miss_rate_low']:.2f} vs {c['miss_rate_high']:.2f})"
            print(f"{name if sub == 'all' else '':52s} {sub:8s} {b['n']:4d} {b['within_half_step']:7.3f}  {cells}{tail}")


def _compare_block(label, m, b, cnr, problems, baseline_runs=0):
    n = m["n"]
    if not n or not b or not b.get("n"):
        return
    noise_free = not np.isfinite(cnr)
    spread = np.sqrt(1.0 + 1.0 / baseline_runs) if baseline_runs else 1.0   # SE of the difference to a mean of runs
    for p, v in m["params"].items():
        vb = b["params"][p]
        if noise_free:
            tol = NOISE_FREE_TOL["rmse_steps"] * vb["step"]
        else:
            tol = 2.0 * spread * vb["rmse"] / np.sqrt(2.0 * max(n - 1, 1))   # 2 SE of an RMS estimate
        if v["rmse"] > vb["rmse"] + tol:
            problems.append(f"{label}: {p} RMSE {v['rmse']:.4g} > baseline {vb['rmse']:.4g} (+tol {tol:.2g})")
    wb, w = b["within_half_step"], m["within_half_step"]
    tol = NOISE_FREE_TOL["within_half_step"] if noise_free else 2.0 * spread * np.sqrt(max(wb * (1 - wb), 1.0 / n) / n)
    if w < wb - tol:
        problems.append(f"{label}: within-half-step {w:.3f} < baseline {wb:.3f} (-tol {tol:.2g})")


def mean_report(reports):
    """The average of several runs' reports over the same datasets: every number (RMSE, within half a step, ...) the
    mean over the runs, everything else the first run's."""
    def mean(values):
        if isinstance(values[0], dict):
            return {k: mean([v[k] for v in values]) for k in values[0] if all(k in v for v in values)}
        if isinstance(values[0], (int, float, np.integer, np.floating)) and not isinstance(values[0], bool):
            return float(np.mean(values))
        return values[0]
    return {name: mean([r[name] for r in reports]) for name in reports[0] if all(name in r for r in reports)}


def compare(report, baseline, baseline_runs=0, fallbacks=True):
    """Return a list of regression messages (empty = no regression).

    Checks all truths and, where both sides have them, the interior and edge subsets separately. ``baseline``: a
    frozen run (its errors taken as given), or the mean (mean_report) of ``baseline_runs`` runs on other noise, both
    estimates: the tolerance of noisy sets is then that of their difference, sqrt(1 + 1/baseline_runs) times wider.
    ``fallbacks``: also compare the number of estimates reverted to the grid winner (only between data of one quality:
    the cleaner the data, the more often the grid winner is already the best point -- noise-free on-grid: all).
    """
    problems = []
    for name, m in report.items():
        b = baseline.get(name)
        if b is None:
            continue
        _compare_block(name, m, b, m["cnr"], problems, baseline_runs)
        for sub in ("interior", "edge"):
            if sub in m and sub in b:
                _compare_block(f"{name} [{sub}]", m[sub], b[sub], m["cnr"], problems, baseline_runs)
        if not fallbacks:
            continue
        noise_free = not np.isfinite(m["cnr"])
        fb, fbb = m["fallback"]["total"], b["fallback"]["total"]
        if fb > fbb + 2.0 * np.sqrt(max(fbb, 1.0)) + (0 if noise_free else 1):
            problems.append(f"{name}: reverts {fb} > baseline {fbb}")
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir")
    ap.add_argument("--baseline", help="metrics.json of a frozen baseline run")
    ap.add_argument("--save-as", default=None, help="where to write metrics (default OUT_DIR/results/metrics.json)")
    args = ap.parse_args(argv)

    report = evaluate(os.path.abspath(args.out_dir))
    if not report:
        raise SystemExit("no datasets evaluated")
    print_report(report)
    problems = validity_problems(report)
    print("\nINVALID:\n  " + "\n  ".join(problems) if problems else "\nall estimates feasible and consistent with their R2")
    dest = args.save_as or os.path.join(args.out_dir, "results", "metrics.json")
    with open(dest, "w") as f:
        json.dump(report, f, indent=1)
    print(f"\nmetrics written to {dest}")

    if args.baseline:
        with open(args.baseline) as f:
            problems = compare(report, json.load(f))
        print("\nREGRESSIONS:\n  " + "\n  ".join(problems) if problems else "\nno regressions against the baseline")
        if problems:
            raise SystemExit(1)


if __name__ == "__main__":
    main()

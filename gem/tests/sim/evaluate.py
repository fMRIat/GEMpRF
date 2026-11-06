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

#: GEM output field per reference parameter, per model
ESTIMATE_FIELDS = {
    "gaussian_2d": {"mu_x": "Centerx0", "mu_y": "Centery0", "sigma": "sigmaMajor"},
    "gaussian_1d": {"mu": "Centerx0", "sigma": "sigmaMajor"},
}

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
    if model == "gaussian_2d":
        return np.hypot(P[:, 0], P[:, 1]) + 2.0 * P[:, 2] <= stim_radius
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
    steps = np.array([np.mean(np.diff(truth[f"axis_{k}"])) for k in names])
    E = np.stack([est[fields[k]][:n] for k in names], axis=1)
    reverted = np.zeros(n, dtype=bool)
    if "_fallback_index" in est:
        reverted[np.asarray(est["_fallback_index"], dtype=int)] = True
    radius = float(truth["stim_radius"]) if "stim_radius" in truth else 10.0
    inner = interior_mask(model, P, radius)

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
        m = dataset_metrics(truth, read_estimates(est_path))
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


def _compare_block(label, m, b, cnr, problems):
    n = m["n"]
    if not n or not b or not b.get("n"):
        return
    noise_free = not np.isfinite(cnr)
    for p, v in m["params"].items():
        vb = b["params"][p]
        if noise_free:
            tol = NOISE_FREE_TOL["rmse_steps"] * vb["step"]
        else:
            tol = 2.0 * vb["rmse"] / np.sqrt(2.0 * max(n - 1, 1))   # 2 SE of an RMS estimate
        if v["rmse"] > vb["rmse"] + tol:
            problems.append(f"{label}: {p} RMSE {v['rmse']:.4g} > baseline {vb['rmse']:.4g} (+tol {tol:.2g})")
    wb, w = b["within_half_step"], m["within_half_step"]
    tol = NOISE_FREE_TOL["within_half_step"] if noise_free else 2.0 * np.sqrt(max(wb * (1 - wb), 1.0 / n) / n)
    if w < wb - tol:
        problems.append(f"{label}: within-half-step {w:.3f} < baseline {wb:.3f} (-tol {tol:.2g})")


def compare(report, baseline):
    """Return a list of regression messages (empty = no regression).

    Checks all truths and, where both sides have them, the interior and edge subsets separately.
    """
    problems = []
    for name, m in report.items():
        b = baseline.get(name)
        if b is None:
            continue
        _compare_block(name, m, b, m["cnr"], problems)
        for sub in ("interior", "edge"):
            if sub in m and sub in b:
                _compare_block(f"{name} [{sub}]", m[sub], b[sub], m["cnr"], problems)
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

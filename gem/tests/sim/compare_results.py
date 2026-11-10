"""Compare two GEM result trees file by file: a reference run and a run of changed code on the same inputs.

    python -m gem.tests.sim.compare_results REFERENCE_DIR NEW_DIR [--tol 1e-6]

For every ``*_estimates.h5`` or ``.json`` present in both (matched by path relative to the tree, whatever the format:
GEM <= 0.1 wrote JSON, rounded to 4 decimals, so use ``--tol 1e-4`` against it): per output parameter the largest
absolute difference and how many vertices differ by more than ``--tol``, and the vertices whose grid fallback differs
(reverted in one run only). Files present in one tree only are listed. Exit status 0 always: this reports, it does not
judge.
"""
import argparse
import glob
import os

import numpy as np

from .evaluate import read_estimates


def find_results(root):
    """{path relative to ``root`` without the extension: file} of every *_estimates.h5 / .json below ``root``."""
    files = glob.glob(os.path.join(root, "**", "*_estimates.h5"), recursive=True) + \
        glob.glob(os.path.join(root, "**", "*_estimates.json"), recursive=True)
    return {os.path.splitext(os.path.relpath(p, root))[0]: p for p in sorted(files)}


def compare_file(a, b, tol):
    ea, eb = read_estimates(a), read_estimates(b)
    rows = []
    for key in sorted(set(ea) & set(eb)):
        if key.startswith("_"):
            continue
        x, y = np.asarray(ea[key], dtype=float), np.asarray(eb[key], dtype=float)
        if x.shape != y.shape:
            rows.append((key, np.inf, max(x.size, y.size), max(x.size, y.size)))
            continue
        d = np.abs(x - y)
        d[np.isnan(x) & np.isnan(y)] = 0.0
        d[np.isnan(x) ^ np.isnan(y)] = np.inf
        rows.append((key, float(np.max(d)) if d.size else 0.0, int(np.count_nonzero(d > tol)), d.size))
    fa, fb = (set(np.asarray(e.get("_fallback_index", []), dtype=np.int64).tolist()) for e in (ea, eb))
    return rows, len(fa ^ fb), len(fa), len(fb)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reference")
    ap.add_argument("new")
    ap.add_argument("--tol", type=float, default=1e-6)
    args = ap.parse_args(argv)
    ref, new = find_results(args.reference), find_results(args.new)
    common = sorted(set(ref) & set(new))
    for only, label in ((sorted(set(ref) - set(new)), "reference only"), (sorted(set(new) - set(ref)), "new only")):
        if only:
            print(f"{len(only)} files in {label}" + (f", e.g. {only[0]}" if only else ""))
    worst = {}
    for rel in common:
        rows, fb_diff, fb_ref, fb_new = compare_file(ref[rel], new[rel], args.tol)
        print(f"\n{rel}\n  fallback: {fb_ref} reference, {fb_new} new, {fb_diff} vertices revert in one run only")
        for key, dmax, n_over, n in rows:
            print(f"  {key:24s} max |diff| {dmax:10.3g}   {n_over:6d} / {n} over {args.tol:g}")
            w = worst.setdefault(key, [0.0, 0, 0])
            w[0], w[1], w[2] = max(w[0], dmax), w[1] + n_over, w[2] + n
    if worst:
        print(f"\nover {len(common)} files:")
        for key, (dmax, n_over, n) in worst.items():
            print(f"  {key:24s} max |diff| {dmax:10.3g}   {n_over:8d} / {n} vertices over {args.tol:g} ({100 * n_over / max(n, 1):.3f}%)")


if __name__ == "__main__":
    main()

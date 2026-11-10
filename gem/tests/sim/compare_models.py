"""Compare the estimates of different pRF models (or analyses) on the same inputs, vertex by vertex.

    python -m gem.tests.sim.compare_models gaussian=DIR dog=DIR css=DIR ... [--reference gaussian] [--r2 0.1 0.3 0.5]

Every model should find about the same pRF centre where the data determine it. For each model against the reference
(the first NAME=DIR unless --reference), over the inputs both have (matched as in compare_results) and the vertices
whose R^2 is at least the threshold in both: the distance between the centres (median, 90th percentile, share within
0.5 and 1 deg), the eccentricity and polar-angle differences, and the size ratio (the elliptical model's size: the
geometric mean of its axes); the centre distance also per eccentricity of the reference; and the median centre distance
between every pair of models. Prints the tables; ``--out`` also writes them to a file.
"""
import argparse

import numpy as np

from .compare_results import find_results
from .evaluate import read_estimates


def load(path):
    e = read_estimates(path)
    minor = e.get("sigmaMinor", np.zeros_like(e["sigmaMajor"]))
    size = np.where(minor > 0, np.sqrt(np.abs(e["sigmaMajor"] * minor)), e["sigmaMajor"])
    return np.stack([e["Centerx0"], e["Centery0"], size, e["R2"]])                  # (4, V)


def pooled(trees, names):
    """{name: (4, total vertices)} over the inputs every named tree has, in the same vertex order."""
    common = sorted(set.intersection(*(set(trees[n]) for n in names)))
    out = {n: np.concatenate([load(trees[n][key]) for key in common], axis=1) for n in names}
    return out, len(common)


def pair_rows(a, b, threshold):
    ok = np.isfinite(a).all(0) & np.isfinite(b).all(0) & (a[3] >= threshold) & (b[3] >= threshold)
    a, b = a[:, ok], b[:, ok]
    dist = np.hypot(a[0] - b[0], a[1] - b[1])
    ecc_a, ecc_b = np.hypot(a[0], a[1]), np.hypot(b[0], b[1])
    angle = np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(a[1], a[0]) - np.arctan2(b[1], b[0]))))))
    return ok.sum(), dist, ecc_b - ecc_a, angle, b[2] / a[2], ecc_a


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trees", nargs="+", help="NAME=DIR")
    ap.add_argument("--reference", default=None)
    ap.add_argument("--r2", type=float, nargs="+", default=[0.1, 0.3, 0.5])
    ap.add_argument("--ecc", type=float, nargs="+", default=[0, 2, 5, 10, 20])
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    trees = {name: find_results(path) for name, path in (t.split("=", 1) for t in args.trees)}
    names = list(trees)
    ref = args.reference or names[0]
    lines = []
    say = lines.append

    for name in names:
        if name == ref:
            continue
        data, n_files = pooled(trees, [ref, name])
        say(f"\n== {name} vs {ref}: {n_files} inputs, {data[ref].shape[1]} vertices")
        say(f"{'R2 >=':>6s} {'vertices':>9s} {'centre dist median / p90':>25s} {'<0.5 deg':>9s} {'<1 deg':>7s} "
            f"{'ecc diff median':>16s} {'angle diff median':>18s} {'size ratio median':>18s}")
        for t in args.r2:
            n, dist, decc, angle, ratio, ecc = pair_rows(data[ref], data[name], t)
            if n == 0:
                continue
            say(f"{t:6.2f} {n:9d} {np.median(dist):12.3f} / {np.percentile(dist, 90):6.3f} deg {np.mean(dist < 0.5):9.3f} "
                f"{np.mean(dist < 1):7.3f} {np.median(decc):+16.3f} {np.median(angle):18.2f} {np.median(ratio):18.3f}")
        t = args.r2[len(args.r2) // 2]
        n, dist, _, _, _, ecc = pair_rows(data[ref], data[name], t)
        bins = np.digitize(ecc, args.ecc)
        cells = [f"{lo:g}-{hi:g}: {np.median(dist[bins == i + 1]):.3f} (n={np.sum(bins == i + 1)})"
                 for i, (lo, hi) in enumerate(zip(args.ecc[:-1], args.ecc[1:])) if np.any(bins == i + 1)]
        say(f"  centre distance by {ref} eccentricity (deg), R2 >= {t:g}: " + ", ".join(cells))

    t = args.r2[len(args.r2) // 2]
    say(f"\n== median centre distance (deg) between every pair, R2 >= {t:g} in both (inputs common to the pair)")
    say(" " * 12 + "".join(f"{n:>12s}" for n in names))
    for a in names:
        row = []
        for b in names:
            if a == b:
                row.append(f"{'-':>12s}")
                continue
            data, _ = pooled(trees, [a, b])
            n, dist, *_ = pair_rows(data[a], data[b], t)
            row.append(f"{np.median(dist):12.3f}" if n else f"{'n/a':>12s}")
        say(f"{a:>12s}" + "".join(row))

    text = "\n".join(lines)
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()

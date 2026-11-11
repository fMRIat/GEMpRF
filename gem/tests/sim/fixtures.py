"""Write simulated datasets plus a ready GEM config, for runs on the GPU server.

    python -m gem.tests.sim.fixtures OUT_DIR [--model gaussian_2d] [--suite standard|quick]
                                     [--stimulus 3n2|bar2d] [--hires 8] [--gpu 0] [--gpus 0,1]
    python -c "import gem; gem.run(config_filepath='OUT_DIR/config.xml')"
    python -m gem.tests.sim.evaluate OUT_DIR

Layout of OUT_DIR::

    sub-sim_task-bar_apertures.nii.gz
                                (rows, cols, 1, T_hi), pixdim[4] = stimulus TR; GEM reads the task
                                name from the file name, so it must contain ``task-<name>``
    <name>_bold.nii.gz          (n, 1, 1, T), pixdim[4] = scan TR; one per dataset
    <name>_truth.npz            true parameters, amplitudes, grid axes, CNR, noise, seed
    config.xml                  fixed-paths GEM config fitting every dataset (only for models GEM can fit)
    manifest.json               what was generated, with the exact command line
    results/                    written by GEM

Dataset names avoid dots (GEM names its output after ``basename.split('.')[0]``).
"""
import argparse
import dataclasses
import json
import os
import shutil
import sys
import xml.etree.ElementTree as ET

import numpy as np
import nibabel as nib

from . import reference as ref
from . import scenarios as sc

STIMULUS_FILENAME = "sub-sim_task-bar_apertures.nii.gz"
REPO_GEM_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STIM_3N2 = os.path.join(REPO_GEM_DIR, "tests", "testdata", "simulated", "3n2", "sub-001_ses-3n2_task-prf_apertures.nii.gz")
CONFIG_TEMPLATE = os.path.join(REPO_GEM_DIR, "configs", "analysis_configs", "analysis_config.xml")

#: reference model name -> GEM <pRF_model><model> value, for models GEM can fit today
GEM_MODEL_NAMES = {"gaussian_2d": "2d_gaussian", "gaussian_1d": "1d_gaussian", "dog": "dog", "css": "css", "dn": "dn",
                   "elliptical_gaussian": "elliptical_gaussian"}

#: (set, CNR, noise) combinations per suite; n vertices per set
SUITES = {
    "quick": dict(sets={"on_grid": 100, "off_grid": 100}, conditions=[(np.inf, "white"), (2.5, "white")]),
    "standard": dict(sets={"on_grid": 200, "off_grid": 400, "hard": None},
                     conditions=[(np.inf, "white"), (5.0, "white"), (2.5, "white"), (1.0, "white"), (2.5, "ar1")]),
}


def cnr_tag(cnr):
    return "inf" if not np.isfinite(cnr) else f"{cnr:g}".replace(".", "p")


def load_stimulus(kind, hires):
    if kind == "3n2":
        img = nib.load(STIM_3N2)
        frames = np.asarray(img.dataobj, dtype=np.float64).squeeze()
        stim = ref.RefStimulus(frames=frames, TR=float(img.header["pixdim"][4]), radius=10.0)
    elif kind == "bar2d":
        stim = sc.bar_stimulus_2d(size=101, n_frames=200, radius=10.0)
    elif kind == "bar1d":
        stim = sc.bar_stimulus_1d(size=101, n_frames=200, radius=10.0)
    else:
        raise ValueError(kind)
    if hires and hires > 1:
        stim = ref.RefStimulus(frames=np.repeat(stim.frames, hires, axis=2), TR=stim.TR / hires,
                               radius=stim.radius, n_down=stim.num_frames, slice_time_ref=0.5)
    return stim


def run_stimulus(stim, reverse=False, frames=None):
    """A run's stimulus: ``stim`` cut to its first ``frames`` frames (no hires) and/or played backwards."""
    if frames:
        if stim.n_down is not None:
            raise SystemExit("--frames with --hires is not supported")
        stim = dataclasses.replace(stim, frames=stim.frames[..., :frames])
    if reverse:
        stim = dataclasses.replace(stim, frames=stim.frames[..., ::-1])
    return dataclasses.replace(stim, frames=np.ascontiguousarray(stim.frames))


def manifest_stimulus(manifest):
    """The stimulus a sim run (its manifest.json) was simulated with."""
    return run_stimulus(load_stimulus(manifest["stimulus"], manifest["hires"]), manifest.get("reverse", False),
                        manifest.get("frames"))


def truth_sets(model, suite, grid, rng, stim_radius, stim=None):
    from .evaluate import interior_mask

    sets = {}
    # centres inside the stimulus; half the truths with the whole pRF inside (interior, well identified),
    # half reaching over the aperture edge (position/size trade-off) -- scored separately by evaluate
    # DoG: only measured centre/surround configurations (scenarios.plausible)
    centre, plausible = sc.inside(model, stim_radius * 0.95), sc.plausible(model, stim) or (lambda P: True)
    inside = lambda P: centre(P) & plausible(P)                                  # noqa: E731
    interior = lambda P: inside(P) & interior_mask(model, P, stim_radius)        # noqa: E731
    edge = lambda P: inside(P) & ~interior_mask(model, P, stim_radius)           # noqa: E731
    for set_name, n in SUITES[suite]["sets"].items():
        if set_name in ("on_grid", "off_grid"):
            draw = sc.on_grid if set_name == "on_grid" else sc.off_grid
            p = np.concatenate([draw(grid, n // 2, rng, within=interior), draw(grid, n - n // 2, rng, within=edge)])
            a = sc.amplitudes(model, p, rng)
        else:
            cases = sc.hard_cases(model, stim_radius)
            p = np.concatenate([c[0] for c in cases.values()])
            a = np.concatenate([np.repeat(np.atleast_2d(c[1]), len(c[0]), axis=0) for c in cases.values()])
            # one copy per case is too few under noise: replicate
            p, a = np.repeat(p, 20, axis=0), np.repeat(a, 20, axis=0)
        sets[set_name] = (p, a)
    return sets


def write_nifti(path, data, tr):
    img = nib.Nifti1Image(np.asarray(data, dtype=np.float32), np.eye(4))
    img.header["pixdim"][4] = tr
    img.header.set_xyzt_units("mm", "sec")
    nib.save(img, path)


def write_config(out_dir, stim, bold_paths, gem_model, grid_spec, gpus, batches, refine=True, trust_region=None,
                 min_coverage=None, derivatives=None, staged=None, host_cache="auto", workers="1", precision="float64"):
    cfg_path = os.path.join(out_dir, "config.xml")
    shutil.copyfile(CONFIG_TEMPLATE, cfg_path)
    tree = ET.parse(cfg_path)
    root = tree.getroot()
    root.find(".//grid_search").set("precision", precision)

    root.find(".//refine_fitting").set("enable", "True" if refine else "False")
    if trust_region is not None:
        root.find(".//refine_fitting").set("trust_region_steps", f"{trust_region:g}")
    if derivatives is not None:
        root.find(".//refine_fitting").set("derivatives", derivatives)
    if staged is not None:                                         # staged search with this window (grid steps)
        root.find(".//staged_search").set("enable", "True")
        root.find(".//staged_search").set("window_steps", str(staged))
        root.find(".//staged_search").set("host_cache", str(host_cache))
    root.find(".//input_datasrc/BIDS").set("enable", "False")

    rows, cols = stim.frames.shape[:2]
    root.find(".//stimulus/visual_field").text = f"{stim.radius:g}"
    root.find(".//stimulus/width").text = str(cols)
    root.find(".//stimulus/height").text = str(rows)
    root.find(".//stimulus/binarization").set("enable", "False")
    htr = root.find(".//stimulus/high_temporal_resolution")
    if stim.n_down is None:
        htr.set("enable", "false")
    else:
        htr.set("enable", "true")
        htr.set("num_frames_downsampled", str(stim.n_down))
        htr.set("slice_time_ref", f"{stim.slice_time_ref:g}")
    root.find(".//fixed_paths/stimulus_filepath").text = os.path.join(out_dir, STIMULUS_FILENAME)

    mdf = root.find(".//fixed_paths/measured_data_filepath")
    for fp in mdf.findall("filepath"):
        mdf.remove(fp)
    for p in bold_paths:
        ET.SubElement(mdf, "filepath").text = p

    results = root.find(".//fixed_paths/results")
    results.set("output_format", "hdf5")
    results.find("basepath").text = os.path.join(out_dir, "results")
    results.find("custom_filename_postfix").text = ""
    results.find("prepend_date").text = "False"

    root.find(".//pRF_model/model").text = gem_model
    root.find(".//measured_data/batches").text = str(batches)

    gpu = root.find(".//gpu")
    gpu.set("workers", str(workers))
    gpu.find("default_gpu").text = str(gpus[0])
    extra = gpu.find("additional_available_gpus")
    for g in extra.findall("gpu"):
        extra.remove(g)
    for g in gpus[1:]:
        ET.SubElement(extra, "gpu").text = str(g)

    ss = root.find(".//search_space")
    ss.set("write_debug_info", "false")
    hrf = ss.find("default_hrf")
    p = ref.DEFAULT_HRF
    hrf.set("t", f"({p['t_start']:g}, {p['t_stop']:g})")
    hrf.set("TR", "auto")
    for key, attr in [("peak_delay", "peak_delay"), ("under_delay", "under_shoot_delay"), ("peak_disp", "peak_disp"),
                      ("under_disp", "under_disp"), ("peak_to_undershoot", "peak_to_undershoot")]:
        hrf.set(attr, f"{p[key]:g}")
    hrf.set("normalize", "true")

    axes = grid_spec.axes
    xy = axes["mu_x"] if "mu_x" in axes else axes["mu"]          # 1-D model: positions along x only
    sg = ss.find("default_spatial_grid")
    sg.set("visual_field_radius", f"{xy.max():g}")
    sg.set("num_horizontal_prfs", str(len(xy)))
    sg.set("num_vertical_prfs", str(len(axes.get("mu_y", [0]))))
    if min_coverage is not None:
        sg.set("min_coverage", f"{min_coverage:g}")
    if "sigma_surround" in axes or "sigma_normalization" in axes:  # DoG / DN: a log-spaced axis of its own
        sur = axes["sigma_surround"] if "sigma_surround" in axes else axes["sigma_normalization"]
        node = ss.find("default_surround_sigmas")
        if node is None:
            node = ET.SubElement(ss, "default_surround_sigmas")
        node.set("num_sigmas", str(len(sur)))
        node.set("min_sigma", f"{sur.min():g}")
        node.set("max_sigma", f"{sur.max():g}")
    if "log_n" in axes:                                            # CSS: a log-spaced exponent axis
        ex = np.exp(axes["log_n"])
        node = ss.find("default_exponents")
        if node is None:
            node = ET.SubElement(ss, "default_exponents")
        node.set("num_exponents", str(len(ex)))
        node.set("min_exponent", f"{ex.min():g}")
        node.set("max_exponent", f"{ex.max():g}")
    if "ellipticity_1" in axes:                                    # elliptical: e1, e2 up to the largest aspect ratio
        e = axes["ellipticity_1"]
        node = ss.find("default_ellipticities")
        if node is None:
            node = ET.SubElement(ss, "default_ellipticities")
        node.set("num_ellipticities", str(len(e)))
        node.set("max_aspect_ratio", f"{np.exp(e.max()):g}")
    if "log_normalization_gain" in axes:                           # DN: log-spaced normalization gains
        gains = np.exp(axes["log_normalization_gain"])
        node = ss.find("default_normalization_gains")
        if node is None:
            node = ET.SubElement(ss, "default_normalization_gains")
        node.set("num_gains", str(len(gains)))
        node.set("min_gain", f"{gains.min():g}")
        node.set("max_gain", f"{gains.max():g}")
    sig = next(axes[k] for k in ("sigma", "sigma_center", "size", "sigma_activation") if k in axes)  # CSS: sizes
    sd = ss.find("default_sigmas")
    sd.set("num_sigmas", str(len(sig)))
    sd.set("min_sigma", f"{sig.min():g}")
    sd.set("max_sigma", f"{sig.max():g}")
    ss.find("nDCT").set("value", "1")

    tree.write(cfg_path)
    return cfg_path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir")
    ap.add_argument("--model", default="gaussian_2d", choices=sorted(ref.MODELS))
    ap.add_argument("--suite", default="standard", choices=sorted(SUITES))
    ap.add_argument("--stimulus", default=None, choices=["3n2", "bar2d", "bar1d"],
                    help="default: 3n2 for the 2-D model, bar1d for the 1-D model")
    ap.add_argument("--hires", type=int, default=0, help="upsample the stimulus in time by this factor")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise-seed", type=int, default=None,
                    help="base of the noise seeds (default: --seed): the same truths with other noise")
    ap.add_argument("--reverse", action="store_true",
                    help="the stimulus played backwards in time: a second run of the same truths (concatenated runs)")
    ap.add_argument("--frames", type=int, default=None,
                    help="only the stimulus's first FRAMES frames (no --hires): a shorter run of the same truths")
    ap.add_argument("--gpus", default="0", help="comma-separated GPU ids; the first is the default GPU")
    ap.add_argument("--batches", type=int, default=4)
    ap.add_argument("--no-refine", action="store_true", help="grid search only (convention check)")
    ap.add_argument("--trust-region", type=float, default=None,
                    help="refine trust region in grid steps (0 = off, i.e. pre-change GEM); default: config template")
    ap.add_argument("--min-coverage", type=float, default=None,
                    help="grid cut: drop points whose pRF lies less than this on the stimulus (0 = off); default: template")
    ap.add_argument("--derivatives", default=None, choices=["auto", "precomputed", "host", "on_demand", "none"],
                    help="derivative signals for the fine fit; default: config template (auto)")
    ap.add_argument("--precision", default="float64", choices=["float64", "float32"],
                    help="config grid_search/@precision: the grid search's products")
    ap.add_argument("--staged", type=int, default=None,
                    help="staged search with this window in grid steps (models that allow it); default: full grid search")
    ap.add_argument("--host-cache", default="auto", choices=["auto", "float32", "off"],
                    help="staged search: the model's signals cached in host memory (off: synthesized per batch)")
    ap.add_argument("--only", default=None, help="comma-separated set names to keep, e.g. on_grid")
    ap.add_argument("--workers", default="1",
                    help="config gpu/@workers (gem.utils.workers); default 1: one process, whatever --gpus lists")
    args = ap.parse_args(argv)

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    if args.stimulus is None:
        args.stimulus = "bar1d" if args.model == "gaussian_1d" else "3n2"
    if (args.model == "gaussian_1d") != (args.stimulus == "bar1d"):
        raise SystemExit(f"model {args.model} needs a {'1-D' if args.model == 'gaussian_1d' else '2-D'} stimulus")
    stim = load_stimulus(args.stimulus, args.hires)
    grid = sc.default_grid(args.model)
    scan_tr = stim.TR * (args.hires if args.hires and args.hires > 1 else 1)

    sets = truth_sets(args.model, args.suite, grid, rng, stim.radius, stim)    # drawn from the whole stimulus
    stim = run_stimulus(stim, args.reverse, args.frames)
    write_nifti(os.path.join(out_dir, STIMULUS_FILENAME), stim.frames[:, :, None, :], stim.TR)
    if args.only:
        sets = {k: v for k, v in sets.items() if k in args.only.split(",")}
    bold_paths, datasets = [], []
    seed = (args.seed if args.noise_seed is None else args.noise_seed) * 1000
    for set_name, (params, amps) in sets.items():
        for cnr, noise in SUITES[args.suite]["conditions"]:
            seed += 1
            name = f"sim-{args.model.replace('_', '')}_set-{set_name.replace('_', '')}_cnr-{cnr_tag(cnr)}_noise-{noise}"
            sim = ref.simulate(args.model, params, amps, stim, cnr=cnr, noise=noise, seed=seed)
            bold = os.path.join(out_dir, f"{name}_bold.nii.gz")
            write_nifti(bold, sim.Y.T[:, None, None, :], scan_tr)
            np.savez(os.path.join(out_dir, f"{name}_truth.npz"), model=args.model, params=sim.params,
                     amplitudes=sim.amplitudes, parameter_names=np.array(ref.parameter_names(args.model)),
                     linear_names=np.array(ref.linear_names(args.model)), cnr=cnr, noise=noise, seed=seed,
                     set=set_name, stim_radius=stim.radius, **{f"axis_{k}": v for k, v in grid.axes.items()})
            bold_paths.append(bold)
            datasets.append(dict(name=name, set=set_name, cnr=float(cnr), noise=noise, seed=seed, n=len(params)))

    cfg = None
    if args.model in GEM_MODEL_NAMES:
        cfg = write_config(out_dir, stim, bold_paths, GEM_MODEL_NAMES[args.model], grid,
                           [int(g) for g in args.gpus.split(",")], args.batches, refine=not args.no_refine,
                           trust_region=args.trust_region, min_coverage=args.min_coverage, derivatives=args.derivatives,
                           staged=args.staged, host_cache=args.host_cache, workers=args.workers, precision=args.precision)

    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(dict(command=" ".join([sys.executable, "-m", "gem.tests.sim.fixtures"] + (argv or sys.argv[1:])),
                       model=args.model, suite=args.suite, stimulus=args.stimulus, hires=args.hires,
                       reverse=args.reverse, frames=args.frames,
                       seed=args.seed, config=cfg, datasets=datasets), f, indent=2)
    print(f"wrote {len(datasets)} datasets to {out_dir}" + (f"; config: {cfg}" if cfg else " (no GEM config: model not fittable yet)"))


if __name__ == "__main__":
    main()

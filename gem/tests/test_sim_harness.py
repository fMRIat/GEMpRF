"""Tier-a (CPU) checks of the simulation harness plumbing: fixtures -> estimates -> metrics -> regression check.

No GPU and no GEM run: the estimates are written by hand in GEM's HDF5 layout. Writes only below
gem/tests/temp/ (gitignored) and removes what it wrote.

    python -m pytest gem/tests/test_sim_harness.py -q
"""
import glob
import os
import shutil

import h5py
import numpy as np

from sim import evaluate, fixtures

TEMP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "temp", "sim_harness_roundtrip")


def _write_estimates(out_dir, perturb=0.0, revert_every=0):
    os.makedirs(os.path.join(out_dir, "results"), exist_ok=True)
    for t in glob.glob(os.path.join(out_dir, "*_truth.npz")):
        truth = np.load(t)
        P = truth["params"].copy()
        P[:, 0] += perturb
        name = os.path.basename(t)[: -len("_truth.npz")]
        with h5py.File(os.path.join(out_dir, "results", f"{name}_estimates.h5"), "w") as f:
            g = f.create_group("parameters")
            for col, key in enumerate(("Centerx0", "Centery0", "sigmaMajor")):
                g[key] = P[:, col].astype(np.float32)
            g["R2"] = np.ones(len(P), np.float32)
            if revert_every:
                fb = f.create_group("grid_fallback")
                idx = np.arange(0, len(P), revert_every)
                fb["vertex_index"] = idx.astype(np.int32)
                fb["reason"] = np.full(len(idx), 4, np.uint8)
                fb["reason_legend"] = "1=worse_error, 2=nan, 4=x_too_far"


def test_fixtures_evaluate_and_regression_check():
    shutil.rmtree(TEMP, ignore_errors=True)
    try:
        fixtures.main([TEMP, "--suite", "quick", "--seed", "3"])
        assert os.path.exists(os.path.join(TEMP, "config.xml"))
        assert len(glob.glob(os.path.join(TEMP, "*_bold.nii.gz"))) == 4

        _write_estimates(TEMP)
        perfect = evaluate.evaluate(TEMP)
        assert len(perfect) == 4
        for m in perfect.values():
            assert m["within_half_step"] == 1.0
            assert all(v["rmse_steps"] < 1e-5 for v in m["params"].values())
        assert evaluate.compare(perfect, perfect) == []

        # a quarter-step shift in x and a few reverts must register as regressions
        step = next(iter(perfect.values()))["params"]["mu_x"]["step"]
        _write_estimates(TEMP, perturb=0.25 * step, revert_every=10)
        worse = evaluate.evaluate(TEMP)
        problems = evaluate.compare(worse, perfect)
        assert any("mu_x RMSE" in p for p in problems)
        assert any("reverts" in p for p in problems)
        assert all(m["fallback"]["x_too_far"] == m["fallback"]["total"] == 10 for m in worse.values())
    finally:
        shutil.rmtree(TEMP, ignore_errors=True)


def test_1d_fixtures_write_a_one_row_stimulus_and_a_1d_gaussian_config():
    import nibabel as nib
    from gem.configs.config_manager import ConfigurationWrapper as cfg

    out = TEMP + "_1d"
    shutil.rmtree(out, ignore_errors=True)
    try:
        fixtures.main([out, "--model", "gaussian_1d", "--suite", "quick", "--seed", "1"])
        stim = np.asarray(nib.load(os.path.join(out, fixtures.STIMULUS_FILENAME)).dataobj)
        assert stim.shape == (1, 101, 1, 200) and stim.squeeze().ndim == 2     # GEM reads it as one row
        cfg.load_configuration(run_type=None, config_filepath=os.path.join(out, "config.xml"))
        assert cfg.pRF_model_details["model"] == "1d_gaussian"
        assert cfg.stimulus["height"] == "1" and cfg.stimulus["width"] == "101"
        assert cfg.default_spatial_grid["num_horizontal_prfs"] == 51
        truth = np.load(glob.glob(os.path.join(out, "*_truth.npz"))[0])
        assert truth["params"].shape[1] == 2 and list(truth["parameter_names"]) == ["mu", "sigma"]
    finally:
        shutil.rmtree(out, ignore_errors=True)

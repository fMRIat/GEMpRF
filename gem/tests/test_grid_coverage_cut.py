"""Tier-a (CPU) tests of the grid cut by stimulus coverage (default_spatial_grid/@min_coverage).

    python -m pytest gem/tests/test_grid_coverage_cut.py -q --basetemp=gem/tests/temp/pytest
"""
import os
import shutil

import numpy as np

from gem.model.prf_gaussian_model import PRFGaussianModel
from gem.run.run_gem_prf_analysis import GEMpRFAnalysis
from gem.space.PRFSpace import PRFSpace


class _Stim:
    """Stimulates only the disc of radius 5 deg inside a +-10 deg, 81 x 81 pixel field."""

    def __init__(self):
        c = np.linspace(-10, 10, 81)
        yy, xx = np.meshgrid(c, c, indexing="ij")
        self.resampled_data = np.repeat(((xx ** 2 + yy ** 2) <= 25)[:, :, None], 3, axis=2).astype(float)
        self.x_range_cpu = self.y_range_cpu = c


def _gaussian():
    return object.__new__(PRFGaussianModel)              # skip __init__: it compiles the CUDA module


class _Cfg:
    def __init__(self, min_coverage):
        self.default_spatial_grid = {"min_coverage": min_coverage}


def _space():
    xx = np.linspace(-10, 10, 21)
    x_mesh, y_mesh = np.meshgrid(xx, xx)
    ps = PRFSpace(np.column_stack((x_mesh.ravel(), y_mesh.ravel())), PRFSpace.make_extra_dimensions(np.array([0.5, 2.0, 4.0])))
    ps.convert_spatial_to_multidim()
    ps.keep_validated_sampling_points(lambda P: np.where(P[:, 0] ** 2 + P[:, 1] ** 2 < 100)[0])
    return ps


def test_cut_keeps_overlapping_outside_centres_and_drops_points_the_stimulus_barely_touches():
    ps = _space()
    before = ps.multi_dim_points_cpu.copy()
    GEMpRFAnalysis.cut_low_coverage_grid_points(_Cfg(0.1), ps, _gaussian(), _Stim())
    kept = {tuple(p) for p in ps.multi_dim_points_cpu}
    assert (0.0, 0.0, 0.5) in kept                       # inside the stimulated disc
    assert (6.0, 0.0, 2.0) in kept                       # centre outside the disc, wide enough to overlap it
    assert (9.0, 0.0, 0.5) not in kept                   # small and far outside: the stimulus never reaches it
    assert len(kept) < len(before)
    # neighbourhoods follow the cut grid
    cols = ps.neighbour_columns(np.arange(len(ps.multi_dim_points_cpu)))
    assert cols.max() < len(ps.multi_dim_points_cpu)


def test_zero_disables_the_cut():
    ps = _space()
    n = len(ps.multi_dim_points_cpu)
    GEMpRFAnalysis.cut_low_coverage_grid_points(_Cfg(0.0), ps, _gaussian(), _Stim())
    assert len(ps.multi_dim_points_cpu) == n


def test_config_default_and_override():
    from gem.configs.config_manager import ConfigurationWrapper as cfg
    from sim import fixtures

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "temp", "coverage_cut_config")
    shutil.rmtree(out, ignore_errors=True)
    try:
        fixtures.main([out, "--suite", "quick", "--only", "on_grid"])
        cfg.load_configuration(run_type=None, config_filepath=os.path.join(out, "config.xml"))
        assert cfg.default_spatial_grid["min_coverage"] == 0.1
        fixtures.main([out, "--suite", "quick", "--only", "on_grid", "--min-coverage", "0"])
        cfg.load_configuration(run_type=None, config_filepath=os.path.join(out, "config.xml"))
        assert cfg.default_spatial_grid["min_coverage"] == 0.0
        path = os.path.join(out, "config.xml")
        with open(path) as f:
            text = f.read()
        with open(path, "w") as f:
            f.write(text.replace(' min_coverage="0"', ""))
        cfg.load_configuration(run_type=None, config_filepath=path)
        assert cfg.default_spatial_grid["min_coverage"] == 0.1      # older configs get the default
    finally:
        shutil.rmtree(out, ignore_errors=True)

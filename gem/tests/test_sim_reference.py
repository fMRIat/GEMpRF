"""Tier-a (CPU) checks of the independent simulation reference (gem/tests/sim/reference.py).

The reference is the yardstick for GEM's recovery tests, so it is checked first: against GEM's own CPU
helpers where the convention is GEM's (HRF, downsampling, grid), and against identities where it is not.

    python -m pytest gem/tests/test_sim_reference.py -q
"""
import numpy as np

from sim import reference as ref
from sim import scenarios as sc


def _stim2d():
    return sc.bar_stimulus_2d(size=41, n_frames=96)


def test_hrf_matches_gem_spm_hrf_compat():
    from gem.signals.hrf_generator import spm_hrf_compat

    p = ref.DEFAULT_HRF
    for TR in (1.0, 0.125, 1.5):
        t = np.arange(p["t_start"], p["t_stop"], TR)
        args = (p["peak_delay"], p["under_delay"], p["peak_disp"], p["under_disp"], p["peak_to_undershoot"], True)
        assert np.allclose(ref.spm_hrf(t, *args), spm_hrf_compat(t, *args), rtol=1e-12, atol=1e-15)


def test_downsample_indices_match_gem():
    from gem.signals.signal_synthesizer import SignalSynthesizer

    class _Stim:
        HighTemporalResolutionEnabled = True

    for T_hi, n_down, ref_frac in [(3080, 385, 0.5), (2400, 300, 0.0), (1000, 333, 0.5), (240, 240, 0.5)]:
        stim = _Stim()
        stim.NumFramesDownsampled, stim.SliceTimeRef = n_down, ref_frac
        gem = SignalSynthesizer.downsample_frame_indices(stim, T_hi)
        assert np.array_equal(ref.downsample_indices(T_hi, n_down, ref_frac), gem), (T_hi, n_down, ref_frac)


def test_dct_basis_is_orthonormal_and_spans_cosines():
    T, nDCT = 200, 2
    Q = ref.dct_basis(T, nDCT)
    assert Q.shape == (T, 2 * nDCT + 1)
    assert np.allclose(Q.T @ Q, np.eye(Q.shape[1]), atol=1e-12) and Q[0, 0] > 0
    tc = np.linspace(0, 2 * np.pi, T)
    for f in np.arange(0, nDCT + 0.5, 0.5):
        assert np.allclose(ref.project_out(np.cos(f * tc)[None], Q), 0.0, atol=1e-10)


def test_pixel_coordinates_rows_are_y_columns_are_x():
    stim = ref.RefStimulus(frames=np.zeros((3, 5, 4)), TR=1.0, radius=2.0)
    x, y = stim.pixel_coordinates()
    assert np.allclose(x.reshape(3, 5)[0], np.linspace(-2, 2, 5))
    assert np.allclose(y.reshape(3, 5)[:, 0], np.linspace(-2, 2, 3))


def test_hrf_first_equals_hrf_last():
    """GEM convolves the stimulus with the HRF before the spatial projection; the reference convolves the
    neural drive. For the (stimulus-linear) Gaussian the two are the same."""
    stim = _stim2d()
    h = ref.hrf_curve(stim)
    x, y = stim.pixel_coordinates()
    w = ref.gaussian_weights(x, y, [1.5, -3.0], [2.0, 0.5], [1.0, 2.5])
    stim_conv = ref.convolve_causal(stim.flat_frames(), h)
    assert np.allclose(w @ stim_conv, ref.convolve_causal(w @ stim.flat_frames(), h), rtol=1e-10, atol=1e-10)


def test_high_resolution_sampling_is_applied_after_the_hrf():
    base = _stim2d()
    hi = ref.RefStimulus(frames=np.repeat(base.frames, 8, axis=2), TR=base.TR / 8, radius=base.radius,
                         n_down=base.num_frames, slice_time_ref=0.5)
    p = np.array([[1.0, 2.0, 1.5]])
    s_hi = ref.bold_signals(p, hi)[0]
    assert s_hi.shape == (base.num_frames,)
    x, y = hi.pixel_coordinates()
    full = ref.convolve_causal(ref.neural_drive(ref.gaussian_weights(x, y, *p.T), hi), ref.hrf_curve(hi))[0]
    assert np.array_equal(s_hi, full[ref.downsample_indices(hi.num_frames_hi, hi.n_down, 0.5)])


def test_noise_free_data_is_fitted_exactly():
    stim = _stim2d()
    sim = ref.simulate("gaussian_2d", [[2.0, 1.0, 1.2]], [[1.5]], stim, drift_scale=50.0, seed=1)
    assert np.allclose(sim.Y, sim.clean)
    beta, r2 = ref.best_linear_fit([2.0, 1.0, 1.2], sim.Y[:, 0], stim)
    assert np.isclose(beta, 1.5, rtol=1e-8) and r2 > 1 - 1e-10


def test_cnr_and_noise_statistics():
    stim = sc.bar_stimulus_2d(size=31, n_frames=400)
    p = np.tile([1.0, 1.0, 1.5], (400, 1))
    Q = ref.dct_basis(stim.num_frames, 1)
    for noise, rho in (("white", 0.0), ("ar1", 0.4)):
        sim = ref.simulate("gaussian_2d", p, [[1.0]], stim, cnr=2.0, noise=noise, rho=rho, seed=3)
        pred = sim.clean.T - 1000.0
        assert np.allclose(np.sqrt(np.mean(ref.project_out(pred, Q) ** 2, axis=1)), 2.0)
        eps = (sim.Y - sim.clean).T
        assert abs(eps.std() - 1.0) < 0.02
        lag1 = np.mean(eps[:, 1:] * eps[:, :-1]) / np.mean(eps ** 2)
        assert abs(lag1 - rho) < 0.02, (noise, lag1)


def test_simulation_is_deterministic_per_seed():
    stim = _stim2d()
    a = ref.simulate("gaussian_2d", [[1.0, 1.0, 1.0]], [[1.0]], stim, cnr=1.0, seed=7)
    b = ref.simulate("gaussian_2d", [[1.0, 1.0, 1.0]], [[1.0]], stim, cnr=1.0, seed=7)
    c = ref.simulate("gaussian_2d", [[1.0, 1.0, 1.0]], [[1.0]], stim, cnr=1.0, seed=8)
    assert np.array_equal(a.Y, b.Y) and not np.array_equal(a.Y, c.Y)


def test_on_and_off_grid_samples_respect_the_grid():
    rng = np.random.default_rng(0)
    grid = sc.default_grid("gaussian_2d")
    pts = grid.points()
    on = sc.on_grid(grid, 20, rng)
    assert all(np.any(np.all(np.isclose(pts, p), axis=1)) for p in on)
    off = sc.off_grid(grid, 20, rng)
    assert off.shape == (20, 3) and grid.valid(off).all()
    assert not any(np.any(np.all(np.isclose(pts, p), axis=1)) for p in off)


def test_gem_gaussian_grid_matches_gem_construction():
    """Same points as GEM: linspace xy square x linspace sigma, kept where x^2 + y^2 < radius^2."""
    grid = sc.gem_gaussian_grid(radius=13.5, n_xy=51)
    xx = np.linspace(-13.5, 13.5, 51)
    x_mesh, y_mesh = np.meshgrid(xx, xx)
    xy = np.column_stack((y_mesh.ravel(), x_mesh.ravel()))
    pts = np.array([[a, b, s] for a, b in xy for s in np.linspace(0.5, 5, 8)])
    pts = pts[pts[:, 0] ** 2 + pts[:, 1] ** 2 < 13.5 ** 2]
    mine = grid.points()
    assert len(mine) == len(pts) and np.array_equal(np.unique(mine, axis=0), np.unique(pts, axis=0))


def test_hard_cases_evaluate():
    stim = _stim2d()
    for name, (params, amps) in sc.hard_cases("gaussian_2d").items():
        assert np.all(np.isfinite(ref.predict("gaussian_2d", params, np.repeat(amps, len(params), axis=0), stim))), name


def test_gaussian_1d_is_the_2d_gaussian_on_a_one_row_stimulus_at_y_zero():
    stim = sc.bar_stimulus_1d(size=61, n_frames=100)
    x, y = stim.pixel_coordinates()
    assert np.all(y == 0) and np.allclose(x, np.linspace(-10, 10, 61))
    p1 = np.array([[2.0, 1.5], [-6.0, 0.4]])
    assert np.array_equal(ref.predict("gaussian_1d", p1, [[1.0], [1.0]], stim),
                          ref.predict("gaussian_2d", np.c_[p1[:, 0], np.zeros(2), p1[:, 1]], [[1.0], [1.0]], stim))
    sim = ref.simulate("gaussian_1d", [[2.0, 1.5]], [[0.7]], stim, drift_scale=10.0, seed=2)
    beta, r2 = ref.best_linear_fit(ref.as_2d_params("gaussian_1d", [[2.0, 1.5]])[0], sim.Y[:, 0], stim)
    assert np.isclose(beta, 0.7, rtol=1e-8) and r2 > 1 - 1e-10

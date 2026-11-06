"""Tier-a (CPU) checks of the independent simulation reference, plan Phase T.

The reference (gem/tests/sim/reference.py) is the yardstick for every later phase, so it is checked
first: against GEM's own CPU helpers where the convention is GEM's (HRF, downsampling), and against
algebraic identities between the models where it is not.

Runs without a GPU:

    python -m pytest gem/tests/test_sim_reference.py -q
"""
import numpy as np

from sim import reference as ref
from sim import scenarios as sc


def _stim2d():
    return sc.bar_stimulus_2d(size=41, n_frames=96)


# --------------------------------------------------------------------------------------------------
# Conventions shared with GEM
# --------------------------------------------------------------------------------------------------

def test_hrf_matches_gem_spm_hrf_compat():
    from gem.signals.hrf_generator import spm_hrf_compat

    for TR in (1.0, 0.125, 1.5):
        p = ref.DEFAULT_HRF
        t = np.arange(p["t_start"], p["t_stop"], TR)
        mine = ref.spm_hrf(t, p["peak_delay"], p["under_delay"], p["peak_disp"], p["under_disp"],
                           p["peak_to_undershoot"], True)
        gem = spm_hrf_compat(t, p["peak_delay"], p["under_delay"], p["peak_disp"], p["under_disp"],
                             p["peak_to_undershoot"], True)
        assert np.allclose(mine, gem, rtol=1e-12, atol=1e-15)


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
    assert np.allclose(Q.T @ Q, np.eye(Q.shape[1]), atol=1e-12)
    assert Q[0, 0] > 0
    tc = np.linspace(0, 2 * np.pi, T)
    for f in np.arange(0, nDCT + 0.5, 0.5):
        assert np.allclose(ref.project_out(np.cos(f * tc)[None], Q), 0.0, atol=1e-10)


def test_pixel_coordinates_rows_are_y_columns_are_x():
    stim = ref.RefStimulus(frames=np.zeros((3, 5, 4)), TR=1.0, radius=2.0)
    x, y = stim.pixel_coordinates()
    assert np.allclose(x.reshape(3, 5)[0], np.linspace(-2, 2, 5))
    assert np.allclose(y.reshape(3, 5)[:, 0], np.linspace(-2, 2, 3))


def test_hrf_first_equals_hrf_last_for_stimulus_linear_models():
    """GEM convolves the stimulus with the HRF before the spatial projection; for linear models that is
    the same as convolving the neural drive. The reference does the latter."""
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
    s_hi = ref.bold_bases("gaussian_2d", p, hi)[0, 0]
    assert s_hi.shape == (base.num_frames,)
    full = ref.convolve_causal(ref.neural_bases("gaussian_2d", p, hi)[0], ref.hrf_curve(hi))[0]
    assert np.array_equal(s_hi, full[ref.downsample_indices(hi.num_frames_hi, hi.n_down, 0.5)])


# --------------------------------------------------------------------------------------------------
# Identities between the models
# --------------------------------------------------------------------------------------------------

def test_gaussian_1d_equals_2d_on_a_single_row_with_mu_y_zero():
    """The plan runs the 1-D model through the 2-D kernel with one stimulus row at y = 0."""
    s1 = sc.bar_stimulus_1d(n_points=61, n_frames=100)
    s2 = ref.RefStimulus(frames=s1.frames[None, :, :], TR=s1.TR, radius=10.0)
    # one row: linspace(-r, r, 1) is [-r], so shift the row to y = 0 by using mu_y = -r
    p1 = np.array([[2.0, 1.5], [-6.0, 0.4]])
    p2 = np.c_[p1[:, 0], np.full(2, -10.0), p1[:, 1]]
    assert np.allclose(ref.bold_bases("gaussian_1d", p1, s1), ref.bold_bases("gaussian_2d", p2, s2), rtol=1e-12)


def test_elliptical_reduces_to_isotropic_and_is_pi_periodic():
    stim = _stim2d()
    iso = ref.bold_bases("gaussian_2d", [[1.0, -2.0, 1.7]], stim)
    for theta in (0.0, 0.9, 2.5):
        ell = ref.bold_bases("elliptical", [[1.0, -2.0, 1.7, 1.7, theta]], stim)
        assert np.allclose(ell, iso, rtol=1e-12)
    a = ref.bold_bases("elliptical", [[1.0, -2.0, 3.0, 1.0, 0.4]], stim)
    assert np.allclose(a, ref.bold_bases("elliptical", [[1.0, -2.0, 3.0, 1.0, 0.4 + np.pi]], stim), rtol=1e-10)
    assert np.allclose(a, ref.bold_bases("elliptical", [[1.0, -2.0, 1.0, 3.0, 0.4 + np.pi / 2]], stim), rtol=1e-10)
    assert not np.allclose(a, ref.bold_bases("elliptical", [[1.0, -2.0, 3.0, 1.0, 1.2]], stim))


def test_dog_without_surround_is_the_gaussian():
    stim = _stim2d()
    g = ref.predict("gaussian_2d", [[2.0, 1.0, 1.2]], [[1.5]], stim)
    d = ref.predict("dog", [[2.0, 1.0, 1.2, 6.0]], [[1.5, 0.0]], stim)
    assert np.allclose(d, g, rtol=1e-12)
    d2 = ref.predict("dog", [[2.0, 1.0, 1.2, 6.0]], [[1.5, 0.4]], stim)
    surround = ref.predict("gaussian_2d", [[2.0, 1.0, 6.0]], [[0.4]], stim)
    assert np.allclose(d2, g - surround, rtol=1e-10, atol=1e-10)


def test_css_with_unit_exponent_is_the_gaussian():
    stim = _stim2d()
    g = ref.predict("gaussian_2d", [[-1.0, 3.0, 2.0]], [[1.0]], stim)
    c = ref.predict("css", [[-1.0, 3.0, 2.0, 1.0]], [[1.0]], stim)
    assert np.allclose(c, g, rtol=1e-12)


def test_dn_reduced_form_equals_aqil_form_and_degenerates_to_gaussian():
    stim = _stim2d()
    x, y = stim.pixel_coordinates()
    u1 = ref.neural_drive(ref.gaussian_weights(x, y, 2.0, 1.0, 1.0), stim)[0]
    u2 = ref.neural_drive(ref.gaussian_weights(x, y, 2.0, 1.0, 5.0), stim)[0]
    a, b, c, d = 2.0, 0.7, 0.3, 1.6
    A, B, C = ref.dn_reduced_from_abcd(a, b, c, d)
    nb = ref.neural_bases("dn", [[2.0, 1.0, 1.0, 5.0, C]], stim)[:, 0]
    assert np.allclose(A * nb[0] + B * nb[1], ref.dn_abcd_prediction(u1, u2, a, b, c, d), rtol=1e-10, atol=1e-12)

    g = ref.predict("gaussian_2d", [[2.0, 1.0, 1.0]], [[A]], stim)
    dn0 = ref.predict("dn", [[2.0, 1.0, 1.0, 5.0, 0.0]], [[A, B]], stim)
    assert np.allclose(dn0, g, rtol=1e-12)


# --------------------------------------------------------------------------------------------------
# Data generation
# --------------------------------------------------------------------------------------------------

def test_noise_free_data_is_fitted_exactly_including_two_regressor_models():
    stim = _stim2d()
    for model, params in [("gaussian_2d", [2.0, 1.0, 1.2]), ("dog", [2.0, 1.0, 1.2, 5.0]),
                          ("dn", [2.0, 1.0, 1.2, 5.0, 0.5]), ("css", [2.0, 1.0, 1.2, 0.4]),
                          ("elliptical", [2.0, 1.0, 2.0, 1.0, 0.6])]:
        amps = sc.default_amplitudes(model)
        sim = ref.simulate(model, [params], [amps], stim, drift_scale=50.0, seed=1)
        assert np.allclose(sim.Y, sim.clean)
        beta, r2 = ref.best_linear_fit(model, params, sim.Y[:, 0], stim)
        assert np.allclose(beta, amps, rtol=1e-8), model
        assert r2 > 1 - 1e-10, model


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


# --------------------------------------------------------------------------------------------------
# Scenarios
# --------------------------------------------------------------------------------------------------

def test_on_and_off_grid_samples_respect_the_grid():
    rng = np.random.default_rng(0)
    for model in ref.MODELS:
        grid = sc.default_grid(model)
        pts = grid.points()
        on = sc.on_grid(grid, 20, rng)
        assert all(np.any(np.all(np.isclose(pts, p), axis=1)) for p in on), model
        off = sc.off_grid(grid, 20, rng)
        assert off.shape == (20, len(grid.names))
        if grid.valid is not None:
            assert grid.valid(off).all(), model
        assert not any(np.any(np.all(np.isclose(pts, p), axis=1)) for p in off), model


def test_gem_gaussian_grid_matches_gem_construction():
    """Same points as GEM: linspace xy square x linspace sigma, kept where x^2 + y^2 < radius^2."""
    grid = sc.gem_gaussian_grid(radius=13.5, n_xy=51)
    xx = np.linspace(-13.5, 13.5, 51)
    x_mesh, y_mesh = np.meshgrid(xx, xx)
    xy = np.column_stack((y_mesh.ravel(), x_mesh.ravel()))
    pts = np.array([[a, b, s] for a, b in xy for s in np.linspace(0.5, 5, 8)])
    pts = pts[pts[:, 0] ** 2 + pts[:, 1] ** 2 < 13.5 ** 2]
    mine = grid.points()
    assert len(mine) == len(pts)
    assert np.array_equal(np.unique(mine, axis=0), np.unique(pts, axis=0))


def test_hard_cases_evaluate():
    stim = _stim2d()
    s1 = sc.bar_stimulus_1d(n_points=41, n_frames=80)
    for model in ref.MODELS:
        for name, (params, amps) in sc.hard_cases(model).items():
            pred = ref.predict(model, params, np.repeat(amps, len(params), axis=0), s1 if model == "gaussian_1d" else stim)
            assert np.all(np.isfinite(pred)), (model, name)

"""The grid search without the (V, N) score matrix (gem.fitting.grid_search) against the dense computations it replaces:
the same winners and scores for one- and two-amplitude models (blocks narrower than the grid, degenerate signals, ties),
the scores at given (vertex, column) pairs, and the column fetch across signal batches. GPU.

    python -m pytest gem/tests/test_grid_search.py -q --basetemp=gem/tests/temp/pytest
"""
import numpy as np
import pytest

cp = pytest.importorskip("cupy")


@pytest.fixture(autouse=True)
def gpu(monkeypatch):
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception as exc:
        pytest.skip(f"no usable GPU: {exc}")
    from gem.fitting import grid_search
    from gem.utils.gem_gpu_manager import GemGpuManager as ggm
    if ggm.get_instance() is None:
        ggm(default_gpu_id=0)
    monkeypatch.setattr(grid_search, "BLOCK_BYTES", 8 * 37 * 50)     # blocks of 50 columns at V = 37: many blocks
    return grid_search


def _unit_columns(rng, T, N):
    S = rng.standard_normal((T, N))
    return S / np.linalg.norm(S, axis=0)


def test_one_amplitude_search_finds_the_dense_argmax(gpu):
    rng = np.random.default_rng(0)
    T, V, N = 40, 37, 1234
    Y, S = rng.standard_normal((T, V)), _unit_columns(rng, T, N)
    S[:, 100] = np.inf                                                # degenerate signal: must lose
    S[:, 700] = S[:, 300]                                             # a tie: the first column wins
    fetch, n = gpu.batch_fetcher([cp.asarray(S[:, :600]), cp.asarray(S[:, 600:])])
    win, best = gpu.one_amplitude_search(cp.asarray(Y), fetch, n)
    with np.errstate(invalid="ignore"):                               # the inf column
        e = Y.T @ S
    e[~np.isfinite(e) | np.isnan(e)] = -np.inf
    assert np.array_equal(cp.asnumpy(win), np.argmax(e, axis=1))
    np.testing.assert_allclose(cp.asnumpy(best), e.max(axis=1), rtol=1e-12)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_one_amplitude_search_lets_nan_and_inf_lose_and_keeps_the_first_of_a_tie(gpu, dtype):
    """The folding argmax kernel: NaN and +inf scores lose, a tie inside a block (and across blocks) keeps the first
    column, a block narrower than the kernel's 256 threads, and a vertex whose every score is degenerate keeps column
    0 with -inf, as folding, cp.argmax and the running comparison did."""
    rng = np.random.default_rng(1)
    T, V, N = 40, 37, 777
    Y, S = rng.standard_normal((T, V)), _unit_columns(rng, T, N)
    S[:, 10] = np.nan
    S[:, 11] = np.inf
    S[:, 301], S[:, 650] = S[:, 300], S[:, 300]                      # ties in one block and in a later one
    fetch, n = gpu.batch_fetcher([cp.asarray(S)])
    win, best = gpu.one_amplitude_search(cp.asarray(Y), fetch, n, dtype)
    with np.errstate(invalid="ignore"):
        e = Y.T.astype(dtype) @ S.astype(dtype)
    e[~np.isfinite(e) | np.isnan(e)] = -np.inf
    assert np.array_equal(cp.asnumpy(win), np.argmax(e, axis=1))
    np.testing.assert_allclose(cp.asnumpy(best), e.max(axis=1), rtol=1e-12 if dtype == np.float64 else 1e-5)
    fetch, n = gpu.batch_fetcher([cp.full((T, 120), np.inf)])        # every signal degenerate
    win, best = gpu.one_amplitude_search(cp.asarray(Y), fetch, n, dtype)
    assert not cp.asnumpy(win).any() and np.isneginf(cp.asnumpy(best)).all()


def test_two_amplitude_search_matches_the_reference_pair_search(gpu):
    """DoG-like structure: per position a basis of sigmas, grid points = (centre, surround) pairs at one position;
    reference: gem.core.two_amplitudes.grid_search on the dense projections."""
    from gem.core import two_amplitudes
    rng = np.random.default_rng(1)
    T, V, positions, sigmas = 40, 37, 30, 6
    S = _unit_columns(rng, T, positions * sigmas)
    pairs = [(p * sigmas + i, p * sigmas + j) for p in range(positions) for i in range(sigmas) for j in range(i + 1, sigmas)]
    c1, c2 = (np.array(c, dtype=np.int64) for c in zip(*pairs))
    r = np.sum(S[:, c1] * S[:, c2], axis=0)
    Y = rng.standard_normal((T, V))
    P = Y.T @ S
    want_win, want_best = two_amplitudes.grid_search(P, c1, c2, r, second_sign=-1, chunk=97, xp=np)
    fetch, _ = gpu.batch_fetcher([cp.asarray(S)])
    plan = gpu.PairPlan(c1, c2, cp.asarray(r), width=40)
    assert len(plan.blocks) > 1
    win, best = gpu.two_amplitude_search(cp.asarray(Y), fetch, plan, second_sign=-1, group=7)
    assert np.array_equal(cp.asnumpy(win), want_win)
    np.testing.assert_allclose(cp.asnumpy(best), want_best, rtol=1e-12)


def test_dots_are_the_dense_scores_at_the_requested_columns(gpu):
    rng = np.random.default_rng(2)
    T, V, N, n = 40, 37, 500, 9
    Y, S = rng.standard_normal((T, V)), _unit_columns(rng, T, N)
    columns = rng.integers(0, N, (V, n))
    columns[::5, 3] = -1
    fetch, _ = gpu.batch_fetcher([cp.asarray(S)])
    got = cp.asnumpy(gpu.dots(cp.asarray(Y), lambda c: [fetch(c), 2 * fetch(c)], columns, chunk=64))
    want = np.where(columns >= 0, (Y.T @ S)[np.arange(V)[:, None], np.clip(columns, 0, None)], 0.0)
    np.testing.assert_allclose(got[0], want, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(got[1], 2 * want, rtol=1e-12, atol=1e-12)


def test_batch_fetcher_slices_ranges_and_gathers_columns_across_batches(gpu):
    rng = np.random.default_rng(3)
    S = rng.standard_normal((5, 30))
    fetch, n = gpu.batch_fetcher([cp.asarray(S[:, :12]), cp.asarray(S[:, 12:])])
    assert n == 30
    for cols in (np.arange(8, 20), np.array([0, 13, 29, 13])):
        assert np.array_equal(cp.asnumpy(fetch(cols)), S[:, cols])


def test_staged_windows_on_the_gpu_are_the_host_windows(gpu):
    """PRFSpace.window_columns with xp=cupy (the staged search's candidates) gives exactly the host's columns, also for
    a cut grid and a window wider than an axis."""
    from gem.space.PRFSpace import PRFSpace
    xx = np.linspace(-4, 4, 9)
    xm, ym = np.meshgrid(xx, xx)
    sp = PRFSpace(np.column_stack((xm.ravel(), ym.ravel())),
                  PRFSpace.make_extra_dimensions(np.linspace(0.5, 2, 4), np.array([1., 2, 3]), np.array([-1., 0, 1])))
    sp.convert_spatial_to_multidim()
    sp.keep_points(np.arange(len(sp.multi_dim_points_cpu)) % 5 != 0)
    rng = np.random.default_rng(4)
    xy_rows, first = rng.integers(0, len(xx) ** 2, 30), rng.integers(0, 4, 30)
    for window in (1, 2, 5):
        host = sp.window_columns(xy_rows, first, window)
        assert np.array_equal(cp.asnumpy(sp.window_columns(xy_rows, first, window, xp=cp)), host), window


def test_pinned_gather_returns_the_host_rows(gpu):
    """The host stores' gather (several threads into a reusable pinned buffer): host[cols] as float64 (T, n), for both
    store dtypes, repeated and growing requests, in any column order -- and results kept on the GPU stay intact while
    the next request refills the buffer (two regressors' signals are requested back to back; without waiting for the
    asynchronous copy from pinned memory the first was overwritten)."""
    from gem.fitting.derivatives import _PinnedGather
    rng = np.random.default_rng(5)
    gather = _PinnedGather(threads=3)
    for dtype in (np.float64, np.float32):
        host = rng.standard_normal((200_000, 174)).astype(dtype)
        requests = [rng.integers(0, len(host), n) for n in (5, 60_000, 50, 60_000, 199_999)]
        results = [gather.columns(host, cols) for cols in requests]               # nothing read back in between
        for cols, got in zip(requests, results):
            assert got.dtype == cp.float64 and np.array_equal(cp.asnumpy(got), host[cols].T.astype(np.float64)), (dtype, len(cols))

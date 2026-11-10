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
    e = Y.T @ S
    e[~np.isfinite(e) | np.isnan(e)] = -np.inf
    assert np.array_equal(cp.asnumpy(win), np.argmax(e, axis=1))
    np.testing.assert_allclose(cp.asnumpy(best), e.max(axis=1), rtol=1e-12)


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

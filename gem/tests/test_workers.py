"""One worker per GPU over the inputs (gem.utils.workers) and the host stores they share (gem.utils.host_store).

CPU: the workers fill the store together and every one maps that copy, the share of a dead worker is filled by
another, the dtype falls back as memory allows; the inputs split without overlap; a worker takes its own GPU; the
shared directories of killed runs are removed and a worker ends with its parent. GPU: two
workers write the estimates of one process, with both host stores (staged signals, derivatives) shared; the inputs of
failed workers run in the parent.

    python -m pytest gem/tests/test_workers.py -q --basetemp=gem/tests/temp/pytest
"""
import glob
import os
import shutil
import time
from types import SimpleNamespace

import numpy as np
import pytest

from gem.utils import host_store as hs, workers

HERE = os.path.dirname(os.path.abspath(__file__))


def _rows(array, share, count):
    """A fill: rows share, share + count, ... of the expected array (np.arange over the shape)."""
    rows = np.arange(share, len(array), count)
    array[rows] = np.arange(array.size, dtype=float).reshape(array.shape)[rows]


def test_private_store_takes_the_first_dtype_that_fits(monkeypatch):
    monkeypatch.delenv(workers.ENV_SHARED, raising=False)
    monkeypatch.setattr(hs, "available_host_memory", lambda: 1000)       # 750 bytes for the store
    calls = []
    fill = lambda array, *share: calls.append(share) or _rows(array, *share)   # noqa: E731
    a = hs.host_store("s", (10, 9), (np.float64, np.float32), fill)             # 720 B in float64
    assert a.dtype == np.float64 and np.array_equal(a.ravel(), np.arange(90))
    b = hs.host_store("s", (10, 10), (np.float64, np.float32), fill)            # 800 B -> float32
    assert b.dtype == np.float32
    assert hs.host_store("s", (100, 10), (np.float64, np.float32), fill) is None
    assert calls == [(0, 1), (0, 1)]                                            # one process: one share


def _worker(k, n, shared, calls, dies=False):
    """A worker process: fills its share of the store (recording it in ``calls``) and exits 0 if what it maps is the
    whole expected array; ``dies``: exits in the middle of filling."""
    os.environ.update({workers.ENV_WORKER: f"{k}/{n}", workers.ENV_SHARED: str(shared)})

    def fill(array, share, count):
        open(os.path.join(calls, f"{share}_{os.getpid()}"), "w").close()
        if dies:
            os._exit(3)
        _rows(array, share, count)
    a = hs.host_store("s", (60, 7), (np.float64,), fill)
    os._exit(0 if isinstance(a, np.memmap) and not a.flags.writeable and np.array_equal(a.ravel(), np.arange(420)) else 1)


def _start(*args, **kwargs):
    import multiprocessing
    # spawn, not fork: the test process runs threads, and a forked child can inherit a lock one of them holds
    p = multiprocessing.get_context("spawn").Process(target=_worker, args=args, kwargs=kwargs)
    p.start()
    return p


def _shares(calls):
    return sorted(int(name.split("_")[0]) for name in os.listdir(calls))


def test_shared_store_is_filled_by_the_workers_together(tmp_path):
    (tmp_path / "calls").mkdir()
    (tmp_path / "shm").mkdir()
    procs = [_start(k, 3, tmp_path / "shm", str(tmp_path / "calls")) for k in range(3)]
    for p in procs:
        p.join(60)
    assert [p.exitcode for p in procs] == [0, 0, 0]
    assert _shares(tmp_path / "calls") == [0, 1, 2]                            # each worker its own share, once
    assert sorted(os.listdir(tmp_path / "shm")) == ["s.done0", "s.done1", "s.done2", "s.lock", "s.npy"]


def test_the_share_of_a_dead_worker_is_filled_by_another(tmp_path):
    """Worker 1 dies while filling: the others see it dead (from the process ids the parent writes) and one of them
    fills its share again; none waits for ever."""
    import json
    (tmp_path / "calls").mkdir()
    (tmp_path / "shm").mkdir()
    dead = _start(1, 3, tmp_path / "shm", str(tmp_path / "calls"), dies=True)
    dead.join(60)
    procs = [_start(k, 3, tmp_path / "shm", str(tmp_path / "calls")) for k in (0, 2)]
    (tmp_path / "shm" / workers.PIDS).write_text(json.dumps([procs[0].pid, dead.pid, procs[1].pid]))
    for p in procs:
        p.join(60)
    assert dead.exitcode == 3 and [p.exitcode for p in procs] == [0, 0]
    assert _shares(tmp_path / "calls") == [0, 1, 1, 2]                         # share 1: the dead one's try, then another's


def test_shared_store_that_does_not_fit_is_none_for_everyone(monkeypatch, tmp_path):
    monkeypatch.setenv(workers.ENV_SHARED, str(tmp_path))
    monkeypatch.setattr(hs, "available_host_memory", lambda: 100)
    calls = []
    fill = lambda array, *share: calls.append(share)                           # noqa: E731
    for k in range(2):
        monkeypatch.setenv(workers.ENV_WORKER, f"{k}/2")
        assert hs.host_store("s", (10, 10), (np.float64, np.float32), fill) is None
        monkeypatch.setattr(hs, "available_host_memory", lambda: 1 << 30)    # a later worker sees the decision, not memory
    assert not calls


def test_store_that_fits_one_process_but_not_shared_memory_leaves_the_inputs_to_the_parent(monkeypatch, tmp_path):
    monkeypatch.setenv(workers.ENV_SHARED, str(tmp_path))
    monkeypatch.setattr(hs, "available_host_memory", lambda: 1 << 30)
    monkeypatch.setattr(hs.shutil, "disk_usage", lambda path: SimpleNamespace(free=100))   # a full /dev/shm
    calls = []
    fill = lambda array, *share: calls.append(share)                           # noqa: E731
    for k in range(2):
        monkeypatch.setenv(workers.ENV_WORKER, f"{k}/2")
        with pytest.raises(SystemExit) as leave:
            hs.host_store("s", (10, 10), (np.float64, np.float32), fill)
        assert leave.value.code == workers.SINGLE
        monkeypatch.setattr(hs, "available_host_memory", lambda: 100)          # a later worker sees the decision
    assert not calls


def test_worker_alive_reads_the_process_state(monkeypatch, tmp_path):
    import json
    import subprocess
    monkeypatch.setenv(workers.ENV_SHARED, str(tmp_path))
    assert workers.alive(0)                                                    # no process ids yet: assumed alive
    zombie = subprocess.Popen(["true"])
    time.sleep(0.5)                                                            # exited, not collected yet
    (tmp_path / workers.PIDS).write_text(json.dumps([os.getpid(), zombie.pid]))
    assert workers.alive(0) and not workers.alive(1)
    zombie.wait()
    assert not workers.alive(1)                                                # collected: no such process


def test_stale_shared_directories_are_removed(tmp_path):
    import json
    import subprocess
    ended = subprocess.Popen(["true"])
    ended.wait()
    for name, pids in (("gem-killed", [ended.pid]), ("gem-running", [ended.pid, os.getpid()]), ("gem-starting", None)):
        (tmp_path / name).mkdir()
        if pids:
            (tmp_path / name / workers.PIDS).write_text(json.dumps(pids))
    workers.remove_stale(str(tmp_path))
    assert sorted(os.listdir(tmp_path)) == ["gem-running", "gem-starting"]


def test_a_worker_ends_with_its_parent(tmp_path):
    """A parent killed outright (kill -9) takes its worker with it."""
    import signal
    import subprocess
    import sys
    child = ("import os, sys, time; from gem.utils import workers; workers.die_with_parent(os.getppid()); "
             f"open({str(tmp_path / 'pid')!r}, 'w').write(str(os.getpid())); time.sleep(120)")
    parent = subprocess.Popen([sys.executable, "-c", f"import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', {child!r}]); time.sleep(120)"],
                              env=dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(HERE))))
    for _ in range(600):
        if (tmp_path / "pid").exists() and (tmp_path / "pid").read_text():
            break
        time.sleep(0.1)
    pid = int((tmp_path / "pid").read_text())
    assert workers._running(pid)
    parent.send_signal(signal.SIGKILL)
    parent.wait()
    for _ in range(100):
        if not workers._running(pid):
            break
        time.sleep(0.1)
    assert not workers._running(pid)


def test_workers_share_the_inputs_without_overlap(monkeypatch, tmp_path):
    inputs = [f"in{i}" for i in range(7)]
    (tmp_path / workers.INPUTS).write_text('["' + '", "'.join(inputs[1:]) + '"]')   # in0: its result exists
    monkeypatch.setenv(workers.ENV_SHARED, str(tmp_path))
    items = [(name, f"out{i}") for i, name in enumerate(inputs)]
    shares = []
    for k in range(3):
        monkeypatch.setenv(workers.ENV_WORKER, f"{k}/3")
        shares.append(workers.share(items, key=lambda item: item[0]))
        assert workers.suffix() == f"_worker{k}"
    assert sorted(sum(shares, [])) == items[1:] and [len(s) for s in shares] == [2, 2, 2]


def test_worker_count(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    cfg = lambda value: SimpleNamespace(gpu={"default_gpu": "2"} if value is None else {"@workers": value})
    assert workers.count(cfg(None), 10) == 2           # auto: one per configured GPU
    assert workers.count(cfg("auto"), 1) == 1          # at most one per input
    assert workers.count(cfg("1"), 10) == 1
    assert workers.count(cfg("3"), 10) == 3            # more than GPUs: they take turns on them


def test_a_worker_takes_its_own_gpu(monkeypatch):
    from gem.init_setup import manage_gpus

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", ""))   # restored afterwards
    cfg = SimpleNamespace(gpu={"default_gpu": "1", "additional_available_gpus": {"gpu": ["3", "0"]}})
    monkeypatch.delenv(workers.ENV_WORKER, raising=False)
    manage_gpus(cfg, 4)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1,0,3"
    for k, gpu in enumerate(["1", "0", "3", "1"]):
        monkeypatch.setenv(workers.ENV_WORKER, f"{k}/4")
        manage_gpus(cfg, 4)
        assert os.environ["CUDA_VISIBLE_DEVICES"] == gpu


@pytest.mark.parametrize("code", [1, workers.SINGLE])
def test_inputs_left_by_failed_workers_run_in_the_parent(monkeypatch, code):
    """Workers that exit with an error, or leave their inputs to one process (here: stand-ins that fit nothing), leave
    their inputs to the parent, which fits them over all its GPUs and records the workers' exit codes."""
    cupy = pytest.importorskip("cupy")
    try:
        cupy.cuda.runtime.getDeviceCount()
    except Exception as exc:
        pytest.skip(f"no usable GPU: {exc}")
    import gem
    from sim import fixtures

    calls = []
    monkeypatch.setattr(workers, "run_workers", lambda config, n, inputs: calls.append(list(inputs)) or [code] * n)
    out = os.path.join(HERE, "temp", f"workers_failed_{code}")
    shutil.rmtree(out, ignore_errors=True)
    fixtures.main([out, "--model", "gaussian_2d", "--suite", "quick", "--seed", "3", "--gpus",
                   os.environ.get("GEM_SIM_GPUS", "0"), "--workers", "2"])
    gem.run(config_filepath=os.path.join(out, "config.xml"))
    results = glob.glob(os.path.join(out, "results", "*_estimates.h5"))
    assert len(calls) == 1 and len(calls[0]) >= 2 and len(results) == len(calls[0])
    report = open(glob.glob(os.path.join(out, "results", "gem_run_report_*.txt"))[0]).read()
    assert f"Workers:   2, exit codes [{code}, {code}]" in report and f"completed    : {len(results)}" in report
    assert ("they left every input to this process" in report) == (code == workers.SINGLE)


def test_two_workers_write_the_estimates_of_one_process():
    """The same inputs in one process (on the first GPU of GEM_SIM_GPUS) and over two workers (on its GPUs, both on one
    if it names one). Every input is fitted alone on one GPU in either, so the estimates are asserted identical. Elliptical
    with the staged search and derivatives="host": both host stores, filled by the workers together."""
    cupy = pytest.importorskip("cupy")
    try:
        cupy.cuda.runtime.getDeviceCount()
    except Exception as exc:
        pytest.skip(f"no usable GPU: {exc}")
    import gem
    from sim import fixtures
    from sim.evaluate import read_estimates

    shm_before, gpus = set(glob.glob("/dev/shm/gem-*")), os.environ.get("GEM_SIM_GPUS", "0")
    runs = {}
    for count in ("1", "2"):
        out = os.path.join(HERE, "temp", f"workers_{count}")
        shutil.rmtree(out, ignore_errors=True)
        # one process on the first GPU: spread over several, its GEMMs would take other shapes and round differently
        fixtures.main([out, "--model", "elliptical_gaussian", "--suite", "quick", "--seed", "3", "--staged", "2",
                       "--derivatives", "host", "--gpus", gpus if count == "2" else gpus.split(",")[0], "--workers", count])
        gem.run(config_filepath=os.path.join(out, "config.xml"))
        runs[count] = {os.path.basename(f): read_estimates(f) for f in sorted(glob.glob(os.path.join(out, "results", "*_estimates.h5")))}
        if count == "2":
            reports = sorted(os.path.basename(p) for p in glob.glob(os.path.join(out, "results", "gem_run_report_*.txt")))
            assert [r[-12:] for r in reports if "worker" in r] == ["_worker0.txt", "_worker1.txt"], reports
            parent = open(os.path.join(out, "results", next(r for r in reports if "worker" not in r))).read()
            assert "Workers:   2, exit codes [0, 0]" in parent
    assert len(runs["1"]) >= 2 and runs["1"].keys() == runs["2"].keys()
    for name, one in runs["1"].items():
        for key in sorted(set(one) - {"_duration_sec"}):
            a, b = np.asarray(one[key]), np.asarray(runs["2"][name][key])
            assert np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"), (name, key)
    # the shared stores are gone with the workers (none new; one left by an earlier test's killed run is removed)
    assert set(glob.glob("/dev/shm/gem-*")) <= shm_before

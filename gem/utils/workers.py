"""One worker process per GPU: a run with several GPUs and inputs splits the inputs, not the GPUs' work on one input.

Each worker is a plain ``gem.run`` of the same config with ``GEM_WORKER=k/n`` in its environment: it takes the k-th of
the configured GPUs (gem.init_setup.manage_gpus) and every n-th of the inputs the parent found still to do, so the GPUs
never wait for each other and nothing crosses between them. On coimbra24 (2026-11-10) one input kept one GPU busy
while a second, given half of each grid search, mostly waited for copies. ``GEM_SHARED_DIR`` names a directory in
shared memory where the workers keep one copy of each host store between them (gem.utils.host_store) and where the
parent leaves the list of inputs; the parent removes it when the workers end, or the next run does if the parent was
killed, and workers end with their parent.
"""
import ctypes
import glob
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading

from gem.utils.cpu_budget import BLAS_THREAD_VARIABLES

ENV_WORKER, ENV_SHARED, INPUTS, PIDS = "GEM_WORKER", "GEM_SHARED_DIR", "inputs.json", "pids.json"
SINGLE = 75     # exit code of a worker that leaves its inputs to the parent, as they need one process (leave_to_parent)


def worker():
    """(index, count) of this process if it is a worker, else None."""
    value = os.environ.get(ENV_WORKER)
    if not value:
        return None
    index, count = value.split("/")
    return int(index), int(count)


def suffix():
    """File-name suffix that keeps the workers' reports and debug files apart ("" outside a worker)."""
    w = worker()
    return f"_worker{w[0]}" if w else ""


def count(cfg, inputs):
    """How many workers to run for ``inputs`` inputs: config gpu/@workers, "auto" (default) one per configured GPU (as
    set by manage_gpus), at most one per input."""
    setting = str((cfg.gpu or {}).get("@workers", "auto")).lower()
    gpus = len(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(","))
    return max(1, min(gpus if setting == "auto" else int(setting), inputs))


def share(items, key, group=None):
    """This worker's share of ``items``: every n-th of the inputs the parent handed out, by ``key(item)``. With
    ``group(item)`` -- the items of a group share one fit -- the index-th of n equal pieces of the inputs in group
    order, so that few groups are fitted by more than one worker."""
    index, n = worker()
    with open(os.path.join(os.environ[ENV_SHARED], INPUTS)) as f:
        handed_out = json.load(f)
    if group is None:
        mine = set(handed_out[index::n])
        return [item for item in items if key(item) in mine]
    handed_out = set(handed_out)
    items = sorted((item for item in items if key(item) in handed_out), key=group)
    return items[index * len(items) // n:(index + 1) * len(items) // n]


def _running(pid):
    """Whether process ``pid`` runs: one that has exited is a zombie until its parent collects it, so its state is
    read, not just whether its id exists."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] not in ("Z", "X")
    except OSError:
        return False


def _pids(shared):
    with open(os.path.join(shared, PIDS)) as f:
        return json.load(f)


def alive(k):
    """Whether worker ``k`` still runs (True until the parent has written the workers' process ids)."""
    try:
        return _running(_pids(os.environ[ENV_SHARED])[k])
    except (OSError, ValueError):
        return True


def leave_to_parent(reason):
    """End this worker with exit code SINGLE: its inputs run in the parent, in one process (gem.utils.host_store)."""
    print(f"Leaving the inputs to one process: {reason}", flush=True)
    sys.exit(SINGLE)


def remove_stale(root="/dev/shm"):
    """Remove the shared directories of earlier runs whose workers have all ended: a parent killed outright (kill -9,
    the out-of-memory killer) leaves its directory, with stores of up to 123 GB (DN), in shared memory until reboot.
    A directory without process ids yet (a parent just starting) is kept."""
    for shared in glob.glob(os.path.join(root, "gem-*")):
        try:
            pids = _pids(shared)
        except (OSError, ValueError):
            continue
        if not any(_running(pid) for pid in pids):
            shutil.rmtree(shared, ignore_errors=True)


def die_with_parent(parent):
    """Have the kernel end this worker when the parent ends (Linux), so that a killed parent leaves no workers
    running on the GPUs; exit at once if it has ended already."""
    try:
        ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGTERM)            # PR_SET_PDEATHSIG
    except (OSError, AttributeError):
        pass
    if os.getppid() != parent:
        sys.exit(1)


def _forward(pipe, prefix):
    for line in pipe:
        sys.stdout.write(prefix + line)
        sys.stdout.flush()


def run_workers(config_filepath, n, inputs):
    """Run ``n`` workers on ``config_filepath`` over ``inputs`` (their input file paths), their output forwarded to
    this process's stdout line by line with a [w<k>] prefix; wait for all and remove the shared directory (also on an
    interrupt). Returns their exit codes."""
    root = "/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()
    remove_stale(root)
    shared = tempfile.mkdtemp(prefix="gem-", dir=root)
    with open(os.path.join(shared, INPUTS), "w") as f:
        json.dump([str(i) for i in inputs], f)
    # the worker imports this gem, whatever its working directory and path
    package = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    # this process's thread pool sizes (gem.utils.cpu_budget), shared by the workers
    pools = {v: str(max(1, int(os.environ[v]) // n)) for v in BLAS_THREAD_VARIABLES + ("NUMBA_NUM_THREADS",)
             if os.environ.get(v, "").isdigit()}
    procs, threads = [], []
    try:
        for k in range(n):
            env = dict(os.environ, **pools, **{ENV_WORKER: f"{k}/{n}", ENV_SHARED: shared,
                                               "PYTHONPATH": os.pathsep.join(filter(None, [package, os.environ.get("PYTHONPATH")]))})
            code = (f"from gem.utils import workers; workers.die_with_parent({os.getpid()}); "
                    f"import gem; gem.run(config_filepath={config_filepath!r})")
            p = subprocess.Popen([sys.executable, "-u", "-c", code],
                                 env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            procs.append(p)
            threads.append(threading.Thread(target=_forward, args=(p.stdout, f"[w{k}] "), daemon=True))
            threads[-1].start()
        with open(os.path.join(shared, PIDS + ".part"), "w") as f:
            json.dump([p.pid for p in procs], f)
        os.rename(os.path.join(shared, PIDS + ".part"), os.path.join(shared, PIDS))
        codes = [p.wait() for p in procs]
        for t in threads:
            t.join()
        return codes
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
        shutil.rmtree(shared, ignore_errors=True)

"""Large host arrays built once per run: private to the process, or one copy shared by all workers (gem.utils.workers).

A worker maps the shared copy from GEM_SHARED_DIR (a directory in /dev/shm), so n workers hold one copy instead of n
(coimbra24: elliptical's signals 63 GB, DN's 134 GB in float32, CSS's derivatives 47 GB, on 252 GB of memory), and the
workers fill it together, each its share of the chunks on its own GPU (coimbra24 elliptical, 2026-11-10: one worker
filling while the other waited took 266 s, one process on both GPUs 185 s).
"""
import contextlib
import fcntl
import os
import shutil
import time

import numpy as np

from gem.utils import workers

# Of the memory available when a store is built, the share it may take; the rest is left to the fit and to other runs.
MEMORY_SHARE = 0.75


def available_host_memory():
    """Bytes of host memory available to a new allocation (Linux MemAvailable: free plus reclaimable cache)."""
    try:
        with open("/proc/meminfo") as f:
            return next(int(line.split()[1]) * 1024 for line in f if line.startswith("MemAvailable:"))
    except (OSError, StopIteration):
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES")


def _fitting_dtype(shape, dtypes, budget):
    return next((d for d in dtypes if np.prod(shape, dtype=float) * np.dtype(d).itemsize <= budget), None)


@contextlib.contextmanager
def _locked(path):
    with open(path + ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def host_store(name, shape, dtypes, fill, together=True):
    """An array of ``shape`` in the first of ``dtypes`` that fits, filled by ``fill(array, share, count)`` (its
    ``share``-th of ``count`` equal shares); None if none fits.

    Outside a worker it is private memory, taking at most MEMORY_SHARE of the available memory, filled in one share. In
    a worker it is the file ``name`` in GEM_SHARED_DIR, mapped read-only: the first worker there chooses the dtype (by
    the available memory and the free space there) and creates it, every worker fills its own share and marks it done,
    and the last one puts it in place. A share whose worker has died (or died before it got there) is filled by one of
    the others, so none waits for ever. If it fits in one process's memory but not there (coimbra24 DN, 2026-11-10:
    123 GB in float32, /dev/shm 135 GB), every worker leaves its inputs to the parent, which runs them in one process:
    without the store a worker would synthesize the signals for every batch, hours per input.

    ``together`` False: the workers are at different signals (inputs with different stimuli), so none could wait for
    the others' shares. Each then keeps its own in private memory, taking at most its part of MEMORY_SHARE."""
    shared = os.environ.get(workers.ENV_SHARED)
    if not shared or not together:
        memory = MEMORY_SHARE * available_host_memory()
        dtype = _fitting_dtype(shape, dtypes, memory / (workers.worker() or (0, 1))[1])
        if dtype is None:
            if shared and _fitting_dtype(shape, dtypes, memory) is not None:
                workers.leave_to_parent(f"{name} fits in this host's memory once, not once per worker")
            return None
        array = np.empty(shape, dtype=dtype)
        fill(array, 0, 1)
        return array
    path, (own, count) = os.path.join(shared, name), workers.worker()
    part, done = path + ".part.npy", lambda share: f"{path}.done{share}"
    with _locked(path):
        if not any(os.path.exists(path + end) for end in (".npy", ".none", ".single", ".part.npy")):
            memory = MEMORY_SHARE * available_host_memory()
            dtype = _fitting_dtype(shape, dtypes, min(memory, shutil.disk_usage(shared).free))
            if dtype is not None:
                np.lib.format.open_memmap(part, mode="w+", dtype=dtype, shape=shape).flush()   # (tmpfs: no pages yet)
            else:
                # ".single": one process would keep it in its own memory, which the size of /dev/shm does not limit
                open(path + (".none" if _fitting_dtype(shape, dtypes, memory) is None else ".single"), "w").close()
    if os.path.exists(path + ".single"):
        workers.leave_to_parent(f"{name} ({np.prod(shape, dtype=float) * np.dtype(dtypes[-1]).itemsize / 1e9:.1f} GB in "
                                f"{np.dtype(dtypes[-1]).name}) does not fit in {shared} "
                                f"({shutil.disk_usage(shared).free / 1e9:.1f} GB free) but in one process's memory")
    if os.path.exists(path + ".none"):
        return None
    mine = [own]
    while not os.path.exists(path + ".npy"):
        for share in mine:
            array = np.load(part, mmap_mode="r+")
            fill(array, share, count)
            array.flush()
            del array
            open(done(share), "w").close()
        with _locked(path):
            left = [s for s in range(count) if not os.path.exists(done(s))]
            if not left and os.path.exists(part):
                os.rename(part, path + ".npy")
            # the shares of dead workers, each taken by one of the living (a claim file per share)
            mine = [s for s in left if not workers.alive(s) and not os.path.exists(f"{path}.claim{s}")]
            for s in mine:
                open(f"{path}.claim{s}", "w").close()
        if not mine and not os.path.exists(path + ".npy"):
            time.sleep(1)
    return np.load(path + ".npy", mmap_mode="r")

"""Array-namespace helper: NumPy or CuPy, chosen from the arguments."""
import numpy as np


def array_namespace(*arrays):
    """Return ``cupy`` if any argument is a CuPy array, else ``numpy``.

    CuPy is imported only when it is already loaded, so pure-NumPy callers never touch it.
    """
    import sys

    cp = sys.modules.get("cupy")
    if cp is not None:
        for a in arrays:
            if isinstance(a, cp.ndarray):
                return cp
    return np

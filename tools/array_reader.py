import h5py, pickle, io, numpy as np, pandas as pd, sys

sys.stdout.reconfigure(encoding="utf-8")
import numpy.core.multiarray as ma

IZ = {
    ("numpy.core.multiarray", "_reconstruct"): ma._reconstruct,
    ("numpy._core.multiarray", "_reconstruct"): ma._reconstruct,
    ("numpy", "ndarray"): np.ndarray,
    ("numpy", "dtype"): np.dtype,
    ("numpy.core.multiarray", "scalar"): ma.scalar,
    ("numpy._core.multiarray", "scalar"): ma.scalar,
}


class U(pickle.Unpickler):
    def find_class(s, m, n):
        if (m, n) in IZ:
            return IZ[m, n]
        raise pickle.UnpicklingError("not allowed: %s.%s" % (m, n))

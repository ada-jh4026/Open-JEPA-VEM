"""Load original experiment dictionaries without enabling unrestricted pickle."""
import numpy as np
import torch


def read_checkpoint(path, device):
    core_ma = getattr(getattr(np, "_core", None), "multiarray", None)
    reconstruct = getattr(core_ma, "_reconstruct", None) or np.core.multiarray._reconstruct
    allowed = [
        np.ndarray,
        np.dtype,
        reconstruct,
        (reconstruct, "numpy._core.multiarray._reconstruct"),
        (reconstruct, "numpy.core.multiarray._reconstruct"),
        type(np.dtype("float32")),
        type(np.dtype("float64")),
    ]
    with torch.serialization.safe_globals(allowed):
        return torch.load(path, map_location=device, weights_only=True)

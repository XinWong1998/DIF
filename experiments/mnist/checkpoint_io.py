"""Read tensor checkpoints and the NumPy scalar metrics in older training histories."""

import numpy as np
import torch


def load_checkpoint_file(path, map_location):
    if int(np.__version__.split(".")[0]) >= 2:
        from numpy._core.multiarray import scalar
    else:
        from numpy.core.multiarray import scalar
    # The class names in historical checkpoints use the NumPy 1.x namespace.
    if scalar.__module__.startswith("numpy._core"):
        scalar = (scalar, "numpy.core.multiarray.scalar")
    with torch.serialization.safe_globals(
        [scalar, np.dtype, type(np.dtype("float32")), type(np.dtype("float64"))]
    ):
        return torch.load(path, map_location=map_location, weights_only=True)

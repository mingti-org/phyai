"""Planning-prefix validation shared by native ObjectNav turn comparisons."""

import numpy as np


def planning_prefix(trajectory):
    # This is the actual request's already reconstructed planning prefix.
    trajectory = np.asarray(trajectory, dtype=np.float32)
    if (trajectory.ndim != 2 or trajectory.shape[1] != 4
            or len(trajectory) == 0 or not np.isfinite(trajectory).all()):
        raise ValueError("ObjectNav turn comparison requires a finite planning prefix [N,4]")
    return trajectory

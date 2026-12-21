"""Synthetic, symmetric KB4 rig for tests and the portable Gazebo demo.

These rounded design values are not measurements from a physical device.
All translations are in metres. T maps cam_0 coordinates to the current camera.
"""

import numpy as np
from scipy.spatial.transform import Rotation


def demo_cameras():
    cameras = []
    for angles, center in [
        ((0, 0, 0), (0, 0, 0)),
        ((0, 0, 0), (0.1, 0, 0)),
        ((18, -45, -38), (0.14, 0.01, -0.02)),
        ((18, 45, 38), (-0.04, 0.01, -0.02)),
    ]:
        T = np.eye(4)
        T[:3, :3] = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
        T[:3, 3] = -T[:3, :3] @ center
        cameras.append(
            {
                "size": [1600, 1200],
                "kb": [505.0, 505.0, 800.0, 600.0, 0.08, -0.02, 0.005, -0.0005],
                "T": T.tolist(),
            }
        )
    return cameras

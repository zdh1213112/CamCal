"""KB4 camera geometry. Adapted from ego-apriltag, see licenses/ego-apriltag.txt."""

import numpy as np

from camcal.geometry import Camera, look_at

__all__ = ["STREAMS", "Camera", "load_cameras", "look_at", "object_points"]

STREAMS = {
    "cam_0": "left",
    "cam_1": "right",
    "cam_2": "right_side",
    "cam_3": "left_side",
}


def load_cameras(calibration):
    cameras = {}
    for row in calibration["cameras"]:
        if row["distortion_model"] != "KB":
            raise ValueError("Expected a KB fisheye calibration for all four cameras")
        intrinsic = row["intrinsics"]
        K = np.array(
            [
                [intrinsic["fx"], 0, intrinsic["cx"]],
                [0, intrinsic["fy"], intrinsic["cy"]],
                [0, 0, 1.0],
            ]
        )
        camera = Camera(
            row["id"],
            K,
            np.array([row["distortion"][f"k{i}"] for i in range(1, 5)]),
            np.array(row["extrinsics"]["rotation"], dtype=float),
            np.array(row["extrinsics"]["translation"], dtype=float) * 1e-3,
            row["image_width"],
            row["image_height"],
        )
        if not np.allclose(camera.R.T @ camera.R, np.eye(3), atol=1e-5):
            raise ValueError(f"Invalid camera rotation: {camera.id}")
        cameras[camera.id] = camera
    missing = STREAMS.keys() - cameras.keys()
    if missing:
        raise ValueError(f"Calibration lacks required cameras: {', '.join(sorted(missing))}")
    if not np.allclose(cameras["cam_0"].R, np.eye(3)) or np.linalg.norm(cameras["cam_0"].t) > 1e-6:
        raise ValueError("cam_0 must be the reference camera")
    return cameras


def object_points(size):
    # The binding's corner order is left-bottom, right-bottom, right-top, left-top.
    return np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]], dtype=float) * size / 2

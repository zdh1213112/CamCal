"""Visibility study only. Mechanical design coordinates never enter the estimator."""

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from ego_calibration import BOARDS
from ego_calibration.capture import layout
from ego_calibration.demo import demo_cameras
from ego_calibration.solve import project


def simulate(data, angle=65, distance=470, frames=1):
    g = data["grid"]
    coords = np.array([p for i, b, p in layout(g, 5)]) * 1000 - [200, 200, 0]
    tags = np.arange(180)
    board = tags // 36
    world = coords.copy()
    for i, (ax, sign) in enumerate([(0, 0), (0, -1), (0, 1), (1, -1), (1, 1)]):
        R = Rotation.from_euler("xy"[1 - ax], angle * sign * (1 - 2 * ax), degrees=True).as_matrix()
        edge = np.eye(3)[ax] * 260 * sign
        world[board == i] = (coords[board == i] + edge) @ R.T + edge + np.eye(3)[ax] * sign * 10
    hits = []
    stats = []
    rng = np.random.default_rng(39)
    for f in range(frames):
        obj = world.copy()
        if f:
            for b in range(1, 5):
                mask = board == b
                center = obj[mask].mean((0, 1))
                obj[mask] = (
                    (obj[mask] - center) @ Rotation.from_rotvec(rng.normal(0, 0.035, 3)).as_matrix()
                    + center
                    + rng.normal(0, 5, 3)
                )
            obj = obj @ Rotation.from_rotvec(rng.uniform(-0.16, 0.16, 3)).as_matrix() + rng.uniform(
                -50, 50, 3
            )
        obj = (obj + [50, 0, distance]) / 1000
        for c, cam in enumerate(data["factory"]):
            T = np.array(cam["T"])
            p = obj.reshape(-1, 3) @ T[:3, :3].T + T[:3, 3]
            q = project(np.tile(cam["kb"], (len(p), 1)), p).reshape(-1, 4, 2)
            valid = ((q > 12) & (q < np.array(cam["size"]) - 12)).all((1, 2)) & (
                p[:, 2].reshape(-1, 4) > 0
            ).all(1)
            valid &= np.linalg.norm(q - np.roll(q, 1, axis=1), axis=2).min(1) > 22
            for i in tags[valid]:
                hits.append([f, c, int(i), (q[i] + rng.normal(0, 0.1, (4, 2))).tolist()])
            if not f:
                stats.append(
                    [
                        *np.bincount(board[valid], minlength=5).tolist(),
                        round(
                            cv2.contourArea(cv2.convexHull(q[valid].astype("f").reshape(-1, 2)))
                            / np.prod(cam["size"]),
                            3,
                        ),
                    ]
                )
    return dict(data, boards=5, hits=hits, source="simulated", frames=[]), stats


def demo_board():
    return {
        "factory": demo_cameras(),
        "grid": yaml.safe_load((BOARDS / "aprilgrid.yaml").read_text()),
        "device": {},
    }


if __name__ == "__main__":
    data = demo_board()
    for angle in (55, 60, 65, 70, 75):
        for dist in (400, 470, 540):
            print(angle, dist, simulate(data, angle, dist)[1])

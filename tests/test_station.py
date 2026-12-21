import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ego_calibration.camera import Camera
from ego_calibration.capture import layout
from ego_calibration.evaluate import evaluate, parameters
from ego_calibration.solve import solve
from tests.test_calibration import synthetic


class Station(unittest.TestCase):
    def test_station(self):
        data, truth = synthetic(1)
        data["boards"] = 5
        data["hits"] = []
        K = np.array([[505.0, 0, 800], [0, 507, 600], [0, 0, 1]])
        cam = Camera("", K, np.array([0.08, -0.02, 0.005, -0.0005]), np.eye(3), np.zeros(3))
        B = []
        for ax, deg in [("y", 0), ("y", 53), ("y", -53), ("x", 53), ("x", -53)]:
            R = Rotation.from_euler(ax, deg, degrees=True).as_matrix()
            T = np.eye(4)
            T[:3, :3] = R
            T[:3, 3] = [0.2, 0.2, -0.51] + R @ [-0.2, -0.2, 0.51]
            B.append(T.tolist())
        for i, b, p in layout(data["grid"], 5):
            T = np.array(B[b])
            world = p @ T[:3, :3].T + T[:3, 3] + [-0.2, -0.2, 0.51]
            for c, C in enumerate(truth):
                q = cam.project(world @ C[:3, :3].T + C[:3, 3])
                if np.all((q > 0) & (q < [1600, 1200])):
                    data["hits"].append([0, c, i, q.tolist()])
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "result"
            report = solve(data, out, {"grid": data["grid"], "T_board0_from_board_m": B}, True)
            self.assertIsNone(report["candidate"])
            for row in report["training"].values():
                self.assertLess(row["rms_px"], 0.05)

    def test_chain(self):
        data, truth = synthetic(1)
        chain = {}
        order = [3, 0, 1, 2]
        for j, i in enumerate(order):
            chain[f"cam{j}"] = {
                "camera_model": "pinhole",
                "distortion_model": "equidistant",
                "intrinsics": [505, 507, 800, 600],
                "distortion_coeffs": [0.08, -0.02, 0.005, -0.0005],
                "T_cn_cnm1": (truth[i] @ np.linalg.inv(truth[order[j - 1]])).tolist(),
                "rostopic": f"/cam{i}/image_raw",
                "resolution": [1600, 1200],
            }
        _, A = parameters(chain, data)
        np.testing.assert_allclose(A, truth, atol=1e-10)
        stats, _ = evaluate(data, chain, None)
        self.assertLess(stats["candidate"]["2"]["rms_px"], 0.2)

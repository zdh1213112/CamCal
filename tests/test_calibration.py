import json
import os
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from ego_calibration import BOARDS
from ego_calibration.capture import create_detector, layout, targets
from ego_calibration.solve import Camera, load_cameras, solve


def synthetic(n):
    rng = np.random.default_rng(7)
    grid = yaml.safe_load((BOARDS / "aprilgrid.yaml").read_text())
    K = np.array([[505.0, 0, 800], [0, 507, 600], [0, 0, 1]])
    D = np.array([0.08, -0.02, 0.005, -0.0005])
    cam = Camera("", K, D, np.eye(3), np.zeros(3))
    truth = []
    factory = []
    for i in range(4):
        T = np.eye(4)
        T[:3, :3] = Rotation.from_euler("y", [0, 0, -35, 35][i], degrees=True).as_matrix()
        T[:3, 3] = -T[:3, 0] * [0, 0.10, 0.136, -0.035][i]
        truth.append(T)
        prior = T.copy()
        if i:
            prior[:3, 3] += rng.normal(0, 0.001, 3)
        factory.append(
            {"size": [1600, 1200], "kb": [509.0, 504.0, 801.0, 598.0, *D], "T": prior.tolist()}
        )
    hits = []
    for f in range(20):
        R = Rotation.from_euler("xyz", rng.uniform(-0.55, 0.55, 3)).as_matrix()
        t = rng.uniform([-0.28, -0.24, 0.64], [0.28, 0.24, 1.1])
        for i, b, p in layout(grid, n):
            local = (p - [0.2, 0.2, 0]) @ Rotation.from_euler("y", -0.65 * b).as_matrix().T + [
                0.46 * b,
                0,
                -0.08 * b,
            ]
            world = local @ R.T + t
            for c, T in enumerate(truth):
                q = cam.project(world @ T[:3, :3].T + T[:3, 3])
                if np.all((q > 0) & (q < [1600, 1200])):
                    hits.append([f, c, i, (q + rng.normal(0, 0.08, q.shape)).tolist()])
    return {
        "grid": grid,
        "boards": n,
        "factory": factory,
        "hits": hits,
        "source": "synthetic",
        "device": {},
    }, truth


class Tests(unittest.TestCase):
    def test_aprilgrid_layout(self):
        grid = yaml.safe_load((BOARDS / "aprilgrid.yaml").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            targets(grid, 5, Path(tmp))
            for b in range(5):
                svg = ET.parse(Path(tmp) / f"board{b}.svg")
                self.assertEqual(svg.getroot().get("width"), "520.0mm")
                self.assertEqual(len(svg.findall("{*}path")), 36)

    @unittest.skipUnless(os.getenv("EGO_SCRIPTS"), "Optional ego-apriltag extension")
    def test_targets(self):
        from PySide6.QtGui import QImage, QPainter
        from PySide6.QtSvg import QSvgRenderer
        from PySide6.QtWidgets import QApplication

        # Qt SVG resolves fonts through QApplication, even for path-only drawings.
        app = QApplication.instance() or QApplication(["test_targets", "-platform", "offscreen"])
        self.assertIsNotNone(app)
        detector = create_detector("tag36h11", "cpu")
        grid = yaml.safe_load((BOARDS / "aprilgrid.yaml").read_text())
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        targets(grid, 5, Path(tmp.name))
        for b in range(5):
            svg = QSvgRenderer(str(Path(tmp.name) / f"board{b}.svg"))
            self.assertTrue(svg.isValid())
            image = QImage(1560, 1560, QImage.Format.Format_Grayscale8)
            image.fill(255)
            with QPainter(image) as painter:
                svg.render(painter)
            pixels = np.frombuffer(image.constBits(), np.uint8).reshape(
                image.height(), image.bytesPerLine()
            )
            hits = {
                d["id"]: d["lb-rb-rt-lt"]
                for d in detector.detect(pixels[:, : image.width()].copy())
            }
            self.assertEqual(len(hits), 36)
            for i, j, p in layout(grid, 5):
                if b == j:
                    np.testing.assert_allclose(
                        hits[i], (p[:, :2] + 0.06) * image.width() / 0.52, atol=1.5
                    )

    def check_case(self, n):
        data, truth = synthetic(n)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "result"
            report = solve(data, out, learn_rig=n > 1)
            cams = load_cameras(yaml.safe_load((out / "candidate.yaml").read_text()))
            for i in range(4):
                c = cams[f"cam_{i}"]
                self.assertLess(abs(c.K[0, 0] - 505), 1)
                self.assertLess(np.linalg.norm(c.t - truth[i][:3, 3]), 0.002)
                self.assertLess(report["candidate"][str(i)]["rms_px"], 0.2)
            if n > 1:
                rig = json.loads((out / "rig.json").read_text())
                r = solve(data, Path(d) / "reuse", rig)
                self.assertLess(r["candidate"]["0"]["rms_px"], 0.2)

    def test_flat(self):
        self.check_case(1)

    def test_rig(self):
        self.check_case(2)


if __name__ == "__main__":
    unittest.main()

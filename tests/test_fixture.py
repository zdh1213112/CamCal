"""One physical fixture, with varying camera counts and no fixed inter-panel poses."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import cv2
import numpy as np

from calibrate import main
from camcal.fixture import charuco, object_points
from camcal.intrinsics import solve_intrinsics
from camcal.observations import View
from camcal.rig import calibrate_rig
from camcal.targets import FIVE
from ego_calibration.camera import STREAMS
from tests.test_charuco import make_recording


class FixtureWorkflow(TestCase):
    def test_moving_panels_and_shared_times(self):
        # Two panels move independently. Neither their separation nor their
        # relative angle can be represented by a single rigid transform.
        rng = np.random.default_rng(42)
        points = object_points(np.arange(81))
        K = np.array([[720.0, 0, 640], [0, 720, 480], [0, 0, 1]])
        samples = {"a": [], "b": []}
        for frame in range(8):
            for face, x in [(1, -0.25), (2, 0.3)]:
                R = cv2.Rodrigues(rng.uniform(-0.5, 0.5, 3))[0]
                center = [x, rng.uniform(-0.14, 0.14), rng.uniform(1.0, 1.4)]
                xyz = (points - points.mean(axis=0)) @ R.T + center
                for name, baseline in [("a", 0.0), ("b", 0.09)]:
                    pixels = cv2.projectPoints(
                        xyz, np.zeros(3), np.array([-baseline, 0, 0]), K, None
                    )[0].reshape(-1, 2)
                    samples[name].append(View(f"{frame}.jpg", face, points, pixels))
        solutions = {
            name: solve_intrinsics(views, (1280, 960), FIVE, "pinhole")
            for name, views in samples.items()
        }
        result = calibrate_rig(solutions)
        self.assertEqual(len(result["matches"]), 16)
        self.assertEqual(result["shared_timestamps"], [{"source": "a", "target": "b", "frames": 8}])
        self.assertLess(result["rms_px"], 0.01)
        self.assertAlmostEqual(result["cameras"]["b"]["T_cam_from_ref"][0][3], -0.09, places=4)
        # Two panels in each of two frames still give only two timestamps.
        for shared in (0, 2):
            subset = {}
            for name, (report, views, poses) in solutions.items():
                keep = [
                    v
                    for v in views
                    if int(Path(v.frame).stem) < shared or v.face == (1 if name == "a" else 2)
                ]
                subset[name] = report, keep, poses
            with self.assertRaisesRegex(ValueError, "共视"):
                calibrate_rig(subset)

    def test_fisheye_video_regression(self):
        # This trajectory previously produced a divergent pose for the left
        # wing in frame 9. Keep the original detection and all 12 timestamps.
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = root / "inputs"
            cv2.setNumThreads(4)
            _, truth = make_recording(inputs, 1, 12)
            mono = root / "mono"
            main(["mono", str(inputs / "left.avi"), "--model", "fisheye", "--out", str(mono)])
            result = json.loads((mono / "intrinsics.json").read_text())
            self.assertEqual(result["board"]["pattern_type"], "five")
            self.assertEqual(result["images_used"], 12)
            self.assertEqual(set(result["face_ids"]), set(range(5)))
            self.assertIn(("000000009.jpg", 1), zip(result["used_images"], result["face_ids"]))
            self.assertLess(result["rms"], 0.6)
            # Symlinks let both tests read the same synchronized frames.
            pair = root / "pair"
            pair.mkdir()
            for name in ("left", "right"):
                (pair / f"{name}.avi").symlink_to(inputs / f"{name}.avi")
            for source, count in [(pair, 2), (inputs, 4)]:
                out = root / f"out{count}"
                main(["rig", str(source), "--model", "fisheye", "--aligned", "--out", str(out)])
                rig = json.loads((out / "rig.json").read_text())
                self.assertEqual(len(rig["cameras"]), count)
                self.assertFalse(rig["intrinsics_fixed"])
                self.assertTrue(rig["independent_boards"])
                self.assertEqual(rig["shared_frames"], 12)
                self.assertLess(rig["rms_px"], 0.6)
                for name, expected in zip(STREAMS.values(), truth[:count]):
                    cam = rig["cameras"][name]
                    initial = json.loads((out / name / "intrinsics.json").read_text())
                    self.assertEqual(initial["stage"], "rig")
                    self.assertEqual(cam["K"], initial["K"])
                    self.assertEqual(cam["D"], initial["D"])
                    self.assertLess(abs(cam["K"][0][0] - expected["kb"][0]), 2)
                    T = np.array(cam["T_cam_from_ref"])
                    self.assertLess(
                        np.linalg.norm(T[:3, 3] - np.array(expected["T"])[:3, 3]), 0.001
                    )

    def test_pinhole_only_sees_top_panel(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "photos"
            images.mkdir()
            pattern = charuco(150).generateImage((900, 900))
            src = np.array([[0, 0], [900, 0], [900, 900], [0, 900]], np.float32)
            points = np.c_[(src - 450) / 2250.0, np.zeros(4)]
            K = np.array([[720.0, 0, 480], [0, 725, 360], [0, 0, 1]])
            rng = np.random.default_rng(71)
            for i in range(10):
                r = rng.uniform(-0.5, 0.5, 3)
                t = rng.uniform([-0.09, -0.075, 0.62], [0.09, 0.075, 0.8])
                corners = cv2.projectPoints(points, r, t, K, None)[0].astype(np.float32)
                frame = cv2.warpPerspective(
                    pattern, cv2.getPerspectiveTransform(src, corners), (960, 720), borderValue=255
                )
                cv2.imwrite(str(images / f"{i:04d}.png"), cv2.GaussianBlur(frame, (5, 5), 1))
            out = root / "out"
            main(["mono", str(images), "--model", "pinhole", "--preview", "--out", str(out)])
            report = json.loads((out / "intrinsics.json").read_text())
            self.assertEqual(set(report["face_ids"]), {3})
            self.assertEqual(report["panel_frames"]["上板"], report["images_used"])
            self.assertLess(report["rms"], 0.5)
            self.assertLess(abs(report["K"][0][0] - 720), 10)

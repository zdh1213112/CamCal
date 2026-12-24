import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml

from calibrate_charuco import run
from ego_calibration.charuco_target import Detector, charuco, groups_from_hits, screen_configuration
from ego_calibration.evaluate import parameters
from screen_charuco import raster
from tests.test_charuco import make_recording


class ScreenTest(unittest.TestCase):
    def test_metric_scale_and_ids(self):
        grid = screen_configuration([280, 279.5])
        det = Detector(grid)
        image = raster(2560, 1440)
        (hit,) = det.detect(image)
        self.assertEqual(sorted(hit[1]), list(range(81)))
        data = {"grid": grid, "boards": 1, "hits": [[0, 0, *hit]]}
        p, q = groups_from_hits(data)[0, 0, 0]
        np.testing.assert_allclose(p[:, :2].min(0), [0.028, 0.02795])
        np.testing.assert_allclose(p[:, :2].max(0), [0.252, 0.25155])
        np.testing.assert_allclose(
            q, p[:, :2] * [1200 / 0.280, 1200 / 0.2795] + [680, 120], atol=1.1
        )
        self.assertFalse(
            det.detect(np.pad(charuco(50).generateImage((800, 800)), 50, constant_values=255))
        )
        for invalid in ([0, 0], [-100, -100], [280, 240], [280, float("nan")], [280]):
            with self.assertRaises(ValueError):
                screen_configuration(invalid)
        with self.assertRaises(ValueError):
            raster(1920, 1080, 1200)

    def test_single_board_video(self):
        # Uniformly scale the entire test scene by 0.7. The images do not change,
        # but the ground-truth baselines and active width now have the new units.
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch(
                "ego_calibration.simulate_charuco.fixture", return_value=[(np.eye(3), np.zeros(3))]
            ),
        ):
            train, check, out = (Path(tmp) / label for label in ("train", "check", "out"))
            for i, path in enumerate((train, check)):
                data, truth = make_recording(path, 2343 + i, 16 if i == 0 else 12)
                cal = path / "factory.yaml"
                cfg = yaml.safe_load(cal.read_text())
                for cam in cfg["cameras"]:
                    pose = cam["extrinsics"]
                    pose["translation"] = (np.array(pose["translation"]) * 0.7).tolist()
                cal.write_text(yaml.safe_dump(cfg))
            stats = run(train, check, out, limit=16, screen_mm=[280, 280])
            report = json.loads((out / "cal/report.json").read_text())
            self.assertEqual(report["grid"]["active_mm"], [280, 280])
            self.assertGreaterEqual(report["shared_timestamps"]["0-1"], 3)
            _, T = parameters(yaml.safe_load((out / "cal/candidate.yaml").read_text()), data)
            goal = np.array([c["T"] for c in truth])[:, :3, 3] * 0.7
            self.assertLess(np.linalg.norm(T[:, :3, 3] - goal, axis=1).max(), 0.002)
            self.assertLess(max(row["rms_px"] for row in stats["candidate"].values()), 1.0)

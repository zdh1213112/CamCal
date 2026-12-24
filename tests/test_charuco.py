import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import yaml

from calibrate_charuco import run
from ego_calibration.camera import STREAMS
from ego_calibration.charuco_target import (
    OFFSETS,
    Detector,
    charuco,
    configuration,
    groups_from_hits,
    object_points,
)
from ego_calibration.evaluate import parameters
from ego_calibration.simulate_charuco import simulate
from ego_calibration.solve import camera_file, solve


def make_recording(path, seed, n):
    """Create a temporary full-resolution EGOViewer-like dataset with real video/PTS decoding."""
    path.mkdir()
    files = {"calibration_camera": "factory.yaml"}
    writers = []
    try:
        for c, stream in enumerate(STREAMS.values()):
            name = "video_" + stream
            files[name] = stream + ".avi"
            files[name + "_pts"] = stream + ".csv"
            np.savetxt(
                path / files[name + "_pts"],
                np.arange(n) * 33333 + c * 100,
                fmt="%d",
                header="timestamp_us",
                comments="",
            )
            video = cv2.VideoWriter(
                str(path / files[name]), cv2.VideoWriter_fourcc(*"MJPG"), 30, (1600, 1200), False
            )
            if not video.isOpened():
                raise RuntimeError("Missing MJPEG writer")
            writers.append(video)
        data, truth = simulate(n, seed=seed, write_frame=lambda c, im: writers[c].write(im))
    finally:
        for video in writers:
            video.release()
    k, T = [np.array([c[key] for c in data["factory"]]) for key in ("kb", "T")]
    (path / files["calibration_camera"]).write_text(yaml.safe_dump(camera_file(data, k, T)))
    (path / "meta_sim.json").write_text(
        json.dumps({"files": files, "device": {"serial_number": "simulated"}})
    )
    return data, truth


class CharucoTests(unittest.TestCase):
    def test_legacy_saved_corner_ids(self):
        # Coordinates of the four extreme intersections in observations.json from 4.5.
        ids = [0, 8, 72, 80]
        np.testing.assert_allclose(
            object_points(ids)[:, :2], [[0.04, 0.36], [0.36, 0.36], [0.04, 0.04], [0.36, 0.04]]
        )
        grid = configuration()
        self.assertEqual(grid["layout"], "opencv45_legacy")
        # A deliberately asymmetric subset exercises coordinates and pixel correspondence.
        saved = [0, 1, 2, 8, 10, 11, 19, 20, 21, 72, 80]
        pixels = [[10 + 40 * (i % 9 + 1), 10 + 40 * (9 - i // 9)] for i in saved]
        data = {"grid": grid, "boards": 5, "hits": [[0, 0, 4, saved, pixels]]}
        xyz, xy = groups_from_hits(data)[0, 0, 4]
        np.testing.assert_allclose(xyz[:, :2] * 1000 + 10, xy)

    def test_all_boards_and_orientation(self):
        det = Detector(configuration())
        for b, offset in enumerate(OFFSETS):
            board = charuco(offset)
            self.assertTrue(board.getLegacyPattern())
            np.testing.assert_array_equal(board.getIds().ravel(), np.arange(offset, offset + 50))
            im = np.pad(board.generateImage((800, 800)), 20, constant_values=255)
            ((idx, ids, xy),) = det.detect(im)
            self.assertEqual(idx, b)
            self.assertEqual(ids, list(range(81)))
            np.testing.assert_allclose(xy[0], [100, 740], atol=1.1)
            np.testing.assert_allclose(xy, object_points(ids)[:, :2] * 2000 + 20, atol=1.1)

    def test_partial_and_duplicate_ids(self):
        det = Detector(configuration())
        images = [
            np.pad(charuco(offset).generateImage((600, 600), marginSize=0), 15, constant_values=255)
            for offset in (50, 200)
        ]
        seen = det.detect(np.hstack(images)[100:550])
        self.assertEqual({row[0] for row in seen}, {1, 4})
        self.assertTrue(all(10 < len(row[1]) < 81 for row in seen))
        self.assertEqual(det.detect(np.hstack([images[0], images[0]])), [])
        self.assertEqual(det.detect(np.zeros((512, 512), np.uint8)), [])

    def test_reject_bad_geometry(self):
        data = {"grid": configuration(), "boards": 5, "hits": [[0, 0, 0, [0] * 10, [[0, 0]] * 10]]}
        with self.assertRaises(ValueError):
            groups_from_hits(data)
        data["hits"][0][3] = list(range(10))
        self.assertFalse(groups_from_hits(data))
        data["grid"]["square_length"] = 0.042
        with self.assertRaises(ValueError):
            groups_from_hits(data)

    def test_station(self):
        data, _ = simulate()
        with TemporaryDirectory() as root:
            report = solve(data, Path(root) / "out", station=True)
            self.assertTrue(report["independent_boards"])
            self.assertEqual(report["holdout"], [])
            self.assertGreater(min(report["hull_fraction"]), 0.35)

    def test_different_recordings_required(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            with self.assertRaisesRegex(ValueError, "不同录像"):
                run(path, path, path / "out")

    def test_video_to_independent_report(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            train, check, out = (root / name for name in ("train", "check", "out"))
            data, truth = make_recording(train, 420, 16)
            make_recording(check, 841, 12)
            result = run(train, check, out, limit=16)
            self.assertTrue((out / "comparison.json").is_file())
            self.assertFalse((out / "cal/rig.json").exists())
            report = json.loads((out / "cal/report.json").read_text())
            self.assertTrue(report["independent_boards"])
            self.assertFalse(set(report["train"]) & set(report["holdout"]))
            self.assertEqual(len(report["train"]) + len(report["holdout"]), 16)
            k, T = parameters(yaml.safe_load((out / "cal/candidate.yaml").read_text()), data)
            err = (
                np.linalg.norm(T[:, :3, 3] - np.array([c["T"] for c in truth])[:, :3, 3], axis=1)
                * 1000
            )
            self.assertLess(max(err), 1.0)
            self.assertLess(np.max(np.abs(k[:, :2] - np.array([c["kb"][:2] for c in truth]))), 2)
            for c in "0123":
                self.assertLess(result["candidate"][c]["rms_px"], 0.8)
                self.assertLess(result["candidate"][c]["rms_px"], result["factory"][c]["rms_px"])

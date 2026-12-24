"""Acquisition, partial-panel calibration and fixed-parameter validation regressions."""

import copy
import json
import os
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import cv2
import numpy as np

from calibrate import main
from camcal.fixture import charuco, object_points
from camcal.intrinsics import solve_intrinsics
from camcal.observations import BoardDetector, Capture, View, samples
from camcal.rig import solve_rig
from camcal.selection import select_frames
from camcal.targets import FIVE, BoardConfig
from camcal.timing import plan
from camcal.validation import require_separate_inputs, validate
from tests.test_camcal import mixed_bench


def half_board_images(root, seed, count):
    """Two sensors see opposite halves of the middle face, without common corner IDs."""
    board = charuco(0).generateImage((1400, 1400))
    src = np.array([[0, 0], [1400, 0], [1400, 1400], [0, 1400]], np.float32)
    points = np.c_[(src - 700) / 3500.0, np.zeros(4)]
    K = np.array([[840.0, 0, 640], [0, 845, 480], [0, 0, 1.0]])
    rng = np.random.default_rng(seed)
    for c, name in enumerate(("left", "right")):
        (root / name).mkdir(parents=True)
        rows = [f"{name}_{i}.png,{i * 33333 + 100 * c}" for i in range(count)]
        (root / f"{name}.csv").write_text("filename,timestamp_us\n" + "\n".join(rows))
    for i in range(count):
        r = rng.uniform(-0.6, 0.6, 3)
        t = rng.uniform([-0.07, -0.15, 0.65], [0.16, 0.15, 0.87])
        for name, x in [("left", 0), ("right", -0.10)]:
            pattern = board.copy()
            if name == "left":
                pattern[:, 700:] = 255
            else:
                pattern[:, :700] = 255
            corners = cv2.projectPoints(points, r, t + [x, 0, 0], K, None)[0].astype(np.float32)
            frame = cv2.warpPerspective(
                pattern, cv2.getPerspectiveTransform(src, corners), (1280, 960), borderValue=255
            )
            frame = cv2.GaussianBlur(frame, (5, 5), 1.0)
            if not cv2.imwrite(str(root / name / f"{name}_{i}.png"), frame):
                raise OSError("Cannot write test image")


class PartialPanelTests(TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cv2.setNumThreads(4)
        half_board_images(cls.root / "train", 41, 16)
        half_board_images(cls.root / "check", 43, 8)

    def test_opposite_halves_fixed_validation(self):
        train, check, out = [self.root / n for n in ("train", "check", "pair")]
        detector = BoardDetector()
        for i in range(16):
            pair = []
            for name in ("left", "right"):
                path = train / name / f"{name}_{i}.png"
                (view,) = detector.detect(path.name, cv2.imread(str(path), cv2.IMREAD_GRAYSCALE))
                self.assertEqual(view.face, 0)
                self.assertTrue(10 <= len(view.points) < 81)
                pair.append(set(map(tuple, view.points)))
            self.assertTrue(pair[0].isdisjoint(pair[1]))

        main(
            [
                "rig",
                str(train),
                "--timestamps",
                "--model",
                "pinhole",
                "--check",
                str(check),
                "--out",
                str(out),
            ]
        )
        rig = json.loads((out / "rig.json").read_text())
        quality = json.loads((out / "quality.json").read_text())
        self.assertGreaterEqual(rig["shared_frames"], 12)
        self.assertEqual(rig["synchronization"]["span_max_us"], 100)
        T = np.array(rig["cameras"]["right"]["T_cam_from_ref"])
        self.assertAlmostEqual(np.linalg.norm(T[:3, 3]), 0.100, delta=0.001)
        self.assertEqual(quality["status"], "review")  # narrow coverage
        self.assertEqual(quality["independent_validation"]["frames"], 8)
        self.assertLess(quality["independent_validation"]["rms_px"], 0.5)
        reports = {n: json.loads((out / n / "intrinsics.json").read_text()) for n in rig["cameras"]}
        sources = {n: check / n for n in reports}
        timelines, _ = plan(sources, 1, None, timestamps=True)
        data = {
            n: Capture.read(src, FIVE, 1, None, timeline=timelines[n]) for n, src in sources.items()
        }
        # A deliberately wrong baseline must increase validation error. It cannot be refit.
        rig["cameras"]["right"]["T_cam_from_ref"][0][3] += 0.01
        expected = copy.deepcopy(rig)
        bad = validate(data, reports, rig, baseline=out)
        self.assertEqual(bad["baseline_comparison"]["status"], "review")
        self.assertGreater(bad["baseline_comparison"]["overall"]["rms_px"]["delta"], 1)
        self.assertAlmostEqual(
            bad["baseline_comparison"]["cameras"]["right"]["parameter_change"]["translation_mm"], 10
        )
        self.assertGreater(bad["rms_px"], 2)
        self.assertEqual(bad["frames"], 8)
        self.assertTrue(bad["warnings"])
        self.assertEqual(rig, expected)

    def test_mono_validation_and_input_aliases(self):
        train, check = [self.root / n / "left" for n in ("train", "check")]
        out = self.root / "mono"
        main(["mono", str(train), "--model", "pinhole", "--check", str(check), "--out", str(out)])
        info = json.loads((out / "quality.json").read_text())
        self.assertEqual(info["independent_validation"]["scope"], "all_panels")
        self.assertEqual(info["independent_validation"]["frames"], 8)
        self.assertLess(info["independent_validation"]["rms_px"], 0.6)
        alias = self.root / "alias"
        alias.mkdir()
        (alias / "other.png").hardlink_to(train / "left_0.png")
        with self.assertRaisesRegex(ValueError, "同一文件"):
            require_separate_inputs({"mono": train}, {"mono": alias})
        with self.assertRaisesRegex(ValueError, "名称"):
            require_separate_inputs({"left": train}, {"other": check})

    def test_validation_rejects_renamed_copy(self):
        train = self.root / "train/left"
        check = self.root / "copied"
        check.mkdir()
        (check / "renamed.png").write_bytes((train / "left_0.png").read_bytes())
        out = self.root / "invalid"
        message = StringIO()
        with redirect_stderr(message), self.assertRaises(SystemExit):
            main(
                ["mono", str(train), "--model", "pinhole", "--check", str(check), "--out", str(out)]
            )
        self.assertIn("相同画面", message.getvalue())
        self.assertFalse(out.exists())


class SamplingTests(TestCase):
    def test_fixed_mixed_lenses_via_an_intermediate_camera(self):
        source, _ = mixed_bench()
        training, test = {}, {}
        for name, (info, views, _) in source.items():
            size = tuple(info["image_size"])
            fit, held = [], []
            for view in views:
                (held if int(view.shared_key[0]) % 3 == 2 else fit).append(view)
            training[name] = solve_intrinsics(
                fit, size, BoardConfig(**info["board"]), info["model"]
            )
            test[name] = Capture(size, held, [], {})
        rig, reports = solve_rig(training, "tele")
        with mock.patch.dict(os.environ, CAMCAL_SOLVER="scipy"):
            check = validate(test, reports, rig)
        self.assertLess(check["rms_px"], 0.1)
        self.assertEqual(check["frames"], 9)
        self.assertEqual(len(check["shared_timestamps"]), 2)
        test["tele"].size = (1, 1)
        with self.assertRaisesRegex(ValueError, "分辨率"):
            validate(test, reports, rig)

    def test_timestamp_video_start_and_gap(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            sources = {}
            for name, indices, offset in [("a", range(6), 0), ("b", (1, 2, 4, 5, 6), 240)]:
                sources[name] = root / f"{name}.avi"
                writer = cv2.VideoWriter(
                    str(sources[name]), cv2.VideoWriter_fourcc(*"MJPG"), 30, (160, 120)
                )
                try:
                    for index in indices:
                        writer.write(np.full((120, 160, 3), 25 * index, np.uint8))
                finally:
                    writer.release()
                times = [str(33333 * i + offset) for i in indices]
                (root / f"{name}.csv").write_text("timestamp_us\n" + "\n".join(times))
            timeline, info = plan(sources, None, None, timestamps=True, sync_us=240)
            self.assertEqual(info["shared_groups"], 4)
            self.assertEqual(info["single_camera_groups"], 3)
            self.assertEqual(info["cameras"]["b"]["missing_groups"], 2)
            self.assertEqual(info["span_max_us"], 240)
            # Compare actual decoded pixel values after matching, not just the CSV labels.
            values = {
                n: {
                    timeline[n][Path(f).stem]: im.mean()
                    for f, im in samples(p, timeline=timeline[n])
                }
                for n, p in sources.items()
            }
            shared = values["a"].keys() & values["b"].keys()
            self.assertEqual(len(shared), 4)
            for stamp in shared:
                self.assertAlmostEqual(values["a"][stamp], values["b"][stamp], delta=2)
            with self.assertRaisesRegex(ValueError, "没有在时间容差"):
                plan(sources, None, None, timestamps=True, sync_us=239)
            with self.assertRaisesRegex(ValueError, "减小"):
                plan(sources, None, None, timestamps=True, sync_us=17000)
            for stamps, error in [
                ("2\n2", "严格递增"),
                ("2\n1", "严格递增"),
                ("1", "数量"),
                ("0.5", "整数"),
            ]:
                (root / "a.csv").write_text("timestamp_us\n" + stamps)
                with self.assertRaisesRegex(ValueError, error):
                    plan(sources, 1, None, timestamps=True)

    def test_multiple_faces_cannot_turn_a_frozen_image_into_motion(self):
        points = object_points(np.arange(81))
        views = [
            View(f"{i}.png", b, points, points[:, :2] * 750 + [b * 250 + i * 0.05, 80])
            for i in range(8)
            for b in range(5)
        ]
        with self.assertRaisesRegex(ValueError, "仅 1 个有效视角"):
            solve_intrinsics(views, (1600, 1200), FIVE, "fisheye")

    def test_joint_selection_sharpness_and_bridges(self):
        points = object_points(np.arange(81))
        data = {}
        for name in ("a", "b", "c"):
            views, metrics = [], {}
            for i in range(14):
                if (name == "a" and i > 9) or (name == "c" and i < 9):
                    continue
                frame = f"{i:02d}.jpg"
                xy = points[:, :2] * 800 + [40 * max(i, 1), 50]
                views.append(View(frame, 0, points, xy))
                metrics[frame] = {
                    "sharpness": 0.01 if i == 0 else 0.10,
                    "dark_p05": 5,
                    "bright_p95": 230,
                }
            data[name] = Capture((960, 720), views, [], metrics)
        select_frames(data, 10)
        keys = {n: {v.frame for v in d.views} for n, d in data.items()}
        self.assertEqual(data["a"].selection["duplicate_frames"], ["00.jpg"])
        self.assertLessEqual(len(set.union(*keys.values())), 10)
        self.assertGreaterEqual(len(keys["a"] & keys["b"]), 5)
        self.assertEqual(len(keys["b"] & keys["c"]), 5)

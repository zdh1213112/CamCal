"""Offline tests of the general workflow. No camera devices or user data required."""

import importlib.util
import json
import os
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from calibrate import board_config, main, parser, rig_sources
from camcal.intrinsics import save_json, solve_intrinsics
from camcal.observations import BoardDetector, View, collect, samples
from camcal.rectify import load_calibration
from camcal.rig import calibrate_rig
from camcal.targets import CHESS, FIVE, SINGLE, BoardConfig, create_chessboard_object_points
from ego_calibration.charuco_target import charuco


def mixed_bench():
    """A-B and B-C share distinct sets of poses. Frame suffixes and corner order differ."""
    rng = np.random.default_rng(24)
    board = replace(CHESS, squares_horizontal=9, squares_vertical=6, square_length=0.035)
    points = create_chessboard_object_points(board)
    observations = {k: [] for k in ("wide", "center", "tele")}
    specs = [
        ("fisheye", (960, 720), 365.0, [-0.07, 0, 0], [0.02, -0.01, 0, 0]),
        ("pinhole", (1280, 960), 820.0, [0, 0, 0], [-0.1, 0.02, 0.001, 0.002, 0.005]),
        ("pinhole", (800, 600), 570.0, [0.05, 0.015, 0], [-0.14, 0.01, 0.002, 0.001, 0]),
    ]
    truth = {}
    for i in range(28):
        R = Rotation.from_euler("xyz", rng.uniform([-0.6, -0.6, -0.5], [0.6, 0.6, 0.5])).as_matrix()
        xyz = (points - points.mean(axis=0)) @ R.T + rng.uniform(
            [-0.095, -0.08, 0.55], [0.095, 0.08, 0.81]
        )
        for c, (name, views) in enumerate(observations.items()):
            if (c == 0 and i >= 14) or (c == 2 and i < 14):
                continue
            model, (w, h), f, t, d = specs[c]
            K = np.array([[f, 0, w / 2], [0, f * 1.01, h / 2], [0, 0, 1.0]])
            rot = Rotation.from_euler("y", (0.14, 0, -0.09)[c]).as_matrix()
            truth[name] = np.eye(4)
            truth[name][:3, :3] = rot
            truth[name][:3, 3] = t
            pts = xyz @ rot.T + t
            if model == "fisheye":
                pix = cv2.fisheye.projectPoints(
                    pts.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, np.array(d)
                )[0]
            else:
                pix = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), K, np.array(d))[0]
            pix = pix.reshape(-1, 2) + rng.normal(0, 0.025, (len(pts), 2))
            if (i + c) % 3 == 0:
                pix = pix[::-1]
            views.append(View(f"{i:04d}" + (".jpg" if c == 1 else ".png"), 0, points, pix))
    solutions = {}
    for (name, views), (model, size, *_) in zip(observations.items(), specs):
        solutions[name] = solve_intrinsics(views, size, board, model)
    return solutions, truth


class GeneralTests(TestCase):
    def test_mixed_rig_via_middle_camera(self):
        solutions, truth = mixed_bench()
        report = calibrate_rig(solutions, "wide")
        self.assertLess(report["rms_px"], 0.12)
        self.assertEqual(len(report["initialization_edges"]), 2)
        self.assertEqual(report["shared_frames"], 28)
        for name, T in truth.items():
            M = np.array(report["cameras"][name]["T_cam_from_ref"])
            expected = T @ np.linalg.inv(truth["wide"])
            self.assertLess(np.linalg.norm(M[:3, 3] - expected[:3, 3]), 0.002)
            self.assertLess(Rotation.from_matrix(M[:3, :3] @ expected[:3, :3].T).magnitude(), 0.004)
        del solutions["center"]
        with self.assertRaisesRegex(ValueError, "共视"):
            calibrate_rig(solutions)

    def test_common_defaults_and_panel_geometry(self):
        from camcal import fixture
        from ego_calibration import charuco_target

        self.assertIs(fixture.Detector, charuco_target.Detector)
        self.assertEqual(BoardConfig(), FIVE)
        for command in ("mono", "rig"):
            for lens in ("pinhole", "fisheye"):
                args = parser().parse_args([command, "photos", "--model", lens, "--out", "out"])
                self.assertEqual(board_config(args), FIVE)
                args.marker_mm = 30
                with self.assertRaisesRegex(ValueError, "固定"):
                    board_config(args)
        self.assertEqual(BoardDetector().config, FIVE)
        self.assertIsNone(
            fixture.panel_observation(fixture.GRID, [0, 10, 20, 30, 40, 50], np.zeros((6, 2)))
        )

    def test_rig_backends_and_fixed_lenses(self):
        solutions, _ = mixed_bench()
        with mock.patch.dict(os.environ, CAMCAL_SOLVER="scipy"):
            fixed = calibrate_rig(solutions, fix_intrinsics=True)
        self.assertTrue(fixed["intrinsics_fixed"])
        self.assertEqual(fixed["backend"], "scipy")
        for name, (initial, _, _) in solutions.items():
            self.assertEqual(fixed["cameras"][name]["K"], initial["K"])
            self.assertEqual(fixed["cameras"][name]["D"], initial["D"])
        self.assertLess(fixed["rms_px"], 0.12)

    def test_board_sizes_and_face_ids(self):
        args = parser().parse_args(
            ["mono", "a", "--board", "chessboard", "--model", "pinhole", "--out", "b"]
        )
        self.assertEqual(board_config(args), CHESS)
        self.assertEqual(len(create_chessboard_object_points(CHESS)), 88)
        args.board = "five"
        args.square_mm = 45
        with self.assertRaisesRegex(ValueError, "固定"):
            board_config(args)
        with self.assertRaises(ValueError):
            replace(SINGLE, marker_length=0.021).validate()
        panels = [
            np.pad(charuco(i).generateImage((650, 650)), 20, constant_values=255) for i in [50, 150]
        ]
        image = cv2.cvtColor(np.hstack(panels), cv2.COLOR_GRAY2BGR)
        views = list(BoardDetector(FIVE).detect("a", image))
        self.assertEqual([v.face for v in views], [1, 3])
        self.assertEqual([len(v.points) for v in views], [81, 81])

    def test_single_charuco_even_rows_both_layouts(self):
        for legacy in (True, False):
            with self.subTest(legacy=legacy):
                cfg = replace(SINGLE, squares_vertical=8, legacy_pattern=legacy)
                paper = cv2.aruco.CharucoBoard(
                    (14, 8), 0.02, 0.015, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
                )
                paper.setLegacyPattern(legacy)
                gray = np.pad(paper.generateImage((1120, 640)), 24, constant_values=255)
                (view,) = BoardDetector(cfg).detect("a", gray)
                self.assertEqual(len(view.points), 13 * 7)
                np.testing.assert_allclose(view.pixels, view.points[:, :2] * 4000 + 24, atol=1.1)

    def test_video_stride_and_sync_guard(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, count in [("a", 7), ("b", 6)]:
                writer = cv2.VideoWriter(
                    str(root / f"{name}.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 30, (160, 120)
                )
                try:
                    for i in range(count):
                        writer.write(np.full((120, 160, 3), 20 * i, dtype=np.uint8))
                finally:
                    writer.release()
            even = list(samples(root / "a.avi", step=None, limit=3))
            self.assertEqual(
                [n for n, _ in even], ["000000000.jpg", "000000003.jpg", "000000006.jpg"]
            )
            frames = list(samples(root / "a.avi", step=2, limit=3))
            self.assertEqual(
                [n for n, _ in frames], ["000000000.jpg", "000000002.jpg", "000000004.jpg"]
            )
            args = parser().parse_args(["rig", tmp, "--model", "fisheye", "--out", "out"])
            with self.assertRaisesRegex(ValueError, "aligned"):
                rig_sources(args)
            args.aligned = True
            with self.assertRaisesRegex(ValueError, "帧率"):
                rig_sources(args)

    def test_folder_alignment_resolution_and_duplicates(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ["left", "right"]:
                (root / name).mkdir()
                for i in [0, 1, 2] if name == "left" else [0, 2]:
                    cv2.imwrite(
                        str(root / name / f"{i}.png"), np.zeros((100 + i, 120, 3), np.uint8)
                    )
            args = parser().parse_args(
                ["rig", tmp, "--model", "fisheye", "--lens", "right=pinhole", "--out", "out"]
            )
            sources, models = rig_sources(args)
            self.assertEqual(models, {"left": "fisheye", "right": "pinhole"})
            for path in sources.values():
                self.assertEqual(
                    [n for n, _ in samples(path, timeline={"0", "2"})], ["0.png", "2.png"]
                )
            with self.assertRaisesRegex(ValueError, "分辨率"):
                collect(sources["right"], BoardConfig())
            (root / "left" / "0.jpg").touch()
            with self.assertRaisesRegex(ValueError, "重复"):
                list(samples(root / "left"))

    def test_legacy_rectification_and_output_protection(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "fisheye_calibration.json"
            params = {
                "image_size": [200, 100],
                "K": [[95, 0, 100], [0, 95, 50], [0, 0, 1]],
                "D": [0, 0, 0, 0],
            }
            save_json(path, params)
            self.assertEqual(load_calibration(path)["model"], "fisheye")
            cv2.imwrite(str(root / "raw.png"), np.full((100, 200, 3), 90, np.uint8))
            argv = [
                "undistort",
                str(root / "raw.png"),
                "--intrinsics",
                str(path),
                "--out",
                str(root / "out"),
            ]
            self.assertEqual(main(argv), 0)
            self.assertTrue((root / "out" / "raw.png").is_file())
            self.assertEqual(
                json.loads((root / "out" / "intrinsics.json").read_text())["model"], "pinhole"
            )
            with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                main(argv)
            params["image_size"] = [300, 200]
            save_json(path, params)
            argv[-1] = str(root / "wrong")
            with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                main(argv)
            self.assertFalse((root / "wrong").exists())

    def test_stereo_cli_from_real_detector(self):
        # Project a flat board into two sensors with known 70 mm separation.
        # No detector or calibration functions are mocked.
        board = cv2.aruco.CharucoBoard(
            (14, 9), 0.020, 0.015, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
        )
        printout = board.generateImage((1400, 900))
        corners = np.array([[0, 0], [1400, 0], [1400, 900], [0, 900]], np.float32)
        outline = np.c_[corners * 0.0002, np.zeros(4)] - [0.14, 0.09, 0]
        K = np.array([[760.0, 0, 480], [0, 760, 360], [0, 0, 1]])
        rng = np.random.default_rng(77)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = root / "pair"
            for name in ["left", "right"]:
                (inputs / name).mkdir(parents=True)
            for i in range(14):
                r = rng.uniform(-0.5, 0.5, 3)
                t = rng.uniform([-0.065, -0.07, 0.48], [0.095, 0.07, 0.70])
                for name, x in [("left", 0), ("right", -0.07)]:
                    pixels = cv2.projectPoints(outline, r, t + [x, 0, 0], K, None)[0].astype(
                        np.float32
                    )
                    H = cv2.getPerspectiveTransform(corners, pixels)
                    frame = cv2.warpPerspective(printout, H, (960, 720), borderValue=255)
                    frame = cv2.GaussianBlur(frame, (5, 5), 1.0)
                    cv2.imwrite(str(inputs / name / f"{i:04d}.png"), frame)
            out = root / "results"
            self.assertEqual(
                main(
                    [
                        "rig",
                        str(inputs),
                        "--model",
                        "pinhole",
                        "--board",
                        "charuco",
                        "--out",
                        str(out),
                    ]
                ),
                0,
            )
            report = json.loads((out / "rig.json").read_text())
            self.assertGreaterEqual(report["shared_frames"], 10)
            self.assertLess(report["rms_px"], 0.6)
            self.assertAlmostEqual(
                report["cameras"]["right"]["T_cam_from_ref"][0][3], -0.07, delta=0.003
            )
            self.assertTrue((out / "left" / "intrinsics.json").is_file())

    def test_gui_without_hardware(self):
        if not importlib.util.find_spec("PySide6"):
            self.skipTest("optional GUI")
        from camcal.gui import CalibrationWindow, QApplication

        with (
            TemporaryDirectory() as tmp,
            mock.patch.dict(os.environ, QT_QPA_PLATFORM="offscreen"),
            mock.patch("camcal.gui.list_camera_devices", return_value=[]),
            mock.patch("camcal.gui.QMessageBox.warning", side_effect=AssertionError),
        ):
            app = QApplication.instance() or QApplication([])
            win = CalibrationWindow(Path(tmp))
            try:
                self.assertIsNone(win.camera_thread)
                self.assertEqual(win.board_config(), FIVE)
                self.assertFalse(win.square_length_spin.isEnabled())
                win.pattern_combo.setCurrentIndex(win.pattern_combo.findData("charuco"))
                self.assertEqual(win.board_config(), SINGLE)
                win.horizontal_spin.setValue(12)
                win.pattern_combo.setCurrentIndex(win.pattern_combo.findData("chessboard"))
                self.assertEqual(win.board_config().squares_horizontal, 11)
                win.pattern_combo.setCurrentIndex(win.pattern_combo.findData("five"))
                self.assertEqual(win.board_config(), FIVE)
                self.assertFalse(win.square_length_spin.isEnabled())
                im = np.pad(charuco(150).generateImage((600, 600)), 20, constant_values=255)
                win.on_frame(cv2.cvtColor(im, cv2.COLOR_GRAY2BGR))
                win.capture_image()
                self.assertEqual(len(list(win.calibration_images_dir().glob("*.jpg"))), 1)
                win.pattern_combo.setCurrentIndex(win.pattern_combo.findData("charuco"))
                self.assertEqual(win.board_config().squares_horizontal, 12)
            finally:
                win.close()
                app.processEvents()

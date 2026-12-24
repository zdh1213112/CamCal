"""Five-face accuracy and rejection boundaries. No camera data or SDK needed."""

import json
import os
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from camcal.angular import angular_errors, angular_warnings, coverage_warnings, format_angular
from camcal.corners import screen_corners
from camcal.fixture import configuration, corner_id, object_points
from camcal.geometry import lens_vector, project_kb4, project_lens
from camcal.intrinsics import save_json, solve_intrinsics
from camcal.observations import Capture, View
from camcal.precision import compare_scores
from camcal.targets import FIVE, SINGLE
from camcal.validation import validate
from ego_calibration.evaluate import evaluate
from ego_calibration.solve import camera_file, prepare
from tests.test_calibration import synthetic

SIZE = (1280, 960)


def examples(model="fisheye", seed=482):
    """Move two panels independently, with one near the edge and some partial views."""
    rng = np.random.default_rng(seed)
    fish = model == "fisheye"
    k = np.array(
        [407.0, 411.0, 638.0, 477.0, 0.015, -0.003, 0.0004, -0.00009]
        if fish
        else [740.0, 748.0, 638.0, 477.0, -0.08, 0.012, 0.001, -0.001, 0.001]
    )
    views = []
    points = object_points(np.arange(81))
    for frame in range(10):
        for face, angle in [(0, 0), (3, 64 if fish else 16)]:
            R = Rotation.from_euler("xyz", rng.uniform(-0.52, 0.52, 3)).as_matrix()
            direction = Rotation.from_euler("y", angle, degrees=True).as_matrix()
            center = rng.uniform([-0.09, -0.20, 0.72], [0.07, 0.2, 1.04])
            xyz = ((points - points.mean(0)) @ R.T + center) @ direction.T
            uv = project_lens(model, k, xyz) + rng.normal(0, 0.018, (len(points), 2))
            keep = ((uv > 0) & (uv < SIZE)).all(axis=1)
            views.append(View(f"{frame}.jpg", face, points[keep], uv[keep], instant=f"t{frame}"))
    return k, views


def count(stats):
    return sum(row["corners"] for row in stats["bins"]) + stats["unassigned_corners"]


class FisheyeBins(TestCase):
    def test_review_even_if_only_one_angular_tail_regresses(self):
        k = np.array([400.0, 400.0, 640.0, 480.0, 0, 0, 0, 0])
        pixels = np.array([[640.0, 480.0], [1250.0, 480.0]])
        first = angular_errors(k, pixels, np.array([0.4, 0.2]))
        second = angular_errors(k, pixels, np.array([0.1, 0.3]))
        before = {"cam": {"corners": 2, "rms_px": 0.32, "p95_px": 0.39, "angular_errors": first}}
        after = {"cam": {"corners": 2, "rms_px": 0.22, "p95_px": 0.29, "angular_errors": second}}
        comparison = compare_scores(before, after, {"cam": second})
        self.assertEqual(comparison["status"], "review")
        self.assertIn("≥85°", comparison["warnings"][0])
        central = angular_errors(k, pixels[:1], np.array([0.1]))
        self.assertTrue(coverage_warnings(first, central))
        self.assertTrue(coverage_warnings(central, first))
        self.assertFalse(coverage_warnings(central, central))

    def test_measured_angles_include_oblique_rays_and_boundary_points(self):
        k = np.array([400.0, 510.0, 650.0, 455.0, 0.06, -0.001, 0.0004, 0])
        angle = np.deg2rad([0, 29.99, 30, 59, 60, 84, 85, 97])
        rays = np.column_stack([np.zeros_like(angle), np.sin(angle), np.cos(angle)])
        pixels = project_kb4(k, rays)
        values = np.arange(1.0, 9.0)
        stats = angular_errors(k, pixels, values)
        self.assertEqual(count(stats), 8)
        for i, row in enumerate(stats["bins"]):
            self.assertEqual(row["corners"], 2)
            part = values[2 * i : 2 * i + 2]
            self.assertAlmostEqual(row["rms_px"], np.sqrt(np.mean(part**2)))
            self.assertAlmostEqual(row["p95_px"], np.percentile(part, 95))

    def test_non_monotonic_lens_never_reports_empty_bins_as_perfect(self):
        k = np.array([400.0, 510.0, 650.0, 455.0, -1.0 / 3, 0, 0, 0])
        pixels = k[2:4] + [[0, 0], [400.0, 0]]
        stats = angular_errors(k, pixels, np.array([0.1, 2.0]))
        self.assertAlmostEqual(stats["monotonic_to_deg"], np.degrees(1.0))
        self.assertEqual(count(stats), 2)
        self.assertEqual(stats["unassigned_corners"], 1)
        for row in stats["bins"][1:]:
            self.assertEqual(row["corners"], 0)
            self.assertIsNone(row["rms_px"])
            self.assertIsNone(row["p95_px"])
        self.assertIn("无观测", format_angular(stats))
        self.assertTrue(angular_warnings(stats))
        json.dumps(stats, allow_nan=False)


class FiveAccuracy(TestCase):
    def test_same_check_angles_are_used_when_comparing_a_changed_lens(self):
        _, views = examples()
        original, _, _ = solve_intrinsics(views, SIZE, FIVE, "fisheye")
        _, test = examples(seed=328)
        capture = {"mono": Capture(SIZE, test, [], {})}
        with TemporaryDirectory() as folder:
            path = Path(folder) / "intrinsics.json"
            save_json(path, original)
            identical = validate(capture, {"mono": original}, baseline=folder)
            self.assertEqual(identical["baseline_comparison"]["status"], "no_regression")
            candidate = deepcopy(original)
            candidate["K"][0][0] *= 1.03
            result = validate(capture, {"mono": candidate}, baseline=path)
            comparison = result["baseline_comparison"]
            self.assertEqual(comparison["status"], "review")
            expected = identical["cameras"]["mono"]["angular_errors"]["bins"]
            measured = comparison["cameras"]["mono"]
            self.assertGreater(measured["rms_px"]["delta"], 0)
            self.assertAlmostEqual(
                measured["parameter_change"]["intrinsics_px"]["fx"], original["K"][0][0] * 0.03
            )
            self.assertEqual(
                [r["corners"] for r in measured["bins"]], [r["corners"] for r in expected]
            )
            self.assertNotEqual(
                [r["corners"] for r in measured["bins"]],
                [r["corners"] for r in result["cameras"]["mono"]["angular_errors"]["bins"]],
            )
            self.assertEqual(json.loads(path.read_text()), original)
            candidate["image_size"] = [640, 480]
            with self.assertRaisesRegex(ValueError, "分辨率"):
                validate(capture, {"mono": candidate}, baseline=folder)

    def test_ego_baseline_flags_a_changed_extrinsic(self):
        data, _ = synthetic(1)
        lenses, transforms = [
            np.array([cam[field] for cam in data["factory"]]) for field in ("kb", "T")
        ]
        old = camera_file(data, lenses, transforms)
        same, _ = evaluate(data, old, None, baseline=old)
        self.assertEqual(same["baseline_comparison"]["status"], "no_regression")
        bad = deepcopy(old)
        bad["cameras"][1]["extrinsics"]["translation"][0] += 10
        scores, _ = evaluate(data, bad, None, baseline=old)
        self.assertEqual(scores["status"], "review")
        self.assertEqual(scores["baseline_comparison"]["status"], "review")
        self.assertGreater(scores["baseline_comparison"]["cameras"]["1"]["rms_px"]["delta"], 0.5)
        self.assertAlmostEqual(
            scores["baseline_comparison"]["cameras"]["1"]["parameter_change"]["translation_mm"], 10
        )

    def test_clean_path_and_independent_validation_keep_all_corners(self):
        truth, clean = examples()
        with mock.patch("camcal.intrinsics.staged_fisheye", side_effect=AssertionError):
            report, used, _ = solve_intrinsics(clean, SIZE, FIVE, "fisheye")
        self.assertEqual(report["initialization"]["method"], "opencv")
        self.assertFalse(report["outlier_corners"])
        self.assertEqual(len(used), len(clean))
        self.assertEqual(count(report["angular_errors"]), sum(len(v.pixels) for v in clean))
        np.testing.assert_allclose(lens_vector(report["K"], report["D"])[:4], truth[:4], atol=0.1)
        _, check = examples(seed=707)
        check.reverse()
        good = validate({"a": Capture(SIZE, check, [], {})}, {"a": report})
        check[-1].pixels[40, 0] += 20
        bad = validate({"a": Capture(SIZE, check, [], {})}, {"a": report})
        self.assertEqual(bad["corners"], good["corners"])
        self.assertEqual(count(bad["cameras"]["a"]["angular_errors"]), bad["corners"])
        self.assertGreater(bad["rms_px"], good["rms_px"] * 10)
        # The injected point is on a central face despite the reversed input order.
        self.assertGreater(bad["cameras"]["a"]["angular_errors"]["bins"][0]["rms_px"], 0.4)

    def test_staged_recovery_on_both_backends_with_one_corrupted_corner(self):
        k, views = examples()
        views[0].pixels[40, 0] += 20
        raw = views[0].pixels.copy()
        for backend in ("ceres", "scipy"):
            with (
                self.subTest(backend=backend),
                mock.patch.dict(os.environ, CAMCAL_SOLVER=backend),
                mock.patch.object(cv2.fisheye, "calibrate", side_effect=cv2.error("PnP")) as opencv,
            ):
                result, used, poses = solve_intrinsics(views, SIZE, FIVE, "fisheye")
                self.assertEqual(opencv.call_count, 6)  # retried from scratch after filtering
                self.assertTrue(result["corner_filter_enabled"])
                self.assertEqual(result["backend"], backend)
                self.assertEqual(result["initialization"]["method"], "staged_kb4")
                self.assertEqual(result["initialization"]["seed_panels"], len(views) - 1)
                self.assertIn(views[0].key, poses)
                self.assertEqual(used[0].shared_key, views[0].shared_key)
                self.assertEqual(len(used), len(views))
                self.assertEqual(len(used[0].pixels), 80)
                self.assertEqual(result["images_used"], 10)
                self.assertFalse(result["outlier_images"])
                (point,) = result["outlier_corners"]
                self.assertEqual(
                    (point["name"], point["face"], point["point_index"]), ("0.jpg", 0, 40)
                )
                self.assertAlmostEqual(point["error_px"], 20, delta=0.2)
                np.testing.assert_array_equal(views[0].pixels, raw)
                np.testing.assert_allclose(
                    lens_vector(result["K"], result["D"])[:4], k[:4], atol=0.1
                )
                self.assertLess(result["rms"], 0.04)
                json.dumps(result, allow_nan=False)

    def test_no_reject_and_pinhole(self):
        for model in ("fisheye", "pinhole"):
            with self.subTest(model=model):
                k, views = examples(model)
                views[0].pixels[40, 0] += 4
                unfiltered, all_views, _ = solve_intrinsics(views, SIZE, FIVE, model, False)
                default, _, _ = solve_intrinsics(views, SIZE, FIVE, model)
                self.assertFalse(default["corner_filter_enabled"])
                self.assertFalse(default["outlier_corners"])
                report, kept, _ = solve_intrinsics(views, SIZE, FIVE, model, filter_corners=True)
                self.assertEqual(len(all_views[0].points), 81)
                self.assertFalse(unfiltered["outlier_corners"])
                self.assertFalse(unfiltered["outlier_images"])
                self.assertEqual(len(kept[0].points), 80)
                self.assertEqual(len(kept), len(views))
                self.assertEqual(len(report["outlier_corners"]), 1)
                self.assertEqual("angular_errors" in report, model == "fisheye")
                self.assertLess(report["rms"], unfiltered["rms"])
                np.testing.assert_allclose(
                    lens_vector(report["K"], report["D"])[:4], k[:4], atol=0.2
                )

    def test_small_partial_panel_cannot_be_trimmed_below_minimum(self):
        k, views = examples()
        for ids in ([0, 1, 2, 3, 4, 9, 10, 11, 12, 18], [0, 1, 2, 3, 4, 9, 10, 11, 12, 13, 18]):
            points = views[0].points[ids]
            pixels = views[0].pixels[ids]
            pixels[-1, 0] += 20
            err = np.zeros(len(ids))
            err[-1] = 20
            self.assertIsNone(screen_corners("fisheye", k, points, pixels, err))

    def test_local_id_on_partial_panel_and_corruption_limit(self):
        k, views = examples()
        points = views[0].points
        self.assertEqual([corner_id(p) for p in points], list(range(81)))
        ids = np.arange(15, 75)
        pixels = views[0].pixels[ids]
        pixels[21, 0] += 12
        err = np.zeros(len(ids))
        err[21] = 12
        mask, _, (detail,) = screen_corners("fisheye", k, points[ids], pixels, err)
        self.assertEqual(detail["corner_id"], 36)
        self.assertEqual(detail["point_index"], 21)
        self.assertEqual(mask.sum(), len(ids) - 1)
        pixels[:14, 0] += 20
        err[:14] = 20
        self.assertIsNone(screen_corners("fisheye", k, points[ids], pixels, err))

    def test_fallback_cannot_bypass_motion_or_change_legacy_board(self):
        _, views = examples()
        static = [replace(views[0], frame=f"{i}.jpg", instant=str(i)) for i in range(8)]
        with mock.patch.object(cv2.fisheye, "calibrate", side_effect=cv2.error("PnP")) as opencv:
            with self.assertRaisesRegex(ValueError, "仅 1 个有效视角"):
                solve_intrinsics(static, SIZE, FIVE, "fisheye")
            self.assertEqual(opencv.call_count, 0)
            with self.assertRaisesRegex(ValueError, "鱼眼位姿初始化失败"):
                solve_intrinsics(views, SIZE, SINGLE, "fisheye")

    def test_ego_does_not_remove_holdout_or_independent_errors(self):
        k, views = examples()
        hits = []
        for f in range(12):
            q = views[2 * (f % 10)].pixels.copy()
            if f in (0, 4):
                q[40, 0] += 20
            hits.append([f, 0, 0, list(range(len(q))), q.tolist()])
        data = {"boards": 5, "grid": configuration(), "hits": hits}
        args = data, k[None], np.eye(4)[None]
        diagnostics = {}
        training, _ = prepare(*args, filter_corners=True, diagnostics=diagnostics)
        check, _ = prepare(*args, validation=True)
        self.assertEqual([item["frame"] for item in diagnostics["outlier_corners"]], [0])
        with self.assertRaisesRegex(ValueError, "原始交点"):
            prepare(*args, validation=True, filter_corners=True)
        self.assertEqual(len(training[0][0][-1]), 80)
        self.assertEqual(len(training[4][0][-1]), 81)
        self.assertEqual(len(check[0][0][-1]), 81)
        self.assertEqual(len(check[4][0][-1]), 81)

"""Shared calibration backend for the CLI, the desktop application and each rig camera."""

import json
import os
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .bundle import adjust
from .fixture import NAMES
from .geometry import estimate, lens_matrix, lens_vector, project_lens
from .observations import collect
from .rectify import build_colmap_camera_line
from .targets import MIN_CALIBRATION_IMAGES

MODELS = ("fisheye", "pinhole")


def save_json(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
    path.write_text(text + "\n", encoding="utf-8")


def project(model, K, D, xyz):
    return project_lens(model, lens_vector(K, D), xyz)


def backend():
    return os.getenv("CAMCAL_SOLVER", "ceres")


def errors_for(views, model, K, D, poses):
    values = []
    for v in views:
        T = poses[v.key]
        xyz = v.points @ T[:3, :3].T + T[:3, 3]
        error = np.linalg.norm(project(model, K, D, xyz) - v.pixels, axis=1)
        if not np.isfinite(error).all() or (model == "pinhole" and np.any(xyz[:, 2] <= 0)):
            raise ValueError(f"无效的板面投影 {v.frame} 板号 {v.face}")
        values.append(error)
    return values


def fit(views, size, model, recovered=None):
    if recovered is None:
        recovered = set()
    if model not in MODELS:
        raise ValueError(f"镜头模型应为 {MODELS}")
    frames = {v.frame for v in views}
    if len(frames) < MIN_CALIBRATION_IMAGES:
        raise ValueError(
            f"仅 {len(frames)} 张有效图像，至少需要 {MIN_CALIBRATION_IMAGES} 张不同姿态的标定照片"
        )
    dtype = np.float64 if model == "fisheye" else np.float32
    obj = [np.ascontiguousarray(v.points.reshape(-1, 1, 3), dtype) for v in views]
    img = [np.ascontiguousarray(v.pixels.reshape(-1, 1, 2), dtype) for v in views]
    if model == "fisheye":
        flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW
        # OpenCV's default f = max(size)/pi can fail to initialize a peripheral
        # panel. Retry with a longer focal length, still free in the optimization.
        for fraction in (None, 0.45, 0.65):
            K0, D0 = None, None
            if fraction is not None:
                f = max(size) * fraction
                K0 = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1.0]])
                D0 = np.zeros((4, 1))
                flags |= cv2.fisheye.CALIB_USE_INTRINSIC_GUESS
            try:
                error, K, D, rv, tv = cv2.fisheye.calibrate(
                    obj,
                    img,
                    size,
                    K0,
                    D0,
                    flags=flags,
                    criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-7),
                )
                if np.isfinite(error) and min(K[0, 0], K[1, 1]) > 0:
                    break
            except cv2.error as exc:
                if fraction == 0.65:
                    raise ValueError("鱼眼位姿初始化失败，请检查角点、板布局和镜头模型") from exc
        else:
            raise ValueError("鱼眼内参求解失败，请增加不同距离和倾角的图像")
    else:
        _, K, D, rv, tv = cv2.calibrateCamera(obj, img, size, None, None)
    if not np.isfinite(K).all() or not np.isfinite(D).all() or min(K[0, 0], K[1, 1]) <= 0:
        raise ValueError("内参求解失败，请增加不同距离和倾角的图像")
    poses = {}
    errors = []
    for v, r, t in zip(views, rv, tv):
        T = np.eye(4)
        T[:3, :3] = cv2.Rodrigues(r)[0]
        T[:3, 3] = t.ravel()
        xyz = v.points @ T[:3, :3].T + T[:3, 3]
        valid = np.isfinite(T).all() and xyz[:, 2].mean() > 0
        err = np.linalg.norm(project(model, K, D, xyz) - v.pixels, axis=1) if valid else None
        # A peripheral panel can fall into OpenCV's wrong pose branch even when
        # the lens estimate is good. Retry PnP in a view looking toward its rays.
        if model == "fisheye" and (not valid or not np.isfinite(err).all() or rms(err) > 3):
            alternative = estimate(lens_vector(K, D), v.points, v.pixels)
            if alternative is not None:
                candidate = errors_for([v], model, K, D, {v.key: alternative})[0]
                if not valid or not np.isfinite(err).all() or rms(candidate) < rms(err):
                    T, err, valid = alternative, candidate, True
                    recovered.add(v.key)
        if not valid or not np.isfinite(err).all():
            raise ValueError(f"无效的标定板位姿 {v.frame} 板号 {v.face}，请复查检测图和采集角度")
        poses[v.key] = T
        errors.append(err)
    return K, D, poses, errors


def rms(err):
    return float(np.sqrt(np.mean(np.square(err))))


def solve_intrinsics(views, size, config, model, auto_reject=True):
    recovered = set()
    K, D, poses, errors = fit(views, size, model, recovered)
    original = rms(np.concatenate(errors))
    per_view = np.array([rms(e) for e in errors])
    rejected = []
    median = np.median(per_view)
    threshold = max(median * 2, median + 3 * 1.4826 * np.median(abs(per_view - median)), 0.1)
    if auto_reject and len(views) >= 10:
        bad = [int(i) for i in np.argsort(-per_view)[: len(views) // 5] if per_view[i] > threshold]
        keep = [v for i, v in enumerate(views) if i not in bad]
        if bad and len({v.frame for v in keep}) >= MIN_CALIBRATION_IMAGES:
            rejected = [
                {"name": views[i].frame, "face": views[i].face, "initial_error": float(per_view[i])}
                for i in bad
            ]
            views = keep
            K, D, poses, errors = fit(views, size, model, recovered)
    normals = np.array([T[:3, 2] for T in poses.values()])
    if np.max(np.linalg.norm(np.cross(normals, normals[0]), axis=1)) < 0.03:
        raise ValueError("板面朝向变化不足，请增加俯仰和偏航角度")
    solver = "opencv"
    if config.pattern_type == "five":
        solver = backend()
        records = {v.key: [(0, 0, v.points, v.pixels)] for v in views}
        keys = list(records)
        (lenses, _, _, fitted), _ = adjust(
            records,
            keys,
            [poses[key] for key in keys],
            [lens_vector(K, D)],
            np.eye(4)[None],
            np.eye(4)[None],
            [model],
            backend=solver,
        )
        K, D = lens_matrix(lenses[0]), lenses[0][4:]
        poses = dict(zip(keys, fitted))
    result = {
        "model": model,
        "image_size": list(size),
        "board": asdict(config),
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "initial_rms": original,
        "auto_reject_outliers": auto_reject,
        "outlier_threshold": float(threshold),
        "outlier_images": rejected,
        "recovered_poses": [{"name": name, "face": face} for name, face in sorted(recovered)],
        "backend": solver,
        "stage": "mono",
    }
    result, _ = report_parameters(result, views, K, D, poses)
    return result, views, poses


def report_parameters(base, views, K, D, poses):
    """Recalculate all lens-dependent fields after a mono or joint fit."""
    model = base["model"]
    size = base["image_size"]
    errors = errors_for(views, model, K, D, poses)
    pixels = np.vstack([v.pixels for v in views])
    coverage = float(cv2.contourArea(cv2.convexHull(pixels.astype("f"))) / np.prod(size))
    warnings = []
    all_errors = np.concatenate(errors)
    if rms(all_errors) > 1:
        warnings.append("重投影 RMS 超过 1 px，请复查镜头模型、图像清晰度和标定板规格")
    if coverage < 0.5:
        warnings.append("交点凸包覆盖率低于 50%，建议补拍画面四周")
    if not (0 < K[0, 2] < size[0] and 0 < K[1, 2] < size[1]):
        warnings.append("主点落在图像外，请检查镜头模型和数据")
    if model == "fisheye":
        angle = np.linspace(0, np.pi / 2, 256)
        if (
            np.min(1 + sum((3 + 2 * j) * d * angle ** (2 * j + 2) for j, d in enumerate(D.ravel())))
            <= 0
        ):
            warnings.append("KB4 在 90 度内存在非单调区间，不能据此保证边缘矫正精度")
    per_view = [rms(e) for e in errors]
    if base["board"]["pattern_type"] == "five":
        base = {
            **base,
            "panel_frames": {
                label: sum(v.face == i for v in views) for i, (label, _) in enumerate(NAMES)
            },
        }
    return {
        **base,
        "K": K.tolist(),
        "D": D.reshape(-1, 1).tolist(),
        "images_used": len({v.frame for v in views}),
        "used_images": [v.frame for v in views],
        "face_ids": [v.face for v in views],
        "rms": rms(all_errors),
        "p95_px": float(np.percentile(all_errors, 95)),
        "mean_reprojection_error": float(np.mean(per_view)),
        "per_view_errors": per_view,
        "rvecs": [cv2.Rodrigues(poses[v.key][:3, :3])[0].tolist() for v in views],
        "tvecs": [poses[v.key][:3, 3:4].tolist() for v in views],
        "colmap": build_colmap_camera_line(model, K, D),
        "hull_fraction": coverage,
        "warnings": warnings,
    }, errors


def calibrate_source(
    source,
    config,
    model,
    output_path,
    *,
    preview=None,
    step=1,
    limit=None,
    progress=None,
    auto_reject=True,
    timeline=None,
):
    size, views, skipped = collect(source, config, step, limit, preview, progress, timeline)
    if config.pattern_type == "five" and not views:
        raise ValueError(
            f"{source} 未检测到有效的五面工装交点，请检查清晰度和板型。"
            "旧单板请选择 --board charuco，普通棋盘请选择 --board chessboard"
        )
    result, used, poses = solve_intrinsics(views, size, config, model, auto_reject)
    result.update(
        sampling={"step": step, "limit": limit if step is not None else limit or 80},
        skipped_images=skipped,
        detected_images_dir=str(preview or ""),
        detected_images=sorted(p.name for p in preview.iterdir()) if preview else [],
    )
    if output_path is not None:
        save_json(output_path, result)
    return result, used, poses


def calibrate_from_directory(
    images_dir,
    config,
    model,
    output_path,
    progress=None,
    detected_images_dir=None,
    auto_reject_outliers=True,
):
    """Desktop adapter with the same parameter schema as the original application."""
    if Path(output_path).exists():
        # Preserve prior GUI results even when recalibrating the current batch.
        from shutil import copy2

        prev = Path(output_path)
        backup = prev.parent / "history" / f"{datetime.now():%Y%m%d_%H%M%S_%f}_{prev.name}"
        backup.parent.mkdir(exist_ok=True)
        copy2(prev, backup)
    report, _, _ = calibrate_source(
        images_dir,
        config,
        model,
        output_path,
        preview=detected_images_dir,
        progress=progress,
        auto_reject=auto_reject_outliers,
    )
    return report

"""Shared calibration backend for the CLI, the desktop application and each rig camera."""

import json
import os
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .angular import angular_errors, angular_warnings
from .bundle import adjust
from .corners import fisheye_seed, screen_corners
from .fixture import NAMES
from .geometry import estimate, lens_matrix, lens_vector, project_lens
from .observations import Capture
from .rectify import build_colmap_camera_line
from .selection import coverage_grid, distinct_count, pose_ids, select_frames
from .targets import MIN_CALIBRATION_IMAGES

MODELS = ("fisheye", "pinhole")


class InitializationError(ValueError):
    """A numerical failure eligible for a different initialization strategy."""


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


def require_views(views, size):
    count = distinct_count(pose_ids(views, size))
    if count < MIN_CALIBRATION_IMAGES:
        raise ValueError(
            f"仅 {count} 个有效视角，至少需要 {MIN_CALIBRATION_IMAGES} 张不同姿态的标定照片。"
            "请改变距离和倾角，重复帧或同帧的多块板不能重复计数。"
        )


def fit(views, size, model, recovered=None):
    if recovered is None:
        recovered = set()
    if model not in MODELS:
        raise ValueError(f"镜头模型应为 {MODELS}")
    require_views(views, size)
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
                if (
                    np.isfinite(error)
                    and np.isfinite(K).all()
                    and np.isfinite(D).all()
                    and min(K[0, 0], K[1, 1]) > 0
                ):
                    break
            except cv2.error as exc:
                if fraction == 0.65:
                    raise InitializationError(
                        "鱼眼位姿初始化失败，请检查角点、板布局和镜头模型"
                    ) from exc
        else:
            raise InitializationError("鱼眼内参求解失败，请增加不同距离和倾角的图像")
    else:
        _, K, D, rv, tv = cv2.calibrateCamera(obj, img, size, None, None)
    if not np.isfinite(K).all() or not np.isfinite(D).all() or min(K[0, 0], K[1, 1]) <= 0:
        raise InitializationError("内参求解失败，请增加不同距离和倾角的图像")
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
            raise InitializationError(
                f"无效的标定板位姿 {v.frame} 板号 {v.face}，请复查检测图和采集角度"
            )
        poses[v.key] = T
        errors.append(err)
    return K, D, poses, errors


def rms(err):
    return float(np.sqrt(np.mean(np.square(err))))


def refine_panels(views, model, k, poses):
    """Each panel has its own free pose even if several share a timestamp."""
    records = {v.key: [(0, 0, v.points, v.pixels)] for v in views}
    if len(records) != len(views):
        raise ValueError("同一帧存在重复板面")
    keys = list(records)
    (lenses, _, _, fitted), _ = adjust(
        records,
        keys,
        [poses[key] for key in keys],
        [k],
        np.eye(4)[None],
        np.eye(4)[None],
        [model],
        backend=backend(),
    )
    return lenses[0], dict(zip(keys, fitted))


def staged_fisheye(views, size, recovered):
    """Bootstrap KB4 from solvable panels, then revisit every original observation."""
    w, h = size
    f = max(size) / np.pi
    k = np.array([f, f, w / 2, h / 2, 0, 0, 0, 0])
    seeds = {}
    for v in views:
        pose = estimate(k, v.points, v.pixels)
        if pose is not None:
            seeds[v.key] = pose
    active = [v for v in views if v.key in seeds]
    require_views(active, size)
    k, poses = refine_panels(active, "fisheye", k, seeds)
    if len(active) < len(views):
        for v in views:
            if v.key in poses:
                continue
            pose = fisheye_seed(k, v.points, v.pixels)
            if pose is None:
                raise InitializationError(
                    f"分阶段初始化仍无法定位 {v.frame} 板号 {v.face}，请复查检测和镜头模型"
                )
            poses[v.key] = pose
            recovered.add(v.key)
        k, poses = refine_panels(views, "fisheye", k, poses)
    K, D = lens_matrix(k), k[4:]
    return K, D, poses, errors_for(views, "fisheye", K, D, poses), len(active)


def filter_panels(views, model, k, errors):
    cleaned, rejected = [], []
    for v, err in zip(views, errors):
        screened = screen_corners(model, k, v.points, v.pixels, err)
        if screened is not None:
            keep, _, details = screened
            rejected.extend({"name": v.frame, "face": v.face, **row} for row in details)
            v = replace(v, points=v.points[keep], pixels=v.pixels[keep])
        cleaned.append(v)
    return cleaned, rejected


def initialize(views, size, model, five, recovered):
    info = {"method": "opencv", "panels": len(views)}
    retry = set()
    try:
        K, D, poses, errors = fit(views, size, model, retry)
    except InitializationError as exc:
        if not five or model != "fisheye":
            raise
        retry.clear()
        K, D, poses, errors, count = staged_fisheye(views, size, retry)
        info.update(method="staged_kb4", seed_panels=count, reason=str(exc))
    recovered.update(retry)
    return K, D, poses, errors, info


def solve_intrinsics(views, size, config, model, auto_reject=True, *, filter_corners=False):
    recovered = set()
    five = config.pattern_type == "five"
    K, D, poses, errors, initialization = initialize(views, size, model, five, recovered)
    original = rms(np.concatenate(errors))
    latest = initialization
    # Preserve the existing estimates on previously solvable data by default.
    # Additional corner rejection is automatic only after failed initialization.
    screening = (
        five and auto_reject and (filter_corners or initialization["method"] == "staged_kb4")
    )
    outlier_corners = []
    if screening:
        views, outlier_corners = filter_panels(views, model, lens_vector(K, D), errors)
        if outlier_corners:
            # Start over from the retained measurements. The magnitude of a removed
            # outlier must not influence the new solution through a biased lens seed.
            K, D, poses, errors, latest = initialize(views, size, model, five, recovered)
            initialization["after_corner_filter"] = latest
    per_view = np.array([rms(e) for e in errors])
    rejected = []
    median = np.median(per_view)
    threshold = max(median * 2, median + 3 * 1.4826 * np.median(abs(per_view - median)), 0.1)
    if auto_reject and len(views) >= 10:
        bad = [int(i) for i in np.argsort(-per_view)[: len(views) // 5] if per_view[i] > threshold]
        keep = [v for i, v in enumerate(views) if i not in bad]
        if bad and distinct_count(pose_ids(keep, size)) >= MIN_CALIBRATION_IMAGES:
            rejected = [
                {"name": views[i].frame, "face": views[i].face, "initial_error": float(per_view[i])}
                for i in bad
            ]
            views = keep
            K, D, poses, errors, latest = initialize(views, size, model, five, recovered)
            initialization["after_panel_filter"] = latest
    normals = np.array([T[:3, 2] for T in poses.values()])
    if np.max(np.linalg.norm(np.cross(normals, normals[0]), axis=1)) < 0.03:
        raise ValueError("板面朝向变化不足，请增加俯仰和偏航角度")
    solver = backend() if five else "opencv"
    if five and latest["method"] != "staged_kb4":
        k, poses = refine_panels(views, model, lens_vector(K, D), poses)
        K, D = lens_matrix(k), k[4:]
    result = {
        "model": model,
        "image_size": list(size),
        "board": asdict(config),
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "initial_rms": original,
        "initialization": initialization,
        "auto_reject_outliers": auto_reject,
        "outlier_threshold": float(threshold),
        "outlier_images": rejected,
        "corner_filter_enabled": screening,
        "outlier_corners": outlier_corners,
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
    grid = coverage_grid(views, size)
    missing = [
        name
        for name, edge in zip(
            ("上", "下", "左", "右"),
            (grid[0], grid[-1], [r[0] for r in grid], [r[-1] for r in grid]),
        )
        if not any(edge)
    ]
    if missing:
        warnings.append(f"画面{'、'.join(missing)}侧四分之一区域没有交点，请补拍")
    if not (0 < K[0, 2] < size[0] and 0 < K[1, 2] < size[1]):
        warnings.append("主点落在图像外，请检查镜头模型和数据")
    if model == "fisheye":
        angular = angular_errors(lens_vector(K, D), pixels, all_errors)
        base = {**base, "angular_errors": angular}
        warnings.extend(angular_warnings(angular))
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
        "coverage_grid_4x4": grid,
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
    filter_corners=False,
    timeline=None,
):
    data = Capture.read(source, config, step, limit, preview, progress, timeline)
    select_frames({"mono": data})
    solution = solve_capture(
        data, config, model, step, limit, auto_reject, filter_corners=filter_corners
    )
    if output_path is not None:
        save_json(output_path, solution[0])
    return solution


def solve_capture(data, config, model, step, limit, auto_reject, *, filter_corners=False):
    result, used, poses = solve_intrinsics(
        data.views, data.size, config, model, auto_reject, filter_corners=filter_corners
    )
    preview = data.preview
    result.update(
        sampling={"step": step, "limit": limit if step is not None else limit or 80},
        skipped_images=data.skipped,
        selection=data.selection,
        image_quality=data.metrics,
        detected_images_dir=str(preview or ""),
        detected_images=sorted(p.name for p in preview.iterdir()) if preview else [],
    )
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

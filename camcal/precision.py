"""Compare frozen calibrations on identical independent observations."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .angular import label


def parameter_change(old, new, old_pose=None, new_pose=None):
    """Change from the reference calibration, without claiming ground-truth accuracy."""
    difference = np.asarray(new) - np.asarray(old)
    change = {
        "intrinsics_px": dict(zip(("fx", "fy", "cx", "cy"), difference[:4].tolist())),
        "distortion": difference[4:].tolist(),
    }
    if old_pose is not None:
        A, B = np.asarray(old_pose), np.asarray(new_pose)
        rotation = Rotation.from_matrix(B[:3, :3] @ A[:3, :3].T)
        change.update(
            rotation_deg=float(np.rad2deg(rotation.magnitude())),
            translation_mm=float(1000 * np.linalg.norm(B[:3, 3] - A[:3, 3])),
            baseline_mm=float(1000 * (np.linalg.norm(B[:3, 3]) - np.linalg.norm(A[:3, 3]))),
        )
    return change


def read_baseline(path, reports, rig):
    """Read parameters only. Always use the current validation target geometry."""
    path = Path(path)
    if path.is_dir():
        path /= "rig.json" if rig else "intrinsics.json"
    previous = json.loads(path.read_text(encoding="utf-8"))
    try:
        if rig:
            if previous["reference"] != rig["reference"] or previous["translation_unit"] != "m":
                raise ValueError("基准的参考相机或外参单位与本次不一致")
            cameras = previous["cameras"]
        else:
            cameras = {next(iter(reports)): previous}
        if cameras.keys() != reports.keys():
            raise ValueError("基准与本次标定的相机名称必须一致")
        old = {}
        for name, target in reports.items():
            camera = cameras[name]
            if camera["model"] != target["model"] or camera["image_size"] != target["image_size"]:
                raise ValueError(f"基准相机 {name} 的模型或分辨率与本次不一致")
            K, D = np.asarray(camera["K"], float), np.asarray(camera["D"], float)
            if (
                K.shape != (3, 3)
                or D.size != (4 if target["model"] == "fisheye" else 5)
                or not np.isfinite(K).all()
                or not np.isfinite(D).all()
                or min(K[0, 0], K[1, 1]) <= 0
            ):
                raise ValueError(f"基准相机 {name} 内参无效")
            if rig:
                T = np.asarray(camera["T_cam_from_ref"], float)
                if (
                    T.shape != (4, 4)
                    or not np.isfinite(T).all()
                    or not np.allclose(T[3], [0, 0, 0, 1])
                    or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-6)
                    or np.linalg.det(T[:3, :3]) < 0
                    or (name == rig["reference"] and not np.allclose(T, np.eye(4)))
                ):
                    raise ValueError(f"基准相机 {name} 外参无效")
            old[name] = {**camera, "board": target["board"]}
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"请提供原标定输出目录或有效的 CamCal 参数文件 {path}") from exc
    return old, previous if rig else None


def compare_scores(previous, current, matched_angles, *, totals=None):
    """Angular bins on both sides must be defined with the same baseline lens."""
    if previous.keys() != current.keys():
        raise ValueError("对照相机不一致")
    warnings = []

    def delta(name, old, new):
        if old["corners"] != new["corners"]:
            raise ValueError(f"{name} 新旧参数评估的交点数不一致")
        row = {"corners": old["corners"]}
        for key in ("rms_px", "p95_px"):
            change = new[key] - old[key]
            if not np.isfinite(change):
                raise ValueError(f"{name} 对照误差无效")
            row[key] = {"baseline": old[key], "candidate": new[key], "delta": change}
            if change > 0:
                warnings.append(f"{name} {key.split('_')[0].upper()} 比基准高 {change:.4g} px")
        return row

    checks = {}
    if totals is not None:
        checks["overall"] = delta("整体", *totals)
    cameras = {}
    for name, old in previous.items():
        cameras[name] = delta(name, old, current[name])
        if "angular_errors" not in old:
            continue
        base = old["angular_errors"]
        if base["unassigned_corners"] or base["monotonic_to_deg"] <= 90:
            warnings.append(f"{name} 基准 KB4 可反投影范围异常，需复核分区")
        regions = []
        for before, after in zip(base["bins"], matched_angles[name]["bins"], strict=True):
            row = {field: before[field] for field in ("min_deg", "max_deg", "corners")}
            if any(after[key] != value for key, value in row.items()):
                raise ValueError(f"{name} 新旧参数的分区或交点数不一致")
            if before["corners"]:
                row.update(delta(f"{name} {label(before)}", before, after))
            regions.append(row)
        cameras[name]["bins"] = regions
    return {
        **checks,
        "cameras": cameras,
        "status": "review" if warnings else "no_regression",
        "warnings": warnings,
    }

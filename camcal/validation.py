"""Score a second capture with frozen lenses and camera transforms."""

import cv2
import numpy as np

from .angular import angular_errors, angular_warnings, coverage_warnings
from .bundle import adjust, check_graph
from .corners import fisheye_seed
from .geometry import estimate, lens_matrix, lens_vector, project_lens
from .intrinsics import backend, rms
from .precision import compare_scores, parameter_change, read_baseline
from .rig import aligned_groups, symmetries
from .selection import coverage_grid, distinct_count, pose_ids
from .targets import list_calibration_images


def require_separate_inputs(train, check):
    if train.keys() != check.keys():
        raise ValueError("验证集与标定集的相机名称必须一致")

    def file_ids(sources):
        for path in sources.values():
            for file in list_calibration_images(path) if path.is_dir() else [path]:
                info = file.stat()
                yield info.st_dev, info.st_ino

    if not set(file_ids(train)).isdisjoint(file_ids(check)):
        raise ValueError("验证集与标定集使用了同一文件，请提供独立拍摄的图像或视频")


def initial_pose(model, k, view, *, five=False):
    if model == "fisheye":
        if five:
            return fisheye_seed(k, view.points, view.pixels)
        return estimate(k, view.points, view.pixels)
    ok, r, t = cv2.solvePnP(view.points, view.pixels, lens_matrix(k), k[4:])
    if not ok or not np.isfinite(t).all() or not np.isfinite(r).all():
        return None
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = cv2.Rodrigues(r)[0], t.ravel()
    return pose


def summary(errors):
    values = np.concatenate(errors)
    return {
        "corners": len(values),
        "rms_px": rms(values),
        "p95_px": float(np.percentile(values, 95)),
    }


def validate(captures, reports, rig=None, *, baseline=None):
    """Only the one local panel pose per (time, face) may move, even on a stereo pair."""
    reference = rig["reference"] if rig else next(iter(reports))
    names = [reference] + sorted(set(reports) - {reference})
    ids = {name: i for i, name in enumerate(names)}
    transforms = {
        n: np.array(rig["cameras"][n]["T_cam_from_ref"]) if rig else np.eye(4) for n in names
    }
    lenses = [lens_vector(reports[n]["K"], reports[n]["D"]) for n in names]
    models = [reports[n]["model"] for n in names]
    comparison_angles = {}
    if baseline is not None:
        old, old_rig = read_baseline(baseline, reports, rig)
        previous = validate(captures, old, old_rig)
    observations, warnings = {}, []
    for name, model, k in zip(names, models, lenses):
        data = captures[name]
        if list(data.size) != reports[name]["image_size"]:
            raise ValueError(f"验证相机 {name} 与标定时分辨率不一致")
        if not data.views:
            raise ValueError(f"验证相机 {name} 缺少有效交点")
        observations[name] = {}
        five = reports[name]["board"]["pattern_type"] == "five"
        for v in data.views:
            pose = initial_pose(model, k, v, five=five)
            if pose is None:
                raise ValueError(
                    f"验证集无法定位板面，请核对镜头和检测结果 {name}/{v.frame} 板 {v.face}"
                )
            if v.shared_key in observations[name]:
                raise ValueError(f"验证集 {name} 同一时刻有重复板面")
            observations[name][v.shared_key] = v, pose
    orientations = symmetries(reports[reference]["board"])
    records, seeds = {}, []
    # Keep all detections, including gross disagreement between cameras. Dropping
    # them using the training alignment gate would hide an incorrect extrinsic.
    for key, seed, rows in aligned_groups(observations, transforms, orientations, validation=True):
        records[key] = [(ids[n], 0, points, view.pixels) for n, points, view, _ in rows]
        seeds.append(seed)
    keys = list(records)
    counts = check_graph(records, keys, 3, len(names))
    (_, _, _, fitted), stats = adjust(
        records,
        keys,
        seeds,
        lenses,
        np.array(list(transforms.values())),
        np.eye(4)[None],
        models,
        backend=backend(),
        mode="validate",
    )
    evaluated = [[] for _ in names]
    pixels = [[] for _ in names]
    shared = set()
    for key, pose in zip(keys, fitted):
        group = records[key]
        if rig and len(group) < 2:
            continue
        shared.add(key[0])
        for i, _, points, measured in group:
            T = transforms[names[i]] @ pose
            xyz = points @ T[:3, :3].T + T[:3, 3]
            if models[i] == "pinhole" and (xyz[:, 2] <= 0).any():
                raise ValueError(f"验证集板面在针孔相机 {names[i]} 后方，请检查镜头配置和同步")
            evaluated[i].append(
                np.linalg.norm(project_lens(models[i], lenses[i], xyz) - measured, axis=1)
            )
            pixels[i].append(measured)
    cameras = {}
    for i, name in enumerate(names):
        data = captures[name]
        used = [v for v in data.views if not rig or len(records[v.shared_key]) >= 2]
        distinct = distinct_count(pose_ids(used, data.size))
        cameras[name] = {
            **summary(evaluated[i]),
            "frames": len({v.frame for v in used}),
            "distinct_views": distinct,
            "skipped_images": data.skipped,
            "coverage_grid_4x4": coverage_grid(used, data.size),
            "all_observations": stats[str(i)],
        }
        if models[i] == "fisheye":
            xy, err = np.vstack(pixels[i]), np.concatenate(evaluated[i])
            angular = angular_errors(lenses[i], xy, err)
            cameras[name]["angular_errors"] = angular
            warnings.extend(f"{name} 验证集 {w}" for w in angular_warnings(angular))
            if training := reports[name].get("angular_errors"):
                warnings.extend(f"{name} {w}" for w in coverage_warnings(training, angular))
            if baseline is not None:
                k = lens_vector(old[name]["K"], old[name]["D"])
                comparison_angles[name] = angular_errors(k, xy, err)
        if distinct < 3:
            warnings.append(f"{name} 验证集有效视角少于 3 个，请另录不同姿态")
        train_rms = rig["cameras"][name].get("rms_px", 1) if rig else reports[name].get("rms", 1)
        if cameras[name]["rms_px"] > min(1.0, max(0.5, 2 * train_rms)):
            warnings.append(f"{name} 独立验证误差偏大，请检查镜头模型、同步和采集姿态")
    result = {
        "mode": "fixed_camera_parameters",
        "scope": "shared_panels" if rig else "all_panels",
        **summary([e for camera in evaluated for e in camera]),
        "frames": len(shared),
        "cameras": cameras,
        "shared_timestamps": [
            {"source": names[i], "target": names[j], "frames": n}
            for (i, j), n in sorted(counts.items())
        ],
        "warnings": warnings,
    }
    if baseline is not None:
        compared = compare_scores(
            previous["cameras"],
            cameras,
            comparison_angles,
            totals=(previous, result) if rig else None,
        )
        for name, k in zip(names, lenses):
            prior = old[name]
            compared["cameras"][name]["parameter_change"] = parameter_change(
                lens_vector(prior["K"], prior["D"]),
                k,
                prior["T_cam_from_ref"] if rig else None,
                transforms[name],
            )
        result["baseline_comparison"] = {**compared, "source": str(baseline)}
        warnings.extend(compared["warnings"])
    return result


def quality_report(reports, rig=None, independent=None):
    """Diagnostics only. Small reprojection error alone cannot certify a rig."""
    base = rig or next(iter(reports.values()))
    warnings = list(base["warnings"])
    cameras = {}
    for name, result in reports.items():
        cameras[name] = {
            field: result[field]
            for field in (
                "images_used",
                "rms",
                "p95_px",
                "hull_fraction",
                "coverage_grid_4x4",
                "selection",
            )
        }
        measurements = result["image_quality"]
        median = float(np.median([m["sharpness"] for m in measurements.values()]))
        weak = [f for f, m in measurements.items() if m["sharpness"] < median / 3]
        exposure = [
            f
            for f, m in measurements.items()
            if m["bright_p95"] - m["dark_p05"] < 60 or m["bright_p95"] < 85 or m["dark_p05"] > 170
        ]
        cameras[name].update(
            median_sharpness=median,
            low_sharpness=weak,
            poor_exposure=exposure,
            skipped_count=len(result["skipped_images"]),
            rejected_panels=len(result["outlier_images"]),
            rejected_corners=len(result.get("outlier_corners", [])),
            corner_filter_enabled=result.get("corner_filter_enabled", False),
            initialization=result.get("initialization"),
        )
        if "angular_errors" in result:
            cameras[name]["angular_errors"] = result["angular_errors"]
        if set(weak + exposure).intersection(result["used_images"]):
            warnings.append(f"{name} 有保留图像清晰度或曝光偏低，请检查角点预览")
        if len(result["skipped_images"]) > len(measurements):
            warnings.append(f"{name} 超过一半采样图像未找到有效交点，请检查清晰度、距离和板型")
    if independent:
        warnings.extend(independent["warnings"])
    warnings = list(dict.fromkeys(warnings))
    return {
        "status": "review" if warnings else ("checked" if independent else "not_checked"),
        "training": {
            "rms_px": base["rms_px"] if rig else base["rms"],
            "p95_px": base["p95_px"],
            "cameras": cameras,
            "shared_timestamps": rig["shared_timestamps"] if rig else [],
        },
        "independent_validation": independent,
        "warnings": warnings,
    }

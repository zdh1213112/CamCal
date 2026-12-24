"""Evaluate a saved candidate or Kalibr camchain on a separate capture."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from camcal.angular import angular_warnings
from camcal.precision import compare_scores, parameter_change
from ego_calibration.solve import (
    average,
    camera_file,
    check_graph,
    fit,
    independent_views,
    load_cameras,
    prepare,
)


def parameters(config, data):
    if "cameras" in config:
        cams = load_cameras(config)
        order = [cams[f"cam_{i}"] for i in range(4)]
        k = np.array([[c.K[0, 0], c.K[1, 1], *c.K[:2, 2], *c.D] for c in order])
        A = np.array([np.vstack([np.c_[c.R, c.t], [0, 0, 0, 1]]) for c in order])
        sizes = [[c.width, c.height] for c in order]
    else:
        # Kalibr may use a different chain ordering, e.g. left side first.
        k, A, sizes = np.zeros((4, 8)), np.zeros((4, 4, 4)), [None] * 4
        T = np.eye(4)
        topics = [f"/cam{i}/image_raw" for i in range(4)]
        for j in range(4):
            row = config[f"cam{j}"]
            if row["camera_model"] != "pinhole" or row["distortion_model"] != "equidistant":
                raise ValueError("Expected pinhole-equi")
            i = topics.index(row["rostopic"])
            if j:
                T = np.array(row["T_cn_cnm1"]) @ T
            k[i] = row["intrinsics"] + row["distortion_coeffs"]
            A[i], sizes[i] = T, row["resolution"]
        A = A @ np.linalg.inv(A[0])
    if sizes != [src["size"] for src in data["factory"]]:
        raise ValueError("Resolution mismatch")
    return k, A


def evaluate(data, config, rig, *, baseline=None):
    k = np.array([cam["kb"] for cam in data["factory"]])
    C = np.array([cam["T"] for cam in data["factory"]])
    K, A = parameters(config, data)
    records, init = prepare(data, k, C, validation=True)
    frames = sorted(records)
    B = np.eye(4)[None]
    if data["boards"] > 1 and not rig:
        records, init = independent_views(records, init)
        frames = sorted(records)
        check_graph(records, frames, 3)
    elif data["boards"] > 1:
        if (
            not rig
            or rig["grid"] != data["grid"]
            or len(rig["T_board0_from_board_m"]) != data["boards"]
        ):
            raise ValueError("Use the matching fixed rig for multi-board evaluation")
        B = np.array(rig["T_board0_from_board_m"])
    elif data["grid"].get("medium") == "screen":
        check_graph(records, frames, 3)
    F = [average([t @ np.linalg.inv(B[b]) for b, t in init[f].items()]) for f in frames]

    def visible_times(i):
        return {
            f[0] if isinstance(f, tuple) else f
            for f in frames
            if any(r[0] == i for r in records[f])
        }

    if any(len(visible_times(i)) < 3 for i in range(4)):
        raise ValueError("Insufficient camera coverage")
    _, base = fit(records, frames, F, k, C, B, "validate")
    reference_lenses = None
    if baseline is not None:
        if baseline.get("simulation_only") and not str(data.get("source", "")).startswith(
            "gazebo://"
        ):
            raise ValueError("不能将 Gazebo 仿真参数作为实机标定基准")
        reference_lenses, reference_cam = parameters(baseline, data)
        _, previous = fit(records, frames, F, reference_lenses, reference_cam, B, "validate")
    _, new = fit(records, frames, F, K, A, B, "validate", reference_lenses=reference_lenses)
    warnings = []
    for name, camera in new.items():
        warnings.extend(f"cam_{name} {w}" for w in angular_warnings(camera["angular_errors"]))
        if any(camera[field] > base[name][field] for field in ("rms_px", "p95_px")):
            warnings.append(f"cam_{name} 独立验证 RMS 或 P95 高于出厂参数，请复核")
    result = {
        "grid": data["grid"],
        "source": data["source"],
        "device": data["device"],
        "factory": base,
        "candidate": new,
        "warnings": warnings,
    }
    if baseline is not None:
        angles = {name: row.pop("reference_angles") for name, row in new.items()}
        comparison = compare_scores(previous, new, angles)
        for i, lens in enumerate(K):
            comparison["cameras"][str(i)]["parameter_change"] = parameter_change(
                reference_lenses[i], lens, reference_cam[i], A[i]
            )
        result["baseline_comparison"] = comparison
        warnings.extend(comparison["warnings"])
    result["status"] = "review" if warnings else "checked"
    return result, camera_file(data, K, A)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("observations", type=Path)
    ap.add_argument("candidate", type=Path)
    ap.add_argument("--rig", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    stats, cams = evaluate(
        json.loads(a.observations.read_text()),
        yaml.safe_load(a.candidate.read_text()),
        json.loads(a.rig.read_text()) if a.rig else None,
    )
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / "comparison.json").write_text(json.dumps(stats, indent=2))
    (a.out / "converted.yaml").write_text(yaml.safe_dump(cams, sort_keys=False))
    print(json.dumps(stats, indent=2))

"""Four-camera KB4 bundle adjustment. T_ab maps points from b to a, in metres."""

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from camcal.bundle import adjust
from camcal.bundle import check_graph as shared_graph
from camcal.geometry import Camera, average, estimate, pack, project_kb4, transform, unpack
from ego_calibration.camera import load_cameras
from ego_calibration.capture import layout

# Older tools import these helpers through ego_calibration.solve.
project = project_kb4
__all__ = [
    "Camera",
    "average",
    "camera_file",
    "check_graph",
    "estimate",
    "fit",
    "independent_views",
    "load_cameras",
    "pack",
    "prepare",
    "project",
    "solve",
    "transform",
    "unpack",
]


def prepare(data, k, C, station=False):
    if data["grid"].get("target_type") == "charuco":
        from camcal.fixture import groups_from_hits

        groups = groups_from_hits(data)
    else:
        tags = {i: (b, p) for i, b, p in layout(data["grid"], data["boards"])}
        raw = {}
        for f, c, i, q in data["hits"]:
            b, p = tags[i]
            raw.setdefault((f, c, b), []).append((p, q))
        groups = {
            key: tuple(map(np.vstack, zip(*group))) for key, group in raw.items() if len(group) >= 3
        }
    records, initial = {}, {}
    for (f, c, b), (p, q) in groups.items():
        T = estimate(k[c], p, q)
        if T is not None:
            records.setdefault(f, []).append((c, b, p, q))
            initial.setdefault(f, {}).setdefault(b, []).append(np.linalg.inv(C[c]) @ T)
    if not station and len(records) < 12:
        raise ValueError(
            f"仅 {len(records)} 组符合板几何，至少需要 12 组不同位姿。请核对板型、尺寸、ID 和录像。"
        )
    if station and len(records) != 1:
        raise ValueError("固定工位单帧模式需要一组有效图像，采集时使用 --limit 1")
    return records, {f: {b: average(v) for b, v in boards.items()} for f, boards in initial.items()}


def initialize_boards(initial, frames, n):
    known = {0: np.eye(4)}
    while len(known) < n:
        proposals = {}
        for f in frames:
            obs = initial[f]
            for i in known.keys() & obs.keys():
                for j in obs.keys() - known.keys():
                    proposals.setdefault(j, []).append(known[i] @ np.linalg.inv(obs[i]) @ obs[j])
        if not proposals or max(map(len, proposals.values())) < 3:
            raise ValueError("板间共视不足，每块板需通过至少三组共视连接到板 0")
        j = max(proposals, key=lambda b: len(proposals[b]))
        known[j] = average(proposals[j])
    return np.array([known[i] for i in range(n)])


BACKEND = os.getenv("EGO_SOLVER", os.getenv("CAMCAL_SOLVER", "ceres"))


def fit(records, frames, F, k, C, B, mode):
    # The EGO adapter supplies measured lens priors and the legacy output shape.
    (intr, cam, boards, poses), stats = adjust(
        records,
        frames,
        F,
        k,
        C,
        B,
        ["fisheye"] * len(C),
        backend=BACKEND,
        mode=mode,
        factory_prior=True,
    )
    return (np.stack(intr), cam, boards, poses), stats


def camera_file(data, k, C):
    rows = []
    for i, (v, T, src) in enumerate(zip(k, C, data["factory"])):
        w, h = src["size"]
        rows.append(
            {
                "id": f"cam_{i}",
                "image_width": w,
                "image_height": h,
                "distortion_model": "KB",
                "intrinsics": dict(zip(("fx", "fy", "cx", "cy"), v[:4].tolist())),
                "distortion": dict(zip(("k1", "k2", "k3", "k4"), v[4:].tolist())),
                "extrinsics": {
                    "rotation": T[:3, :3].tolist(),
                    "translation": (1000 * T[:3, 3]).tolist(),
                },
            }
        )
    result = {"cameras": rows}
    if str(data.get("source", "")).startswith("gazebo://"):
        result = {"simulation_only": True, "source": data["source"], "cameras": rows}
    load_cameras(result)
    return result


def independent_views(records, initial):
    # One nuisance pose per (real timestamp, physical board), shared across cameras only.
    views, seed = {}, {}
    for frame, rows in records.items():
        for cam, board, p, q in rows:
            key = (frame, board)
            views.setdefault(key, []).append((cam, 0, p, q))
            seed[key] = {0: initial[frame][board]}
    return views, seed


def check_graph(records, keys, minimum):
    counts = shared_graph(records, keys, minimum, 4)
    return {f"{i}-{j}": total for (i, j), total in counts.items()}


def summarize_boards(keys, poses):
    # Postprocessing only. These observations never enter the camera objective.
    table = dict(zip(keys, poses))
    info = {}
    for f, b in keys:
        if b and (f, 0) in table:
            info.setdefault(str(b), []).append(np.linalg.inv(table[f, 0]) @ table[f, b])
    output = {}
    for b, items in info.items():
        mean = average(items)
        delta = np.linalg.inv(mean) @ np.array(items)
        output[b] = {
            "samples": len(items),
            "T_board0_from_board_m": mean.tolist(),
            "translation_p95_mm": float(
                np.percentile(np.linalg.norm(delta[:, :3, 3], axis=1) * 1000, 95)
            ),
            "rotation_p95_deg": float(
                np.percentile(np.rad2deg(Rotation.from_matrix(delta[:, :3, :3]).magnitude()), 95)
            ),
        }
    return output


def solve(data, out, rig=None, station=False, learn_rig=False):
    free = data["boards"] > 1 and rig is None and not learn_rig
    k = np.array([cam["kb"] for cam in data["factory"]], float)
    C = np.array([cam["T"] for cam in data["factory"]], float)
    if station and (learn_rig or data["boards"] < 2):
        raise ValueError("单帧需要多板，无法同时建立刚性靶架")
    records, init = prepare(data, k, C, station)
    test = sorted(records)[4::5]
    train = sorted(records.keys() - set(test))
    original_train, original_test = train, test
    edges = None
    if free:
        if not station:
            groups = [[init[f][b] for f in train if b in init[f]] for b in range(data["boards"])]
            if not any(
                len(g) >= 3
                and (
                    np.max(np.ptp(np.array(g)[:, :3, 3], axis=0)) > 0.05
                    or np.max(
                        Rotation.from_matrix(np.array(g)[:, :3, :3] @ g[0][:3, :3].T).magnitude()
                    )
                    > 0.15
                )
                for g in groups
            ):
                raise ValueError("同一板面缺少多位姿，请移动头环")
        records, init = independent_views(records, init)
        train = sorted(key for key in records if key[0] in original_train)
        test = sorted(key for key in records if key[0] in original_test)
        edges = check_graph(records, train, 1 if station else 3)
        if not station:
            check_graph(records, test, 1)
        B = np.eye(4)[None]
    elif rig is not None:
        B = np.asarray(rig["T_board0_from_board_m"])
        if (
            rig["grid"] != data["grid"]
            or B.shape != (data["boards"], 4, 4)
            or not np.allclose(B[0], np.eye(4))
        ):
            raise ValueError("靶架配置不匹配")
    else:
        B = initialize_boards(init, train, data["boards"])
        if data["grid"].get("medium") == "screen":
            edges = check_graph(records, train, 3)
            check_graph(records, test, 1)

    def poses(frames):
        return np.array(
            [average([t @ np.linalg.inv(B[b]) for b, t in init[f].items()]) for f in frames]
        )

    coverage = []
    for i in range(4):
        views = [f for f in train if any(c == i for c, *_ in records[f])]

        def count_frames(keys):
            return len({key[0] if free else key for key in keys})

        if not station and (
            count_frames(views) < 8
            or count_frames([f for f in test if any(c == i for c, *_ in records[f])]) < 2
        ):
            raise ValueError(f"cam_{i} 有效训练或验证位姿不足")
        if station:
            ids = [b for c, b, p, q in records[train[0]] if c == i]
            normals = np.array([init[v][0][:3, 2] for v in views]) if free else B[ids, :3, 2]
            if len(normals) < 2 or np.min(np.abs(normals @ normals.T)) > 0.94:
                raise ValueError(f"cam_{i} 需要看到至少两个夹角足够大的板面")
        pts = np.vstack([q for f in views for c, b, p, q in records[f] if c == i])
        coverage.append(
            float(
                cv2.contourArea(cv2.convexHull(pts.astype("f")))
                / np.prod(data["factory"][i]["size"])
            )
        )
    if station and min(coverage) < 0.35:
        raise ValueError(f"单帧角点覆盖不足 {coverage}，调整标定架或改用多位姿模式")
    connected = {0}
    sets = [{r[0] for r in records[f]} for f in train]
    for _ in range(3):
        connected |= {j for i in connected for j in range(4) if sum({i, j} <= s for s in sets) >= 3}
    if not station and len(connected) < 4:
        raise ValueError("四路共视图未连通")
    F = poses(train)
    if (
        not station
        and np.max(np.ptp(F[:, :3, 3], axis=0)) < 0.05
        and np.max(Rotation.from_matrix(F[:, :3, :3] @ F[0, :3, :3].T).magnitude()) < 0.15
    ):
        raise ValueError("标定架与头环之间的相对运动不足")
    (K, A, B, fitted), training = fit(records, train, F, k, C, B, "learn" if learn_rig else "fixed")
    warnings = []
    if station:
        factory = candidate = None
        warnings.append(
            "Single capture, no holdout. Validate with an independent recording before use."
        )
    else:
        V = poses(test)
        _, factory = fit(records, test, V, k, C, B, "validate")
        _, candidate = fit(records, test, V, K, A, B, "validate")
    for i, v in enumerate(K):
        angle = np.linspace(0, np.pi / 2, 256)
        if (
            min(v[:2]) <= 0
            or np.min(1 + sum((3 + 2 * j) * d * angle ** (2 * j + 2) for j, d in enumerate(v[4:])))
            <= 0
        ):
            warnings.append(f"cam_{i} invalid focal length or non-monotonic KB4 within 90 degrees")
        if (
            coverage[i] < 0.5
            or not station
            and candidate[str(i)]["rms_px"] >= factory[str(i)]["rms_px"]
        ):
            warnings.append(f"cam_{i} coverage below 50% or no validation improvement")
    report = {
        "grid": data["grid"],
        "backend": BACKEND,
        "source": data["source"],
        "device": data["device"],
        "train": original_train,
        "holdout": original_test,
        "independent_boards": free,
        "shared_timestamps": edges,
        "hull_fraction": coverage,
        "training": training,
        "factory": factory,
        "candidate": candidate,
        "warnings": warnings,
        "baseline_mm": [float(np.linalg.norm(t[:3, 3]) * 1000) for t in A],
    }
    out.mkdir(parents=True, exist_ok=False)
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    (out / "candidate.yaml").write_text(yaml.safe_dump(camera_file(data, K, A), sort_keys=False))
    if free:
        (out / "board_diagnostics.json").write_text(
            json.dumps(summarize_boards(train, fitted), indent=2)
        )
    else:
        (out / "rig.json").write_text(
            json.dumps({"grid": data["grid"], "T_board0_from_board_m": B.tolist()}, indent=2)
        )
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("observations", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--rig", type=Path)
    group.add_argument("--learn-rig", action="store_true")
    ap.add_argument("--station", action="store_true")
    a = ap.parse_args()
    print(
        json.dumps(
            solve(
                json.loads(a.observations.read_text()),
                a.out,
                json.loads(a.rig.read_text()) if a.rig else None,
                a.station,
                a.learn_rig,
            ),
            indent=2,
        )
    )

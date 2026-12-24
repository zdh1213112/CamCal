"""Initialize mixed rigs from synchronized observations and refine with the common solver."""

from itertools import combinations

import numpy as np
from scipy.spatial.transform import Rotation

from .angular import angular_errors
from .bundle import adjust, check_graph
from .geometry import average, lens_matrix, lens_vector
from .intrinsics import backend, report_parameters, rms
from .selection import distinct_count, pose_ids


def symmetries(board):
    """The same unlabelled checkerboard may be indexed from different corners."""
    if board["pattern_type"] != "chessboard":
        return np.eye(4)[None]
    cols, rows = board["squares_horizontal"], board["squares_vertical"]
    center = np.array([cols - 1, rows - 1, 0]) * board["square_length"] / 2
    count = 4 if cols == rows else 2
    F = np.tile(np.eye(4), (count, 1, 1))
    F[:, :3, :3] = Rotation.from_euler(
        "z", np.arange(count) * 360 / count, degrees=True
    ).as_matrix()
    F[:, :3, 3] = center - F[:, :3, :3] @ center
    return F


def distance(A, B):
    # Chordal rotation distance scaled to ~9 degrees, translation to 10 cm.
    r = np.linalg.norm(A[..., :3, :3] - B[..., :3, :3], axis=(-2, -1))
    t = np.linalg.norm(A[..., :3, 3] - B[..., :3, 3], axis=-1)
    return np.hypot(r / 0.22, t / 0.1)


def pair_pose(left, right, F):
    keys = sorted(left.keys() & right.keys())
    if len({k[0] for k in keys}) < 3:
        return None
    candidates = np.array([right[k][1] @ F @ np.linalg.inv(left[k][1]) for k in keys])
    # At most 128 seed frames. Score every possible corner ordering on each.
    seeds = candidates[:: max(1, (len(keys) + 127) // 128)].reshape(-1, 4, 4)

    def score(seed):
        err = distance(candidates, seed).min(axis=1)
        return np.minimum(err, 1.0).sum()

    best = min(seeds, key=score)
    for _ in range(2):
        err = distance(candidates, best)
        hits = err.min(axis=1) < 1.0
        nb = len({k[0] for k, ok in zip(keys, hits) if ok})
        if nb < 3 or hits.mean() < 0.5:
            return None
        best = average(candidates[np.arange(len(keys)), err.argmin(axis=1)][hits])
    return best, [k for k, ok in zip(keys, hits) if ok]


def initialize(observations, reference, F, sizes):
    edges = []
    poses = {
        name: pose_ids([v for v, _ in rows.values()], sizes[name])
        for name, rows in observations.items()
    }
    for a, b in combinations(observations, 2):
        pair = pair_pose(observations[a], observations[b], F)
        if pair:
            T, common = pair
            if any(count_distinct_shared(poses[name], common) < 3 for name in (a, b)):
                continue
            n = len({k[0] for k in common})
            edges.append((n, a, b, T))
    transforms = {reference: np.eye(4)}
    while len(transforms) < len(observations):
        crossing = [e for e in edges if (e[1] in transforms) != (e[2] in transforms)]
        if not crossing:
            missing = sorted(set(observations) - set(transforms))
            raise ValueError(
                f"共视不足或位姿不一致，无法连接 {missing}。检查同步、板尺寸及至少 3 个不同姿态的同帧同板观测"
            )
        _, a, b, T = max(crossing, key=lambda e: e[0])
        if a in transforms:
            transforms[b] = T @ transforms[a]
        else:
            transforms[a] = np.linalg.inv(T) @ transforms[b]
    return transforms, [{"source": a, "target": b, "inlier_frames": n} for n, a, b, _ in edges]


def count_distinct_shared(poses, common):
    shared = {}
    for stamp, face in common:
        shared.setdefault(stamp, {})[face] = poses[stamp][face]
    return distinct_count(shared)


def aligned_groups(observations, transforms, F, *, validation=False):
    """Express each observation in a shared local panel coordinate system."""
    groups = {}
    for name, by_key in observations.items():
        inv = np.linalg.inv(transforms[name])
        for key, (v, T) in by_key.items():
            groups.setdefault(key, []).append((name, v, inv @ T @ F))
    for key, items in sorted(groups.items()):
        if len(items) < 2 and not validation:
            continue
        options = np.stack([item[2] for item in items])
        # Ignore a grossly inconsistent camera pose, e.g. a dropped video frame.
        anchor = min(
            options[:, 0], key=lambda T: np.minimum(distance(options, T).min(axis=1), 1).sum()
        )
        distances = distance(options, anchor)
        poses = []
        rows = []
        for (name, v, choices), errors in zip(items, distances):
            j = errors.argmin()
            if errors[j] > 1 and not validation:
                continue
            poses.append(choices[j])
            points = (v.points - F[j, :3, 3]) @ F[j, :3, :3]
            rows.append((name, points, v, F[j]))
        if len(rows) >= 2 or validation:
            yield key, average(np.stack(poses)), rows


def calibrate_rig(solutions, reference=None, *, fix_intrinsics=False):
    return solve_rig(solutions, reference, fix_intrinsics=fix_intrinsics)[0]


def solve_rig(solutions, reference=None, *, fix_intrinsics=False):
    if len(solutions) < 2:
        raise ValueError("rig 至少需要两路相机")
    reference = reference or min(solutions)
    if reference not in solutions:
        raise ValueError(f"参考相机不存在 {reference}")
    names = [reference] + sorted(set(solutions) - {reference})
    board = solutions[reference][0]["board"]
    observations = {}
    models = []
    lenses = []
    for name in names:
        report, views, poses = solutions[name]
        if report["board"] != board:
            raise ValueError("所有相机必须使用同一标定板规格")
        models.append(report["model"])
        lenses.append(lens_vector(report["K"], report["D"]))
        observations[name] = {v.shared_key: (v, poses[v.key]) for v in views}
        if len(observations[name]) != len(views):
            raise ValueError(f"{name} 同一个时间戳有重复的板面观测")
    F = symmetries(board)
    sizes = {name: row[0]["image_size"] for name, row in solutions.items()}
    T, edges = initialize(observations, reference, F, sizes)
    ids = {name: i for i, name in enumerate(names)}
    records, seeds, links = {}, {}, {}
    matches = []
    for key, pose, rows in aligned_groups(observations, T, F):
        frame, face = key
        seeds[key] = pose
        records[key] = []
        for name, p, v, orientation in rows:
            records[key].append((ids[name], 0, p, v.pixels))
            links[name, v.key] = (key, np.linalg.inv(orientation))
        matches.append({"frame": frame, "face": face, "cameras": [r[0] for r in rows]})
    shared = set(records)
    # Count timestamps, not boards, after dropping inconsistent matches.
    counts = check_graph(records, list(records), 3, len(names))
    # A sighting with no reliable partner can still constrain its own lens.
    # Give it a separate pose so it cannot impose any camera-to-camera constraint.
    for name, by_key in observations.items():
        for (frame, face), (v, pose) in by_key.items():
            if (name, v.key) in links:
                continue
            key = (frame, face, name)
            records[key] = [(ids[name], 0, v.points, v.pixels)]
            seeds[key] = np.linalg.inv(T[name]) @ pose
            links[name, v.key] = (key, np.eye(4))

    keys = list(records)
    solver = backend()
    (lenses, matrices, _, panels), _ = adjust(
        records,
        keys,
        [seeds[key] for key in keys],
        lenses,
        np.array([T[name] for name in names]),
        np.eye(4)[None],
        models,
        backend=solver,
        mode="extrinsics" if fix_intrinsics else "fixed",
    )
    panel_poses = dict(zip(keys, panels))
    cameras, reports = {}, {}
    warnings = []
    shared_errors = []
    for name, M, k in zip(names, matrices, lenses):
        initial, views, _ = solutions[name]
        poses = {}
        for v in views:
            key, orientation = links[name, v.key]
            poses[v.key] = M @ panel_poses[key] @ orientation
        K, D = lens_matrix(k), k[4:]
        report, per_view = report_parameters(initial, views, K, D, poses)
        report.update(stage="rig", backend=solver, mono_rms_px=initial["rms"])
        reports[name] = report
        common = [(v, err) for v, err in zip(views, per_view) if links[name, v.key][0] in shared]
        e = np.concatenate([err for _, err in common])
        shared_errors.append(e)
        camera = {field: report[field] for field in ("model", "image_size", "K", "D")}
        if camera["model"] == "fisheye":
            pixels = np.vstack([v.pixels for v, _ in common])
            camera["angular_errors"] = angular_errors(k, pixels, e)
        camera.update(
            T_cam_from_ref=M.tolist(),
            rms_px=rms(e),
            p95_px=float(np.percentile(e, 95)),
            points=len(e),
        )
        cameras[name] = camera
        if rms(e) > max(1.0, 2 * initial["rms"]):
            warnings.append(f"{name} 共视重投影误差较大，请检查同步和检测图")
        warnings.extend(f"{name} {w}" for w in report["warnings"])
    errors = np.concatenate(shared_errors)
    return {
        "reference": reference,
        "translation_unit": "m",
        "intrinsics_fixed": fix_intrinsics,
        "independent_boards": True,
        "backend": solver,
        "board": board,
        "cameras": cameras,
        "rms_px": rms(errors),
        "p95_px": float(np.percentile(errors, 95)),
        "shared_frames": len({m["frame"] for m in matches}),
        "initialization_edges": edges,
        "shared_timestamps": [
            {"source": names[i], "target": names[j], "frames": count}
            for (i, j), count in sorted(counts.items())
        ],
        "matches": matches,
        "warnings": warnings,
    }, reports

"""Common multi-camera adjustment, with one independent pose per (time, face)."""

import itertools

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from .angular import angular_errors
from .geometry import pack, project_lens, transform, unpack


def check_graph(records, keys, minimum, camera_count):
    # Multiple boards in one capture must not count as multiple timestamps.
    edges = {}
    for key in keys:
        cams = {row[0] for row in records[key]}
        for i in cams:
            for j in cams:
                if i < j:
                    edges.setdefault((i, j), set()).add(key[0] if isinstance(key, tuple) else key)
    reached = {0}
    for _ in range(camera_count - 1):
        for edge, seen in edges.items():
            if len(seen) >= minimum and reached.intersection(edge):
                reached.update(edge)
    if len(reached) < camera_count:
        raise ValueError("同帧同板共视不足，无法连接全部相机。请让相邻相机同时看到同一块板。")
    return {edge: len(seen) for edge, seen in edges.items()}


def adjust(
    records,
    frames,
    F,
    k,
    C,
    B,
    models,
    *,
    backend,
    mode="fixed",
    factory_prior=False,
    reference_lenses=None,
):
    """Solve labelled observations in metres. Camera zero fixes the reference frame.

    fixed/learn refer to relative target geometry. With independent faces, B consists
    of one identity and each (time, face) is its own observation key. Validation
    fixes the lenses and camera transforms. Extrinsics-only keeps the lenses fixed.
    """
    n = len(C)
    if mode not in ("fixed", "learn", "validate", "extrinsics"):
        raise ValueError(f"Unknown fit mode {mode}")
    if len(k) != n or len(models) != n or not n or len(F) != len(frames):
        raise ValueError("相机数量、镜头模型或位姿数量不匹配")
    k = [np.asarray(row, dtype=float).ravel() for row in k]
    sizes = {"fisheye": 8, "pinhole": 9}
    if any(len(v) != sizes.get(m) for v, m in zip(k, models)):
        raise ValueError("相机模型和参数数量不匹配")
    vary_intrinsics = mode in ("fixed", "learn")
    vary_cameras = mode != "validate"
    learn = mode == "learn"
    # Only the EGO reader has a measured KB4 factory prior.
    sigma = None
    if vary_intrinsics and factory_prior:
        if any(m != "fisheye" for m in models):
            raise ValueError("出厂先验仅适用于 KB4")
        sigma = np.tile([50, 50, 40, 40, 0.1, 0.08, 0.04, 0.02], n)
    starts = np.cumsum([0] + [len(v) for v in k])
    lens_end = starts[-1] if vary_intrinsics else 0
    cam_end = lens_end + 6 * (n - 1) * vary_cameras
    board_end = cam_end + 6 * (len(B) - 1) * learn
    rows = [(i, c, b, p, q) for i, f in enumerate(frames) for c, b, p, q in records[f]]
    if not rows or {row[1] for row in rows} != set(range(n)):
        raise ValueError("存在没有可用标定板观测的相机")
    f, c, b = np.repeat(np.array([r[:3] for r in rows]), [len(r[3]) for r in rows], axis=0).T
    p, q = [np.vstack([r[i] for r in rows]) for i in (3, 4)]
    masks = [np.where(c == i)[0] for i in range(n)]

    def decode(x):
        lenses = [x[a:z] for a, z in itertools.pairwise(starts)] if vary_intrinsics else k
        cam = C
        if cam_end > lens_end:
            cam = np.concatenate([C[:1], unpack(x[lens_end:cam_end].reshape(-1, 6))])
        board = B
        if board_end > cam_end:
            board = np.concatenate([B[:1], unpack(x[cam_end:board_end].reshape(-1, 6))])
        return lenses, cam, board, unpack(x[board_end:].reshape(-1, 6))

    def reprojection(x):
        intr, cam, board, pose = decode(x)
        xyz = transform(cam[c], transform(pose[f], transform(board[b], p)))
        errors = np.empty_like(q, dtype=float)
        for i, idx in enumerate(masks):
            errors[idx] = project_lens(models[i], intr[i], xyz[idx]) - q[idx]
        return errors

    if backend == "ceres":
        from .ceres_backend import optimize

        solution = optimize(rows, (k, C, B, F), models, vary_intrinsics, vary_cameras, learn, sigma)
    elif backend == "scipy":
        x0 = np.concatenate(
            [
                *(k if vary_intrinsics else []),
                *[pack(t) for t in C[1:] if vary_cameras],
                *[pack(t) for t in B[1:] if learn],
                *[pack(t) for t in F],
            ]
        )
        S = lil_matrix(
            (2 * len(p) + (len(sigma) if sigma is not None else 0), len(x0)), dtype=np.int8
        )
        j = 0
        for fi, ci, bi, pts, _ in rows:
            sl = slice(j, j + 2 * len(pts))
            S[sl, board_end + 6 * fi : board_end + 6 * (fi + 1)] = 1
            if vary_intrinsics:
                S[sl, starts[ci] : starts[ci + 1]] = 1
            if vary_cameras and ci:
                S[sl, lens_end + 6 * (ci - 1) : lens_end + 6 * ci] = 1
            if learn and bi:
                S[sl, cam_end + 6 * (bi - 1) : cam_end + 6 * bi] = 1
            j = sl.stop
        if sigma is not None:
            S[j:, :lens_end] = np.eye(lens_end)

        def residual(x):
            err = reprojection(x).ravel()
            if sigma is None:
                return err
            return np.r_[err, (x[:lens_end] - x0[:lens_end]) / sigma]

        out = least_squares(
            residual,
            x0,
            jac_sparsity=S.tocsr(),
            x_scale="jac",
            loss="soft_l1",
            ftol=1e-7,
            max_nfev=100,
            tr_options={"atol": 1e-9, "btol": 1e-9, "maxiter": 600},
        )
        if not out.success:
            raise RuntimeError(out.message)
        solution = out.x
    else:
        raise ValueError("请选择 ceres 或 scipy 求解器")
    e = np.linalg.norm(reprojection(solution), axis=1)
    fitted = decode(solution)
    if not np.isfinite(e).all() or any(min(v[:2]) <= 0 for v in fitted[0]):
        raise ValueError("联合优化给出了无效的焦距或投影，请检查采集数据")
    stats = {
        str(i): {
            "corners": int(sum(c == i)),
            "rms_px": float(np.sqrt(np.mean(e[c == i] ** 2))),
            "p95_px": float(np.percentile(e[c == i], 95)),
        }
        for i in range(n)
    }
    for i, idx in enumerate(masks):
        errors = e[idx]
        cutoff = max(1.0, float(4 * np.quantile(errors, 0.75)))
        stats[str(i)].update(
            outlier_cutoff_px=cutoff,
            suspects=int(sum(errors > cutoff)),
            histogram_px=np.histogram(errors, [0, 0.25, 0.5, 1, 2, 4, np.inf])[0].tolist(),
        )
        if models[i] == "fisheye":
            stats[str(i)]["angular_errors"] = angular_errors(fitted[0][i], q[idx], errors)
            if reference_lenses is not None:
                stats[str(i)]["reference_angles"] = angular_errors(
                    reference_lenses[i], q[idx], errors
                )
    return fitted, stats

"""Run two independent Gazebo passes. No recordings or precomputed 2D points are used."""

import argparse
import copy
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from camcal.fixture import Detector, configuration
from ego_calibration import ROOT
from ego_calibration.evaluate import evaluate, parameters
from ego_calibration.solve import solve
from gazebo.scene import ASSET, GZ


def initial(truth):
    # Deliberately perturb all lenses, and all but the gauge camera's rigid pose.
    prior = copy.deepcopy(truth)
    for c, cam in enumerate(prior):
        sign = (-1) ** c
        cam["kb"] = (
            np.array(cam["kb"])
            + sign * np.array([3, -2, 1.5, -1, 0.001, -0.0003, 0.00016, -0.00004])
        ).tolist()
        if c:
            T = np.array(cam["T"])
            T[:3, :3] = (
                Rotation.from_rotvec(sign * np.array([0.001, -0.0018, 0.0008])).as_matrix()
                @ T[:3, :3]
            )
            T[:3, 3] += sign * np.array([0.001, -0.0006, 0.0004])
            cam["T"] = T.tolist()
    return prior


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False))


def preview(ims, hits):
    out = np.full((880, 1280, 3), (34, 27, 21), np.uint8)
    for c, label in enumerate(["FRONT LEFT", "FRONT RIGHT", "RIGHT SIDE", "LEFT SIDE"]):
        x = (c % 2) * 640
        y = (c // 2) * 440
        thumb = cv2.cvtColor(
            cv2.resize(ims[c], (640, 400), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR
        )
        for _, cam, b, _, points in hits:
            if cam != c:
                continue
            for point in points:
                pt = tuple(
                    np.rint(np.array(point) * [640 / ims.shape[2], 400 / ims.shape[1]]).astype(int)
                )
                color = [
                    (120, 255, 85),
                    (255, 193, 30),
                    (50, 164, 255),
                    (211, 100, 250),
                    (50, 244, 252),
                ][b]
                cv2.drawMarker(thumb, pt, color, cv2.MARKER_CROSS, 5, 1, cv2.LINE_AA)
        out[y + 40 : y + 440, x : x + 640] = thumb
        cv2.putText(
            out,
            f"cam_{c}   {label}",
            (x + 18, y + 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (245, 230, 206),
            1,
            cv2.LINE_AA,
        )
    return out


def replay_frame(observers, views, run, step, us, model):
    left = np.full((880, 680, 3), (34, 27, 21), np.uint8)
    left[40:440] = observers[0, 7:407]
    left[480:880] = observers[1, 7:407]
    for label, y in [
        (f"GAZEBO    /    {run.upper()}   {step + 1:02d}     {us / 1e6:.2f} s", 27),
        ("SIMULATION    /    " + model, 467),
    ]:
        cv2.putText(
            left, label, (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (245, 230, 206), 1, cv2.LINE_AA
        )
    return np.hstack((left, views))


def encode(cache, out, run):
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-framerate",
            "5",
            "-i",
            str(cache / "%d.jpg"),
            "-vcodec",
            "libx264",
            "-threads",
            "4",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "16",
            "-movflags",
            "+faststart",
            str(cache / "replay.mp4"),
        ],
        check=True,
    )
    (cache / "replay.mp4").replace(out / (run + ".mp4"))


def acquire(out, run, prior, model):
    trajectory = ASSET / (run + ".txt")
    path = np.loadtxt(trajectory, ndmin=2)
    grid = configuration()
    detector = Detector(grid)
    rows, frames, poses = [], [], []
    folder = out / run
    folder.mkdir(exist_ok=True)
    ready = folder / "observations.json"
    if ready.exists():
        return json.loads(ready.read_text())
    cache = folder / "steps"
    cache.mkdir(exist_ok=True)
    while (chunk := cache / f"{len(frames)}.json").exists():
        frame, xyz, hits = json.loads(chunk.read_text())
        frames.append(frame)
        poses.append(xyz)
        rows.extend(hits)
    start = len(frames)
    w, h = prior[0]["size"]
    if any(cam["size"] != [w, h] for cam in prior):
        raise ValueError("This transport requires equal image sizes")
    with (
        tempfile.TemporaryDirectory(prefix="ego_gz_") as tmp,
        (out / (run + ".log")).open("a") as log,
    ):
        slot = Path(tmp) / "frame"
        if start:
            trajectory = Path(tmp) / "remaining.txt"
            np.savetxt(trajectory, path[start:])
        env = dict(
            os.environ,
            IGN_PARTITION="ego_cal_" + str(os.getpid()),
            EGO_GZ_FEED=tmp,
            EGO_GZ_PREVIEW="1",
            EGO_GZ_TRAJECTORY=str(trajectory),
        )
        env.pop("EGO_GZ_MANUAL", None)
        cmd = [
            "bash",
            str(GZ / "launch.sh"),
            "-s",
            "-v",
            "2",
            "--iterations",
            str(len(path) - start),
        ]
        proc = subprocess.Popen(
            cmd if start < len(path) else ["true"],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            for f, expected in enumerate(path[start:], start):
                until = time.monotonic() + 90
                while not slot.exists():
                    if proc.poll() is not None or time.monotonic() > until:
                        raise RuntimeError(f"Gazebo stopped before step {f}. See {log.name}")
                    time.sleep(0.015)
                with slot.open("rb") as fp:
                    tick, us, *xyz = fp.readline().decode().split()
                    observers = np.fromfile(fp, dtype=np.uint8, count=2 * 415 * 680 * 3).reshape(
                        2, 415, 680, 3
                    )
                    ims = np.fromfile(fp, dtype=np.uint8).reshape(4, h, w)
                slot.unlink()
                state = np.array(xyz, float)
                # Verify the sensor frame actually followed the commanded 6-DOF body motion.
                delta = Rotation.from_euler("xyz", state[3:]).inv() * Rotation.from_euler(
                    "xyz", expected[3:]
                )
                if (
                    int(tick) != f - start
                    or np.linalg.norm(state[:3] - expected[:3]) > 2e-5
                    or delta.magnitude() > 3e-5
                ):
                    raise ValueError(f"Gazebo pose mismatch at step {f}: {state} vs {expected}")
                us = int(us) + (poses[start - 1][0] if start else 0)
                if frames and int(us) <= frames[-1][1]:
                    raise ValueError("Non-increasing simulation timestamp")
                frames.append([f] + [int(us)] * 4)
                poses.append([int(us)] + state.tolist())
                hits = [[f, c, *hit] for c, im in enumerate(ims) for hit in detector.detect(im)]
                rows.extend(hits)
                views = preview(ims, hits)
                if not cv2.imwrite(
                    str(cache / f"{f}.jpg"), replay_frame(observers, views, run, f, us, model)
                ):
                    raise OSError("Failed to save replay")
                if f == 0:
                    if run == "train":
                        for name in ("head.png", "scene.png"):
                            shutil.copyfile(Path(tmp) / name, out / name)
                    cv2.imwrite(str(out / (run + "_views.png")), views)
                (cache / "pending").write_text(json.dumps([frames[-1], poses[-1], hits]))
                (cache / "pending").replace(cache / f"{f}.json")
                print(
                    run,
                    f + 1,
                    "/",
                    len(path),
                    "time_us",
                    us,
                    "corners",
                    sum(len(r[3]) for r in hits),
                    flush=True,
                )
            if proc.wait(timeout=25) != 0:
                raise RuntimeError(f"Gazebo exit {proc.returncode}, see {log.name}")
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
    data = {
        "source": f"gazebo://ego_lab/{model}/{run}",
        "device": {"name": "VIRTUAL_EGO_4B"},
        "grid": grid,
        "boards": 5,
        "factory": prior,
        "frames": frames,
        "hits": rows,
    }
    encode(cache, out, run)
    np.savetxt(
        folder / "head_poses.csv",
        poses,
        delimiter=",",
        header="sim_us,x_m,y_m,z_m,roll,pitch,yaw",
        comments="",
    )
    (folder / "pending").write_text(json.dumps(data))
    (folder / "pending").replace(ready)
    for f in range(len(frames)):
        (cache / f"{f}.json").unlink()
        (cache / f"{f}.jpg").unlink()
    cache.rmdir()
    return data


def compare(out, truth, train, check):
    report = solve(train, out / "cal")
    config = yaml.safe_load((out / "cal/candidate.yaml").read_text())
    val, _ = evaluate(check, config, None)
    save(out / "comparison.json", val)
    k, T = parameters(config, check)
    true_k = np.array([c["kb"] for c in truth])
    true_T = np.array([c["T"] for c in truth])
    rot = np.rad2deg(
        Rotation.from_matrix(T[:, :3, :3] @ true_T[:, :3, :3].transpose(0, 2, 1)).magnitude()
    )
    trans = np.linalg.norm(T[:, :3, 3] - true_T[:, :3, 3], axis=1) * 1e3
    results = []
    for c in range(4):
        key = str(c)
        results.append(
            {
                "camera": "cam_" + key,
                "delta_kb": (k[c] - true_k[c]).tolist(),
                "translation_error_mm": float(trans[c]),
                "rotation_error_deg": float(rot[c]),
                "initial_rms": val["factory"][key]["rms_px"],
                "calibrated_rms": val["candidate"][key]["rms_px"],
                "p95": val["candidate"][key]["p95_px"],
                "coverage": report["hull_fraction"][c],
            }
        )
    summary = {
        "simulation_only": True,
        "train_frames": len(train["frames"]),
        "check_frames": len(check["frames"]),
        "cameras": results,
        "warnings": report["warnings"],
    }
    save(out / "truth_comparison.json", summary)
    lines = [
        "# Gazebo 四目验证",
        "",
        f"仿真专用。第一段 {len(train['frames'])} 组，{len(report['train'])} 组拟合、{len(report['holdout'])} 组留出。第二段 {len(check['frames'])} 组独立验证。输入初值已人为扰动，不能作为真实头环的测量结果。",
        "",
        "| 相机 | 初值 RMS px | 标定 RMS px | P95 px | 平移误差 mm | 旋转误差 ° | 训练覆盖率 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for v in results:
        lines.append(
            "| {camera} | {initial_rms:.3f} | {calibrated_rms:.3f} | {p95:.3f} | {translation_error_mm:.3f} | {rotation_error_deg:.4f} | {coverage:.1%} |".format(
                **v
            )
        )
    lines += [
        "",
        "cam_0 为固定参考。表内 RMS 和 P95 来自独立验证段，位姿误差相对渲染真值，平移按变换的平移分量计算。",
        *report["warnings"],
        "",
        "[第一段回放](train.mp4) · [独立验证回放](check.mp4) · [内外参误差](truth_comparison.json) · [仿真候选参数](cal/candidate.yaml)",
        "",
        "视频以四分之一仿真速度播放。画面上方为仿真时间，十字为检测到的交点。各板位姿独立估计。",
        "",
        "![Gazebo](scene.png)",
        "![鱼眼交点](train_views.png)",
    ]
    (out / "README.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:10]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out", type=Path, default=ROOT / "runs" / datetime.now().strftime("gazebo_%Y%m%d_%H%M%S")
    )
    ap.add_argument(
        "--resume", type=Path, help="resume an interrupted acquisition in this directory"
    )
    args = ap.parse_args()
    out = (args.resume or args.out).resolve()
    if (
        not (ASSET / "rig.json").exists()
        or not (GZ / "ego_charuco.sdf").exists()
        or not (ROOT / ".deps/gzbuild/libego_kb4.so").exists()
    ):
        ap.error("Run bash gazebo/setup.sh first")
    rig = json.loads((ASSET / "rig.json").read_text())
    model = rig.get("model", "tn2610")
    if not shutil.which("ffmpeg"):
        raise RuntimeError("回放导出需要 ffmpeg")
    # Prevent a resumed job from mixing hits from different trajectories or scenes.
    files = [
        GZ / "ego_charuco.sdf",
        GZ / "ego_kb4.cc",
        ASSET / "train.txt",
        ASSET / "check.txt",
        ASSET / "lenses.txt",
        ROOT / "camcal/fixture.py",
        ROOT / "boards/charuco_five.yaml",
        Path(__file__).resolve(),
        *sorted(ASSET.glob("*/face.*")),
        *sorted(ASSET.glob("*/model.sdf")),
    ]
    rig["assets"] = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files
    }
    if args.resume:
        if rig != json.loads((out / "simulation_truth.json").read_text()) or (out / "cal").exists():
            raise ValueError("Cannot resume with a changed rig or an existing calibration")
    else:
        out.mkdir(parents=True, exist_ok=False)
        save(out / "simulation_truth.json", rig)
    print(out, flush=True)
    cv2.setNumThreads(4)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    prior = initial(rig["truth"])
    train = acquire(out, "train", prior, model)
    check = acquire(out, "check", prior, model)
    compare(out, rig["truth"], train, check)
    print(out)


if __name__ == "__main__":
    main()

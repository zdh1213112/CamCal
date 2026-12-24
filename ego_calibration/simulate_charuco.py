"""Image-level KB4 simulation for the 420 mm fixture, without writing camera videos."""

import argparse
import copy
import tempfile
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from camcal.fixture import OFFSETS, Detector, charuco, configuration
from ego_calibration.demo import demo_cameras
from ego_calibration.evaluate import parameters
from ego_calibration.solve import solve


def fixture(angle=65):
    """Rotations and centres in metres, relative to the centre of panel 0."""
    for axis, sign in [(0, 0), (0, -1), (0, 1), (1, -1), (1, 1)]:
        rotation = Rotation.from_euler(
            "yx"[axis], angle * sign * (1 - 2 * axis), degrees=True
        ).as_matrix()
        direction = np.eye(3)[axis] * sign
        yield rotation, 0.220 * direction + rotation @ (0.210 * direction)


def rays_for(cam):
    """Invert the KB4 radial polynomial via a sampled lookup, independent of the fitter."""
    w, h = cam["size"]
    fx, fy, cx, cy, *d = cam["kb"]
    y, x = np.indices((h, w), dtype=np.float32)
    x, y = (x - cx) / fx, (y - cy) / fy
    radius = np.hypot(x, y)
    angles = np.linspace(0, 1.85, 8193)
    radii = angles + sum(k * angles ** (3 + 2 * i) for i, k in enumerate(d))
    assert np.all(np.diff(radii) > 0) and radii[-1] > radius.max()
    theta = np.interp(radius, radii, angles).astype(np.float32)
    s = np.sin(theta) / np.maximum(radius, 1e-9)
    return np.dstack((x * s, y * s, np.cos(theta)))


def render(cam, rays, panels):
    """Intersect each pixel ray with all five physical planes, keeping the nearest hit."""
    T = np.array(cam["T"])
    depth = np.full(rays.shape[:2], np.inf, np.float32)
    frame = np.full(depth.shape, 115, np.uint8)
    for R, t, pattern in panels:
        axes = T[:3, :3] @ R
        center = axes.T @ (T[:3, :3] @ t + T[:3, 3])
        if center[2] <= 0:
            continue
        local = cv2.transform(rays, axes.T.astype(np.float32))
        u, v, z = cv2.split(local)
        dist = center[2] / np.maximum(z, 1e-6)
        u = u * dist - center[0]
        v = v * dist - center[1]
        mask = (dist < depth) & (z > 0) & (np.abs(u) < 0.21) & (np.abs(v) < 0.21)
        depth[mask] = dist[mask]
        # 1400 pixels over the 400 mm active area, plus 35 pixels margin.
        ix = np.clip(((u[mask] + 0.21) * 3500).astype(int), 0, 1469)
        iy = np.clip(((v[mask] + 0.21) * 3500).astype(int), 0, 1469)
        frame[mask] = pattern[iy, ix]
    return cv2.GaussianBlur(frame, (5, 5), 0.85)


def simulate(frames=1, distance=0.40, angle=65, seed=420, write_frame=None):
    truth = demo_cameras()
    patterns = [
        np.pad(charuco(i).generateImage((1400, 1400), marginSize=0), 35, constant_values=255)
        for i in OFFSETS
    ]
    grid = configuration()
    detector = Detector(grid)
    hits = []
    poses = []
    rng = np.random.default_rng(seed)
    for f in range(frames):
        rot = Rotation.from_rotvec(rng.uniform(-0.18, 0.18, 3)).as_matrix() if f else np.eye(3)
        offset = np.array([0.05, 0, distance])
        if f:
            offset += rng.uniform(-0.055, 0.055, 3)
        scene = []
        for j, (R, t) in enumerate(fixture(angle)):
            if f and j:
                R = R @ Rotation.from_rotvec(rng.normal(0, 0.025, 3)).as_matrix()
                t = t + rng.normal(0, 0.003, 3)
            scene.append((rot @ R, rot @ t + offset, patterns[j]))
        poses.append(scene)
    for c, cam in enumerate(truth):
        rays = rays_for(cam)
        for f, panels in enumerate(poses):
            im = render(cam, rays, panels)
            if write_frame is not None:
                write_frame(c, im)
            else:
                hits.extend([f, c, *row] for row in detector.detect(im))
    prior = copy.deepcopy(truth)
    for c, cam in enumerate(prior):
        cam["kb"][0] += 3
        cam["kb"][1] -= 2
        if c:
            cam["T"][0][3] += 0.001
    data = {
        "boards": 5,
        "grid": grid,
        "factory": prior,
        "device": {},
        "source": "simulated KB4 images",
        "hits": hits,
    }
    return data, truth


def counts(data):
    result = np.zeros((4, 5), int)
    for f, c, b, ids, _ in data["hits"]:
        if f == 0:
            result[c, b] = len(ids)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--distance-mm", type=float, default=400)
    ap.add_argument("--angle", type=float, default=65)
    a = ap.parse_args()
    data, truth = simulate(a.frames, a.distance_mm * 0.001, a.angle)
    print("First frame intersection counts per camera / board:", counts(data), sep="\n", flush=True)
    with tempfile.TemporaryDirectory() as work:
        out = Path(work) / "cal"
        r = solve(data, out, station=a.frames == 1)
        k, T = parameters(yaml.safe_load((out / "candidate.yaml").read_text()), data)
        target = np.array([c["T"] for c in truth])
        print(
            "Translation error (mm)", np.linalg.norm(T[:, :3, 3] - target[:, :3, 3], axis=1) * 1000
        )
        print(
            "Rotation error (degrees)",
            np.rad2deg(
                Rotation.from_matrix(
                    T[:, :3, :3] @ target[:, :3, :3].transpose(0, 2, 1)
                ).magnitude()
            ),
        )
        print("Focal error (px)", k[:, :2] - np.array([c["kb"][:2] for c in truth]))
        print("Coverage", r["hull_fraction"])
        for key in ("training", "factory", "candidate"):
            if r[key]:
                print(key, "RMS (px)", [round(row["rms_px"], 4) for row in r[key].values()])


if __name__ == "__main__":
    main()

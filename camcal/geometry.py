"""Shared projection and pose geometry. Adapted from ego-apriltag, see licenses/ego-apriltag.txt."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


@dataclass
class Camera:
    id: str
    K: np.ndarray
    D: np.ndarray
    R: np.ndarray  # cam_0 -> this camera
    t: np.ndarray  # cam_0 -> this camera, meters
    width: int = 1920
    height: int = 1200

    @property
    def center(self):
        return -self.R.T @ self.t

    def project(self, points):
        """KB projection, supporting rays near/beyond 90 degrees."""
        return project_kb4(lens_vector(self.K, self.D), np.asarray(points, dtype=float))

    def unproject(self, pixels):
        xy = (np.asarray(pixels, dtype=float) - self.K[:2, 2]) / [self.K[0, 0], self.K[1, 1]]
        radius = np.linalg.norm(xy, axis=-1)
        theta = radius.copy()
        for _ in range(25):
            value, derivative = theta.copy(), np.ones_like(theta)
            for index, coefficient in enumerate(self.D):
                power = 2 * index + 3
                value += coefficient * theta**power
                derivative += power * coefficient * theta ** (power - 1)
            update = (value - radius) / derivative
            theta = np.clip(theta - update, 0, np.pi - 1e-5)
            if np.max(np.abs(update)) < 1e-12:
                break
        scale = np.divide(np.sin(theta), radius, out=np.ones_like(radius), where=radius > 1e-12)
        return np.concatenate((xy * scale[..., None], np.cos(theta)[..., None]), axis=-1)


def look_at(direction):
    z = np.asarray(direction) / np.linalg.norm(direction)
    up = np.array([0.0, 1.0, 0.0])
    if abs(np.dot(up, z)) > 0.95:
        up = np.array([1.0, 0.0, 0.0])
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.array([x, y, z])


def pack(T):
    return np.r_[Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]]


def unpack(x):
    T = np.broadcast_to(np.eye(4), (len(x), 4, 4)).copy()
    T[:, :3, :3] = Rotation.from_rotvec(x[:, :3]).as_matrix()
    T[:, :3, 3] = x[:, 3:]
    return T


def transform(T, p):
    return np.einsum("nij,nj->ni", T[:, :3, :3], p) + T[:, :3, 3]


def project_kb4(k, p):
    """KB4 with either one lens or per-point parameters, including oblique rays."""
    r = np.linalg.norm(p[..., :2], axis=-1)
    a = np.arctan2(r, p[..., 2])
    u = a * a
    d = a * (1 + u * (k[..., 4] + u * (k[..., 5] + u * (k[..., 6] + u * k[..., 7]))))
    return k[..., 2:4] + k[..., :2] * p[..., :2] * (d / np.maximum(r, 1e-12))[..., None]


def lens_vector(K, D):
    K = np.asarray(K, float)
    return np.r_[K[0, 0], K[1, 1], K[:2, 2], np.ravel(D)]


def lens_matrix(k):
    return np.array([[k[0], 0, k[2]], [0, k[1], k[3]], [0, 0, 1.0]])


def project_lens(model, k, xyz):
    if model == "fisheye":
        return project_kb4(k, xyz)
    if model != "pinhole":
        raise ValueError(f"未知镜头模型 {model}")
    return cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), lens_matrix(k), k[4:])[0].reshape(-1, 2)


def panel_pose(model, k, p, q, *, ransac_px=None):
    """PnP in the camera or a virtual pinhole looking towards a fisheye panel."""
    K, D, V = lens_matrix(k), k[4:], np.eye(3)
    if model == "fisheye":
        cam = Camera("local", K, D, np.eye(3), np.zeros(3))
        rays = cam.unproject(q)
        if not np.isfinite(rays).all() or np.linalg.norm(rays.mean(0)) < 1e-8:
            return None
        V = look_at(rays.mean(0))
        local = rays @ V.T
        if np.min(local[:, 2]) < 0.1:
            return None
        q, K, D = local[:, :2] / local[:, 2:], np.eye(3), None
        if ransac_px is not None:
            # This threshold only seeds PnP. Confirm outliers in original pixels.
            ransac_px /= min(k[:2])
    elif model != "pinhole":
        raise ValueError(f"未知镜头模型 {model}")
    try:
        if ransac_px is None:
            ok, r, t = cv2.solvePnP(p, q, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
        else:
            ok, r, t, _ = cv2.solvePnPRansac(
                p,
                q,
                K,
                D,
                iterationsCount=150,
                reprojectionError=ransac_px,
                confidence=0.999,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
    except cv2.error:
        return None
    if not ok or not np.isfinite(t).all() or not np.isfinite(r).all():
        return None
    R = cv2.Rodrigues(r)[0]
    if np.any(p @ R[2] + t[2, 0] <= 0):
        return None
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = V.T @ R, V.T @ t.ravel()
    return T


def estimate(k, p, q):
    T = panel_pose("fisheye", k, p, q)
    if T is None:
        return None
    err = np.linalg.norm(project_kb4(k, p @ T[:3, :3].T + T[:3, 3]) - q, axis=1)
    return T if np.max(err) < 12 else None


def average(poses):
    a = np.array(poses)
    T = np.eye(4)
    T[:3, :3] = Rotation.from_matrix(a[:, :3, :3]).mean().as_matrix()
    T[:3, 3] = np.median(a[:, :3, 3], axis=0)
    return T

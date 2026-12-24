"""Conservative, per-panel outlier checks for the five ChArUco faces."""

import numpy as np

from .fixture import corner_id, sufficient_geometry
from .geometry import estimate, panel_pose, project_lens

MIN_ERROR_PX = 3.0


def residuals(model, k, points, pixels, T):
    xyz = points @ T[:3, :3].T + T[:3, 3]
    return np.linalg.norm(project_lens(model, k, xyz) - pixels, axis=1)


def robust_pose(model, k, points, pixels):
    """Recover a pose only with broad support in the original camera image."""
    pose = panel_pose(model, k, points, pixels, ransac_px=MIN_ERROR_PX)
    if pose is None:
        return None
    errors = residuals(model, k, points, pixels, pose)
    keep = errors <= MIN_ERROR_PX
    if keep.mean() < 0.8 or not sufficient_geometry(points[keep]):
        return None
    return pose


def fisheye_seed(k, points, pixels):
    """Seed the pose only. Even a RANSAC seed retains every measured corner."""
    pose = estimate(k, points, pixels)
    if pose is None:
        pose = robust_pose("fisheye", k, points, pixels)
    return pose


def cutoff(errors):
    center = np.median(errors)
    mad = np.median(np.abs(errors - center))
    return max(MIN_ERROR_PX, float(center + 6 * 1.4826 * mad))


def screen_corners(model, k, points, pixels, errors):
    """Confirm an isolated residual twice. Never trim a panel into degeneracy."""
    suspect = errors > cutoff(errors)
    if not suspect.any():
        return None
    pose = robust_pose(model, k, points, pixels)
    if pose is None:
        return None
    proposed = residuals(model, k, points, pixels, pose)
    drop = suspect & (proposed > cutoff(proposed))
    keep = ~drop
    if not drop.any() or keep.mean() < 0.8 or not sufficient_geometry(points[keep]):
        return None
    # Refit without the suspects and confirm their errors before committing the mask.
    fitted = panel_pose(model, k, points[keep], pixels[keep])
    if fitted is None:
        return None
    checked = residuals(model, k, points, pixels, fitted)
    threshold = cutoff(checked[keep])
    if not np.isfinite(checked).all() or np.any(checked[drop] <= threshold):
        return None
    details = [
        {
            "point_index": int(i),
            "corner_id": corner_id(points[i]),
            "point_m": points[i].tolist(),
            "pixel": pixels[i].tolist(),
            "error_px": float(checked[i]),
            "threshold_px": threshold,
        }
        for i in np.flatnonzero(drop)
    ]
    return keep, fitted, details

"""Report KB4 reprojection errors by angle from the optical axis."""

from itertools import pairwise

import numpy as np

EDGES_DEG = (0, 30, 60, 85, 180)


def angular_errors(k, pixels, errors):
    """Bin *measured* pixels on the increasing branch of the fitted KB4 model.

    Projecting each bin boundary is equivalent to inverting every pixel on this
    branch. It avoids ambiguous Newton iterations near a turning point.
    """
    k = np.asarray(k, float)
    errors = np.asarray(errors, float)
    if k.shape != (8,) or not np.isfinite(k).all() or min(k[:2]) <= 0:
        raise ValueError("按视角统计需要有效的 KB4 参数")
    if pixels.shape != (len(errors), 2) or errors.ndim != 1 or not np.isfinite(errors).all():
        raise ValueError("角点与重投影误差不匹配")
    # d(radius)/d(theta) is a polynomial in theta squared.
    roots = np.polynomial.polynomial.polyroots(np.r_[1, k[4:] * [3, 5, 7, 9]])
    turns = [np.sqrt(r.real) for r in roots if abs(r.imag) < 1e-10 and r.real > 0]
    limit = min([np.pi, *turns])
    angles = np.minimum(np.deg2rad(EDGES_DEG), limit)
    bounds = angles * np.polynomial.polynomial.polyval(angles**2, np.r_[1, k[4:]])
    radius = np.linalg.norm((pixels - k[2:4]) / k[:2], axis=1)
    valid = radius < bounds[-1]
    # Absorb floating point round-off at exact boundaries, never cross a turning point.
    indices = np.searchsorted(bounds[1:-1][angles[1:-1] < limit], radius + 1e-12, side="right")
    bins = []
    for i, (lo, hi) in enumerate(pairwise(EDGES_DEG)):
        values = errors[valid & (indices == i)]
        bins.append(
            {
                "min_deg": lo,
                "max_deg": hi,
                "corners": len(values),
                "rms_px": float(np.sqrt(np.mean(values**2))) if len(values) else None,
                "p95_px": float(np.percentile(values, 95)) if len(values) else None,
            }
        )
    return {
        "bins": bins,
        "monotonic_to_deg": float(np.rad2deg(limit)),
        "unassigned_corners": int(np.count_nonzero(~valid)),
    }


def label(row):
    if row["max_deg"] == 180:
        return f"≥{row['min_deg']}°"
    return f"{row['min_deg']}–{row['max_deg']}°"


def angular_warnings(stats):
    warnings = []
    if stats["monotonic_to_deg"] <= 90:
        warnings.append("KB4 在 90 度内存在非单调区间，不能据此保证边缘矫正精度")
    if stats["unassigned_corners"]:
        warnings.append(f"{stats['unassigned_corners']} 个交点超出 KB4 可反投影范围，未计入分区")
    for row in stats["bins"]:
        if row["corners"] >= 10 and row["rms_px"] > 1:
            warnings.append(f"离光轴 {label(row)} 重投影 RMS 超过 1 px，请复查该区域的角点")
    return warnings


def coverage_warnings(training, check):
    """Do not demand a nominal field of view from every fisheye."""
    warnings = []
    for train, test in zip(training["bins"], check["bins"], strict=True):
        if train["corners"] and not test["corners"]:
            warnings.append(f"离光轴 {label(train)} 在训练集有交点，独立验证未覆盖，请补拍")
        if test["corners"] and not train["corners"]:
            warnings.append(f"离光轴 {label(train)} 仅在验证集有交点，建议补充标定数据")
    return warnings


def format_angular(stats):
    sections = []
    for row in stats["bins"]:
        detail = f"{row['rms_px']:.3f} px（{row['corners']} 点）" if row["corners"] else "无观测"
        sections.append(f"{label(row)} {detail}")
    return "  ".join(sections)

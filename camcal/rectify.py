# Adapted from Fisheye_ChArUco_Calibration. See licenses/fisheye-charuco.txt.
"""Rectification for both camera models and legacy K/D JSON files."""

import json
from pathlib import Path

import cv2
import numpy as np

from .angular import format_angular

FISHEYE_NATURAL_FOCAL_SCALE = 1.0
FISHEYE_WIDE_FOCAL_SCALE = 0.70


def build_colmap_camera_line(
    model: str,
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
) -> str:
    fx = float(camera_matrix[0, 0])
    fy = float(camera_matrix[1, 1])
    cx = float(camera_matrix[0, 2])
    cy = float(camera_matrix[1, 2])
    coefficients = np.asarray(distortion, dtype=float).reshape(-1)

    if model == "fisheye":
        values = list(coefficients[:4])
        while len(values) < 4:
            values.append(0.0)
        return "OPENCV_FISHEYE: " + ", ".join(
            f"{value:.12g}" for value in (fx, fy, cx, cy, *values)
        )

    values = list(coefficients[:5])
    while len(values) < 5:
        values.append(0.0)
    k1, k2, p1, p2, k3 = values
    if k3 != 0:
        return "FULL_OPENCV: " + ", ".join(
            f"{value:.12g}" for value in (fx, fy, cx, cy, k1, k2, p1, p2, k3, 0.0, 0.0, 0.0)
        )
    return "OPENCV: " + ", ".join(f"{value:.12g}" for value in (fx, fy, cx, cy, k1, k2, p1, p2))


def load_calibration(path: Path) -> dict[str, object]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as file:
        result = json.load(file)

    if "K" not in result or "D" not in result:
        raise ValueError(f"参数文件缺少 K 或 D：{path}")
    if "model" not in result:
        result["model"] = "fisheye" if "fisheye" in path.name else "pinhole"
    model = str(result["model"])
    K = np.array(result["K"], float)
    D = np.array(result["D"], float)
    if (
        model not in {"fisheye", "pinhole"}
        or K.shape != (3, 3)
        or not np.isfinite(K).all()
        or min(K[0, 0], K[1, 1]) <= 0
    ):
        raise ValueError("Invalid model or K")
    if not np.isfinite(D).all() or D.size not in (
        (4,) if model == "fisheye" else (4, 5, 8, 12, 14)
    ):
        raise ValueError("Invalid D for camera model")
    return result


def fisheye_focal_scale_for_balance(balance: float) -> float:
    """Blend from the reference-like natural view to the wider legacy view.

    ``balance=0`` keeps the calibrated focal length (the same projection used
    by the reference project). ``balance=1`` keeps the previous 0.70-wide
    projection for users who prefer maximum field of view.
    """

    selected_balance = float(np.clip(balance, 0.0, 1.0))
    return float(
        FISHEYE_NATURAL_FOCAL_SCALE
        + selected_balance * (FISHEYE_WIDE_FOCAL_SCALE - FISHEYE_NATURAL_FOCAL_SCALE)
    )


def create_undistort_maps(
    calibration: dict[str, object],
    frame_size: tuple[int, int],
    balance: float,
    focal_scale: float | None = None,
    projection_alpha: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create cached remap matrices for real-time undistortion.

    For fisheye cameras, ``balance=0`` uses the calibrated focal length for a
    natural, reference-like result. Increasing balance progressively widens
    the view down to the project's previous 0.70 focal scale. In addition,
    ``projection_alpha=1`` is the standard rectilinear projection; values
    below 1 progressively compress the image periphery.
    """

    width, height = int(frame_size[0]), int(frame_size[1])
    camera_matrix = np.asarray(calibration["K"], dtype=np.float64)
    distortion = np.asarray(calibration["D"], dtype=np.float64)
    model = str(calibration.get("model", "fisheye"))

    calibrated_size = calibration.get("image_size")
    if calibrated_size and len(calibrated_size) == 2:
        calibrated_width = float(calibrated_size[0])
        calibrated_height = float(calibrated_size[1])
        if calibrated_width > 0 and calibrated_height > 0:
            scale_x = width / calibrated_width
            scale_y = height / calibrated_height
            camera_matrix = camera_matrix.copy()
            camera_matrix[0, 0] *= scale_x
            camera_matrix[0, 2] *= scale_x
            camera_matrix[1, 1] *= scale_y
            camera_matrix[1, 2] *= scale_y

    if model == "fisheye":
        distortion = distortion.reshape(-1, 1)
        selected_focal_scale = (
            fisheye_focal_scale_for_balance(balance) if focal_scale is None else float(focal_scale)
        )
        if selected_focal_scale <= 0:
            raise ValueError("鱼眼矫正 focal_scale 必须大于 0。")
        projection_alpha = float(projection_alpha)
        if not 0.5 <= projection_alpha <= 1.0:
            raise ValueError("鱼眼投影 projection_alpha 必须在 [0.5, 1.0] 内。")
        new_camera_matrix = camera_matrix.copy()
        new_camera_matrix[0, 0] *= selected_focal_scale
        new_camera_matrix[1, 1] *= selected_focal_scale
        if projection_alpha >= 1.0 - 1e-9:
            map_x, map_y = cv2.fisheye.initUndistortRectifyMap(
                camera_matrix,
                distortion,
                np.eye(3),
                new_camera_matrix,
                (width, height),
                cv2.CV_32FC1,
            )
        else:
            output_y, output_x = np.indices((height, width), dtype=np.float64)
            normalized_x = (output_x - new_camera_matrix[0, 2]) / new_camera_matrix[0, 0]
            normalized_y = (output_y - new_camera_matrix[1, 2]) / new_camera_matrix[1, 1]
            output_radius = np.hypot(normalized_x, normalized_y)
            theta = np.arctan(projection_alpha * output_radius) / projection_alpha
            theta_squared = theta * theta
            coefficients = distortion.reshape(-1)
            distorted_theta = theta * (
                1.0
                + coefficients[0] * theta_squared
                + coefficients[1] * theta_squared**2
                + coefficients[2] * theta_squared**3
                + coefficients[3] * theta_squared**4
            )
            inverse_radius = np.divide(
                1.0,
                output_radius,
                out=np.zeros_like(output_radius),
                where=output_radius > 1e-12,
            )
            map_x = (
                camera_matrix[0, 2]
                + camera_matrix[0, 0] * distorted_theta * normalized_x * inverse_radius
            ).astype(np.float32)
            map_y = (
                camera_matrix[1, 2]
                + camera_matrix[1, 1] * distorted_theta * normalized_y * inverse_radius
            ).astype(np.float32)
            center_mask = output_radius <= 1e-12
            map_x[center_mask] = float(camera_matrix[0, 2])
            map_y[center_mask] = float(camera_matrix[1, 2])
    else:
        new_camera_matrix, _ = cv2.getOptimalNewCameraMatrix(
            camera_matrix,
            distortion,
            (width, height),
            balance,
            (width, height),
        )
        map_x, map_y = cv2.initUndistortRectifyMap(
            camera_matrix,
            distortion,
            None,
            new_camera_matrix,
            (width, height),
            cv2.CV_32FC1,
        )

    return map_x, map_y, new_camera_matrix


def create_balance_crop_roi(
    calibration: dict[str, object],
    map_x: np.ndarray,
    map_y: np.ndarray,
    frame_size: tuple[int, int],
    balance: float,
) -> tuple[int, int, int, int]:
    """Return a centered crop between the no-black-border ROI and full view.

    ``balance=0`` selects the largest centered rectangle containing only valid
    fisheye pixels. ``balance=1`` returns the complete undistorted frame.
    """

    width, height = int(frame_size[0]), int(frame_size[1])
    balance = float(np.clip(balance, 0.0, 1.0))
    valid = create_undistort_valid_mask(
        calibration,
        map_x,
        map_y,
        frame_size,
    )
    invalid_integral = cv2.integral((~valid).astype(np.uint8))

    def centered_rectangle(scale: float) -> tuple[int, int, int, int]:
        rectangle_width = max(1, round(width * scale))
        rectangle_height = max(1, round(height * scale))
        left = (width - rectangle_width) // 2
        top = (height - rectangle_height) // 2
        return left, top, left + rectangle_width, top + rectangle_height

    def invalid_count(rectangle: tuple[int, int, int, int]) -> int:
        left, top, right, bottom = rectangle
        return int(
            invalid_integral[bottom, right]
            - invalid_integral[top, right]
            - invalid_integral[bottom, left]
            + invalid_integral[top, left]
        )

    low, high = 0.05, 1.0
    for _ in range(24):
        middle = (low + high) / 2.0
        if invalid_count(centered_rectangle(middle)) == 0:
            low = middle
        else:
            high = middle

    valid_left, valid_top, valid_right, valid_bottom = centered_rectangle(low)
    left = round(valid_left * (1.0 - balance))
    top = round(valid_top * (1.0 - balance))
    right = round(valid_right + (width - valid_right) * balance)
    bottom = round(valid_bottom + (height - valid_bottom) * balance)

    left = int(np.clip(left, 0, width - 1))
    top = int(np.clip(top, 0, height - 1))
    right = int(np.clip(right, left + 1, width))
    bottom = int(np.clip(bottom, top + 1, height))
    return left, top, right - left, bottom - top


def create_undistort_valid_mask(
    calibration: dict[str, object],
    map_x: np.ndarray,
    map_y: np.ndarray,
    frame_size: tuple[int, int],
) -> np.ndarray:
    """Return the valid source-pixel mask for a full undistorted frame."""

    width, height = int(frame_size[0]), int(frame_size[1])
    camera_matrix = np.asarray(calibration["K"], dtype=np.float64).copy()

    calibrated_size = calibration.get("image_size")
    if calibrated_size and len(calibrated_size) == 2:
        calibrated_width = float(calibrated_size[0])
        calibrated_height = float(calibrated_size[1])
        if calibrated_width > 0 and calibrated_height > 0:
            scale_x = width / calibrated_width
            scale_y = height / calibrated_height
            camera_matrix[0, 2] *= scale_x
            camera_matrix[1, 2] *= scale_y

    valid = (map_x >= 0) & (map_x < width) & (map_y >= 0) & (map_y < height)

    center_x = float(camera_matrix[0, 2])
    center_y = float(camera_matrix[1, 2])
    if str(calibration.get("model", "fisheye")) == "fisheye":
        valid_radius = 0.99 * min(
            center_x,
            width - 1 - center_x,
            center_y,
            height - 1 - center_y,
        )
        if valid_radius > 0:
            valid &= (map_x - center_x) ** 2 + (map_y - center_y) ** 2 <= valid_radius**2
    return valid


def format_calibration_result(result: dict[str, object]) -> str:
    camera_matrix = np.asarray(result["K"], dtype=np.float64)
    distortion = np.asarray(result["D"], dtype=np.float64).reshape(-1)
    model_name = "鱼眼（OpenCV Fisheye）" if result.get("model") == "fisheye" else "针孔（OpenCV）"
    image_size = result.get("image_size", ["?", "?"])
    board = result.get("board") or {}
    pattern_type = str(board.get("pattern_type", "charuco"))
    pattern_name = {"chessboard": "传统黑白棋盘格", "five": "五面 ChArUco"}.get(
        pattern_type, "ChArUco"
    )

    lines = [
        f"模型：{model_name}",
        f"标定板：{pattern_name}",
        f"图像分辨率：{image_size[0]} × {image_size[1]}",
        f"有效标定图片：{result.get('images_used', '?')} 张",
        f"自动剔除异常观测：{len(result.get('outlier_images', []))} 个",
        f"RMS 重投影误差：{float(result.get('rms', 0.0)):.6f} px",
        f"平均单视图误差：{float(result.get('mean_reprojection_error', 0.0)):.6f} px",
        "",
        "相机内参矩阵 K：",
        np.array2string(camera_matrix, precision=8, suppress_small=False),
        "",
        "畸变系数 D：",
        np.array2string(distortion, precision=10, suppress_small=False),
        "",
        f"fx={camera_matrix[0, 0]:.8f}",
        f"fy={camera_matrix[1, 1]:.8f}",
        f"cx={camera_matrix[0, 2]:.8f}",
        f"cy={camera_matrix[1, 2]:.8f}",
        "",
        "COLMAP 参数：",
        str(
            build_colmap_camera_line(
                str(result.get("model", "fisheye")),
                camera_matrix,
                distortion,
            )
        ),
    ]

    if result.get("panel_frames"):
        lines.extend(
            [
                "",
                "各板面有效帧数",
                "  ".join(f"{name} {n}" for name, n in result["panel_frames"].items()),
            ]
        )
    if result.get("recovered_poses"):
        lines.append(f"重新估计了 {len(result['recovered_poses'])} 个板面位姿")
    if result.get("initialization", {}).get("method") == "staged_kb4":
        lines.append("使用 KB4 分阶段初始化")
    if result.get("outlier_corners"):
        lines.append(f"训练集剔除 {len(result['outlier_corners'])} 个异常交点")
    if result.get("angular_errors"):
        lines.extend(["训练集按离轴角统计 RMS", format_angular(result["angular_errors"])])
    lines.extend(result.get("warnings", []))
    outlier_images = result.get("outlier_images") or []
    if outlier_images:
        lines.extend(["", "已自动剔除的误差离群图片："])
        lines.extend(
            f"{item['name']}  初次误差={float(item['initial_error']):.6f} px"
            for item in outlier_images
        )

    skipped = result.get("skipped_images") or []
    if skipped:
        lines.extend(["", f"跳过的图片：{len(skipped)} 张", *map(str, skipped)])
    return "\n".join(lines)

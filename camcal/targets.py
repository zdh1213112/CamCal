# Adapted from Fisheye_ChArUco_Calibration. See licenses/fisheye-charuco.txt.
"""Reusable ChArUco and chessboard calibration helpers."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from . import fixture

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MIN_CORNERS_PER_IMAGE = 6
MIN_CALIBRATION_IMAGES = 5


@dataclass(frozen=True)
class BoardConfig:
    """The default physical target is shared by all camera counts and models."""

    dictionary_name: str = "DICT_" + fixture.GRID["aruco_dict"]
    squares_vertical: int = fixture.ROWS
    squares_horizontal: int = fixture.COLS
    square_length: float = fixture.SQUARE
    marker_length: float = fixture.MARKER
    legacy_pattern: bool = True
    pattern_type: str = "five"

    def validate(self) -> None:
        if self.pattern_type == "five":
            if self != FIVE:
                raise ValueError("五面板必须使用 420 mm 工装的固定配置")
            return
        if self.pattern_type not in {"charuco", "chessboard"}:
            raise ValueError(f"不支持的标定板类型：{self.pattern_type}")
        if self.squares_vertical < 2 or self.squares_horizontal < 2:
            unit = "内角点数量" if self.pattern_type == "chessboard" else "方格数量"
            raise ValueError(f"标定板横向和纵向{unit}必须至少为 2。")
        if (
            self.pattern_type == "chessboard"
            and min(self.squares_horizontal, self.squares_vertical) < 3
        ):
            raise ValueError("普通棋盘格的横纵内角点数都要大于 2")
        if (
            self.pattern_type == "charuco"
            and (self.squares_horizontal - 1) * (self.squares_vertical - 1) < MIN_CORNERS_PER_IMAGE
        ):
            raise ValueError("当前 ChArUco 的交点总数不足 6 个")
        if not np.isfinite(self.square_length) or self.square_length <= 0:
            raise ValueError("方格边长必须大于 0。")
        if self.pattern_type == "charuco":
            if not self.dictionary_name.startswith("DICT_") or not hasattr(
                cv2.aruco, self.dictionary_name
            ):
                raise ValueError(f"OpenCV 不支持 ArUco 字典：{self.dictionary_name}")
            dictionary = cv2.aruco.getPredefinedDictionary(
                int(getattr(cv2.aruco, self.dictionary_name))
            )
            if len(dictionary.bytesList) < self.squares_horizontal * self.squares_vertical // 2:
                raise ValueError("该字典容纳不了指定棋盘的所有编码")
            if not np.isfinite(self.marker_length) or self.marker_length <= 0:
                raise ValueError("ArUco 标记边长必须大于 0。")
            if self.marker_length >= self.square_length:
                raise ValueError("ArUco 标记边长必须小于棋盘方格边长。")

    @property
    def dictionary_id(self) -> int:
        self.validate()
        return int(getattr(cv2.aruco, self.dictionary_name))


FIVE = BoardConfig()
SINGLE = BoardConfig("DICT_5X5_100", 9, 14, 0.020, 0.015, False, "charuco")
CHESS = BoardConfig("DICT_5X5_100", 8, 11, 0.010, 0, False, "chessboard")
DEFAULT_BOARD = FIVE
PRESETS = {preset.pattern_type: preset for preset in (FIVE, SINGLE, CHESS)}


def create_charuco_board(config: BoardConfig):
    """Create a board with OpenCV's required (horizontal, vertical) ordering."""

    config.validate()
    dictionary = cv2.aruco.getPredefinedDictionary(config.dictionary_id)
    board_size = (config.squares_horizontal, config.squares_vertical)
    board = cv2.aruco.CharucoBoard(
        board_size, config.square_length, config.marker_length, dictionary
    )
    board.setLegacyPattern(config.legacy_pattern)
    return board


class SingleCharucoDetector:
    """Detect one user-configured panel with OpenCV's native corner indexing."""

    def __init__(self, config: BoardConfig):
        self.board = create_charuco_board(config)
        self.points = self.board.getChessboardCorners().astype(np.float64)
        self.markers = cv2.aruco.ArucoDetector(self.board.getDictionary())
        self.corners = cv2.aruco.CharucoDetector(self.board)
        self.count = len(self.board.getIds())

    def detect(self, gray):
        quads, ids, rejected = self.markers.detectMarkers(gray)
        if ids is None:
            return None, None
        keep = [
            i
            for i, k in enumerate(ids.ravel())
            if 0 <= k < self.count and np.count_nonzero(ids == k) == 1
        ]
        if not keep:
            return None, None
        quads, ids = [quads[i] for i in keep], ids[keep]
        try:
            refined, new_ids, _, _ = self.markers.refineDetectedMarkers(
                gray, self.board, quads, ids, rejected
            )
        except cv2.error:
            # A peripheral marker on a strongly distorted image can prevent refinement.
            new_ids = None
        if (
            new_ids is not None
            and np.all((new_ids >= 0) & (new_ids < self.count))
            and len(np.unique(new_ids)) == len(new_ids)
        ):
            quads, ids = refined, new_ids
        corners, indices, _, _ = self.corners.detectBoard(gray, markerCorners=quads, markerIds=ids)
        # A small search window keeps closely spaced single-board corners distinct.
        return fixture.refine_intersections(gray, corners, indices, radius=2)


def detect_chessboard(gray, config):
    """Detect all inner corners of a traditional black-and-white chessboard."""
    pattern_size = (config.squares_horizontal, config.squares_vertical)
    flags = cv2.CALIB_CB_NORMALIZE_IMAGE
    if hasattr(cv2, "CALIB_CB_EXHAUSTIVE"):
        flags |= cv2.CALIB_CB_EXHAUSTIVE
    if hasattr(cv2, "CALIB_CB_ACCURACY"):
        flags |= cv2.CALIB_CB_ACCURACY
    found, corners = cv2.findChessboardCornersSB(gray, pattern_size, flags=flags)
    if not found or corners is None:
        return None, None
    return corners, np.arange(len(corners))


def create_chessboard_object_points(config: BoardConfig) -> np.ndarray:
    """Return row-major 3-D points for chessboard inner corners."""

    config.validate()
    points = np.zeros(
        (config.squares_horizontal * config.squares_vertical, 3),
        dtype=np.float64,
    )
    points[:, :2] = np.mgrid[
        0 : config.squares_horizontal,
        0 : config.squares_vertical,
    ].T.reshape(-1, 2)
    points *= config.square_length
    return points


def list_calibration_images(images_dir: Path) -> list[Path]:
    images_dir = Path(images_dir)
    if not images_dir.exists():
        return []
    return sorted(
        path
        for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def archive_calibration_images(
    images_dir: Path,
    archive_root: Path,
    batch_name: str | None = None,
) -> tuple[Path | None, list[str]]:
    """Move the active calibration images into a recoverable batch archive."""

    image_paths = list_calibration_images(images_dir)
    if not image_paths:
        return None, []

    base_name = batch_name or datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    archive_dir = Path(archive_root) / base_name
    suffix = 1
    while archive_dir.exists():
        archive_dir = Path(archive_root) / f"{base_name}_{suffix}"
        suffix += 1
    archive_dir.mkdir(parents=True, exist_ok=False)

    archived_names: list[str] = []
    try:
        for image_path in image_paths:
            shutil.move(str(image_path), str(archive_dir / image_path.name))
            archived_names.append(image_path.name)
    except Exception:
        for archived_name in reversed(archived_names):
            archived_path = archive_dir / archived_name
            original_path = Path(images_dir) / archived_name
            if archived_path.exists() and not original_path.exists():
                shutil.move(str(archived_path), str(original_path))
        if archive_dir.exists() and not any(archive_dir.iterdir()):
            archive_dir.rmdir()
        raise
    return archive_dir, archived_names

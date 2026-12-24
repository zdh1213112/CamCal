"""Five ChArUco faces. ArUco IDs identify a board, chess intersections constrain the lens model."""

from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

from . import BOARDS

CONFIG = BOARDS / "charuco_five.yaml"
NAMES = [
    ("中板", "CENTER"),
    ("左板", "LEFT"),
    ("右板", "RIGHT"),
    ("上板", "TOP"),
    ("下板", "BOTTOM"),
]
OFFSETS = (0, 50, 100, 150, 200)
AR = cv2.aruco


def configuration(path=CONFIG):
    """Keep the input YAML MultiCal-compatible, serialize geometry into each recording."""
    cfg = yaml.safe_load(Path(path).read_text())
    common = cfg["common"]
    offsets = [board["aruco_offset"] for board in cfg["boards"].values()]
    if (
        common["_type_"] != "charuco"
        or common["aruco_dict"] != "5X5_1000"
        or common["size"] != [10, 10]
        or common["square_length"] != 0.040
        or common["marker_length"] != 0.032
        or tuple(offsets) != OFFSETS
    ):
        raise ValueError("要求五面 10×10、40/32 mm、DICT_5X5_1000，起始 ID 0/50/100/150/200")
    return dict(
        target_type="charuco",
        layout="opencv45_legacy",
        panel_mm=420,
        margin_mm=10,
        offsets=offsets,
        aruco_params=cfg["aruco_params"],
        **common,
    )


# All cameras, the renderer and the print generator share this physical target.
GRID = configuration()
COLS, ROWS = GRID["size"]
SQUARE = GRID["square_length"]
MARKER = GRID["marker_length"]


def screen_configuration(active_mm):
    """Physical dimensions of the visible ten-by-ten region, excluding the white border."""
    dims = np.asarray(active_mm, dtype=float)
    if (
        dims.shape != (2,)
        or not np.isfinite(dims).all()
        or np.any(dims <= 0)
        or dims.max() / dims.min() > 1.02
    ):
        raise ValueError("请量取屏幕上棋盘外沿的宽和高（毫米），两边应近似相等，差值不超过 2%")
    cfg = configuration()
    for key in ("panel_mm", "margin_mm", "square_length", "marker_length"):
        del cfg[key]
    cfg.update(
        medium="screen",
        offsets=[0],
        active_mm=dims.tolist(),
        square_xy_m=(dims / 10000).tolist(),
        marker_xy_m=(dims * (MARKER / SQUARE) / 10000).tolist(),
    )
    return cfg


def charuco(offset):
    """Build the published 10x10 pattern with its original global marker IDs."""
    if offset not in OFFSETS:
        raise ValueError(f"未知板面起始 ID {offset}")
    dictionary = AR.getPredefinedDictionary(AR.DICT_5X5_1000)
    ids = np.arange(offset, offset + COLS * ROWS // 2, dtype=np.int32)
    board = AR.CharucoBoard((COLS, ROWS), SQUARE, MARKER, dictionary, ids)
    board.setLegacyPattern(True)
    return board


def legacy_corner_ids(native_ids):
    """Preserve 4.5 observation files. Layout parity and corner numbering are separate."""
    row, col = np.divmod(np.asarray(native_ids), COLS - 1)
    return (ROWS - 2 - row) * (COLS - 1) + col


def object_points(ids):
    # OpenCV 4.5 starts at bottom left. Our board origin is the top-left
    # vertex of the active chessboard, x right, y down, metres.
    ids = np.asarray(ids)
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or np.any(ids >= 81)
        or np.any(ids < 0)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("板内角点编号无效或重复")
    return np.column_stack((ids % 9 + 1, 9 - ids // 9, np.zeros(len(ids)))) * SQUARE


def corner_id(point):
    """Original board-local ID, independent of how the visible subset was sorted."""
    x, y = np.rint(np.asarray(point[:2]) / SQUARE).astype(int)
    return int((ROWS - 1 - y) * (COLS - 1) + x - 1)


def panel_observation(grid, indices, pixels):
    """Use identical geometry and acceptance tests for every input adapter."""
    p = object_points(indices)
    if grid.get("medium") == "screen":
        p[:, :2] *= np.asarray(grid["active_mm"]) / 400.0
    q = np.asarray(pixels, dtype=np.float64)
    if q.shape != (len(p), 2) or not np.isfinite(q).all():
        raise ValueError("ChArUco 角点数据无效")
    return (p, q) if sufficient_geometry(p, grid) else None


def sufficient_geometry(points, grid=GRID):
    """Apply the same minimum support before and after filtering individual corners."""
    return (
        len(points) >= max(10, grid["min_points"])
        and all(np.unique(points[:, axis]).size >= grid["min_rows"] for axis in (0, 1))
        and np.linalg.matrix_rank(points[:, :2] - points[0, :2]) == 2
    )


def groups_from_hits(data):
    g = data["grid"]
    screen = g.get("medium") == "screen"
    ref = screen_configuration(g.get("active_mm")) if screen else configuration()
    if data["boards"] != len(ref["offsets"]) or any(
        g.get(k) != ref[k] for k in ref if k != "aruco_params"
    ):
        raise ValueError("ChArUco 数据与所选标定板规格不匹配")
    groups = {}
    for f, c, b, indices, pixels in data["hits"]:
        if b not in range(data["boards"]) or c not in range(4) or (f, c, b) in groups:
            raise ValueError("相机或板号错误，或同一帧存在重复板面")
        hit = panel_observation(g, indices, pixels)
        if hit is not None:
            groups[f, c, b] = hit
    return groups


def refine_intersections(gray, points, indices, radius=3):
    """Refine only in-bounds saddles and reject large jumps toward marker borders."""
    if indices is None or points is None:
        return None, None
    xy = points.reshape(-1, 2)
    keep = ((xy >= 5) & (xy < np.array(gray.shape[::-1]) - 5)).all(axis=1)
    if not keep.any():
        return None, None
    raw = xy[keep]
    refined = cv2.cornerSubPix(
        gray,
        raw.copy(),
        (radius, radius),
        (-1, -1),
        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01),
    )
    stable = np.linalg.norm(refined - raw, axis=1) <= 2.0
    if not stable.any():
        return None, None
    return refined[stable], indices.ravel()[keep][stable]


class Detector:
    """One marker search per image. Interpolate each board in its own local ID range."""

    def __init__(self, grid):
        self.num_boards = len(grid["offsets"])
        board = charuco(0)
        params = AR.DetectorParameters()
        for key, value in grid["aruco_params"].items():
            setattr(params, key, value)
        self.markers = AR.ArucoDetector(board.getDictionary(), params)
        interpolation = AR.CharucoParameters()
        interpolation.minMarkers = 2
        self.corners = AR.CharucoDetector(board, interpolation, params)

    def detect(self, gray):
        markers, ids, _ = self.markers.detectMarkers(gray)
        if ids is None:
            return []
        counts = Counter(ids.ravel())
        by_board = [[] for _ in range(self.num_boards)]
        for ident, corners in zip(ids.ravel(), markers):
            if 0 <= ident < 50 * self.num_boards and counts[ident] == 1:
                b, local = divmod(int(ident), 50)
                by_board[b].append((local, corners))
        hits = []
        for b, group in enumerate(by_board):
            if len(group) < 2:
                continue
            local, quads = zip(*group)
            # No pinhole distortion here. Use local homographies and subpixel
            # refinement in the original image, then apply the lens model in the solver.
            points, indices, _, _ = self.corners.detectBoard(
                gray,
                markerCorners=quads,
                markerIds=np.asarray(local, np.int32).reshape(-1, 1),
            )
            xy, indices = refine_intersections(gray, points, indices)
            if indices is not None:
                ids = legacy_corner_ids(indices)
                order = np.argsort(ids)
                hits.append([b, ids[order].tolist(), xy[order].tolist()])
        return hits

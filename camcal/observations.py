"""Convert image folders or video frames into independent planar observations."""

from dataclasses import dataclass, field
from hashlib import blake2b
from pathlib import Path

import cv2
import numpy as np

from .fixture import GRID, NAMES, Detector, panel_observation
from .targets import (
    DEFAULT_BOARD,
    MIN_CORNERS_PER_IMAGE,
    BoardConfig,
    SingleCharucoDetector,
    create_chessboard_object_points,
    detect_chessboard,
    list_calibration_images,
)


@dataclass
class View:
    frame: str
    face: int
    points: np.ndarray
    pixels: np.ndarray
    instant: str | None = None

    @property
    def key(self):
        return self.frame, self.face

    @property
    def shared_key(self):
        return self.instant if self.instant is not None else Path(self.frame).stem, self.face


def samples(source: Path, step=1, limit=None, timeline=None):
    if (step is not None and step < 1) or (limit is not None and limit < 1):
        raise ValueError("step and limit must be positive")
    if source.is_dir():
        step = step or 1
        files = list_calibration_images(source)
        names = set()
        for path in files:
            if path.stem in names:
                raise ValueError(f"重复帧名 {path.stem}，请保留一种扩展名")
            names.add(path.stem)
        selected = (
            [p for p in files if p.stem in timeline]
            if timeline is not None
            else files[::step][:limit]
        )
        for path in selected:
            yield path.name, cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        return
    if not source.is_file():
        raise FileNotFoundError(source)
    cap = cv2.VideoCapture(str(source))
    try:
        if not cap.isOpened():
            raise ValueError(f"无法读取视频 {source}")
        if timeline is not None:
            selected = {int(key) for key in timeline}
            n = stop = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not selected or min(selected) < 0 or max(selected) >= n:
                raise ValueError(f"指定时间戳对应的视频帧号无效 {source.name}")
        elif step is None:
            # For videos sample the full duration, bounding the dense OpenCV fit.
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            limit = limit or 80
            if n <= 0:
                raise ValueError("无法估计视频帧数，请指定 --step 和 --limit")
            selected = set(np.linspace(0, n - 1, min(n, limit), dtype=int))
            stop = n
        else:
            selected = None
            stop = step * limit if limit else None
        i = 0
        while (stop is None or i < stop) and cap.grab():
            take = i in selected if selected is not None else i % step == 0
            if take:
                ok, im = cap.retrieve()
                if not ok:
                    raise ValueError(f"视频解码失败，帧号 {i}")
                yield f"{i:09d}.jpg", im
            i += 1
        if selected is not None and i < n:
            raise ValueError(f"视频提前结束 {source.name}，仅解码 {i}/{n} 帧")
        if timeline is not None and cap.grab():
            raise ValueError(f"{source.name} 的实际帧数超过时间戳数量")
    finally:
        cap.release()


class BoardDetector:
    def __init__(self, config: BoardConfig = DEFAULT_BOARD):
        self.config = config
        config.validate()
        if config.pattern_type == "five":
            self.five = Detector(GRID)
        elif config.pattern_type == "chessboard":
            self.points = create_chessboard_object_points(config)
        else:
            self.single = SingleCharucoDetector(config)
            self.points = self.single.points

    def detect(self, frame, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        if self.config.pattern_type == "five":
            for b, ids, q in self.five.detect(gray):
                hit = panel_observation(GRID, ids, q)
                if hit is not None:
                    yield View(frame, b, *hit)
            return
        if self.config.pattern_type == "chessboard":
            pixels, ids = detect_chessboard(gray, self.config)
        else:
            pixels, ids = self.single.detect(gray)
        if ids is None or len(ids) < MIN_CORNERS_PER_IMAGE:
            return
        p = self.points[ids.ravel()]
        if np.linalg.matrix_rank(p[:, :2] - p[0, :2]) < 2:
            return
        yield View(frame, 0, p, np.array(pixels, float).reshape(-1, 2))


def draw_views(image, rows, name, *, show_faces=False):
    for view in rows:
        color = [
            (90, 255, 60),
            (255, 160, 20),
            (20, 140, 255),
            (250, 90, 220),
            (50, 245, 240),
        ][view.face]
        for xy in np.rint(view.pixels).astype(int):
            cv2.drawMarker(image, tuple(xy), color, cv2.MARKER_CROSS, 7, 1, cv2.LINE_AA)
        if show_faces:
            center = tuple(np.rint(view.pixels.mean(axis=0)).astype(int))
            label = f"{view.face} {NAMES[view.face][1]}"
            for ink, width in [((0, 0, 0), 3), (color, 1)]:
                cv2.putText(
                    image, label, center, cv2.FONT_HERSHEY_SIMPLEX, 0.45, ink, width, cv2.LINE_AA
                )
    cv2.putText(
        image,
        f"{name}  {sum(len(v.pixels) for v in rows)} corners",
        (8, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (25, 210, 255),
        1,
        cv2.LINE_AA,
    )
    return image


def image_quality(gray, rows):
    """Measure focus and exposure inside detected panels, excluding unrelated background."""
    patches, edges = [], []
    for view in rows:
        hull = cv2.convexHull(np.rint(view.pixels).astype(np.int32))
        x, y, w, h = cv2.boundingRect(hull)
        patch = gray[y : y + h, x : x + w]
        mask = np.zeros_like(patch)
        cv2.fillConvexPoly(mask, hull - np.int32([x, y]), 1)
        inside = mask.astype(bool)
        patches.append(patch[inside])
        edges.append(cv2.Laplacian(patch, cv2.CV_32F)[inside])
    dark, bright = np.percentile(np.concatenate(patches), [5, 95])
    return {
        "sharpness": float(np.std(np.concatenate(edges)) / max(bright - dark, 1)),
        "dark_p05": float(dark),
        "bright_p95": float(bright),
    }


def collect(
    source,
    config=DEFAULT_BOARD,
    step=1,
    limit=None,
    preview=None,
    progress=None,
    timeline=None,
    *,
    metrics=None,
    fingerprints=None,
):
    detector = BoardDetector(config)
    size = None
    views = []
    skipped = []
    if preview:
        preview.mkdir(parents=True, exist_ok=True)
    for name, image in samples(Path(source), step, limit, timeline):
        if progress:
            progress(f"检测 {name}")
        if image is None:
            skipped.append(name)
            continue
        current = image.shape[1::-1]
        if size is not None and current != size:
            raise ValueError(f"同一路分辨率不一致，{name} 为 {current}，预期 {size}")
        size = current
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        rows = list(detector.detect(name, gray))
        if not rows:
            skipped.append(name)
        else:
            if isinstance(timeline, dict):
                for view in rows:
                    view.instant = timeline[Path(name).stem]
            if metrics is not None:
                metrics[name] = image_quality(gray, rows)
            if fingerprints is not None:
                fingerprints.add(blake2b(gray, digest_size=16).digest())
        views.extend(rows)
        if preview:
            draw_views(image, rows, name, show_faces=config.pattern_type == "five")
            if not cv2.imwrite(str(preview / name), image):
                raise OSError(preview / name)
    if size is None:
        raise ValueError(f"没有可读取的图像 {source}")
    return size, views, skipped


@dataclass
class Capture:
    """Retain only detected corners, per-frame diagnostics and optional overlap checks."""

    size: tuple
    views: list
    skipped: list
    metrics: dict
    preview: Path | None = None
    fingerprints: set = field(default_factory=set)
    selection: dict = field(default_factory=dict)

    @classmethod
    def read(
        cls,
        source,
        config,
        step,
        limit,
        preview=None,
        progress=None,
        timeline=None,
        *,
        fingerprint=False,
    ):
        metrics, fingerprints = {}, set()
        size, views, skipped = collect(
            source,
            config,
            step,
            limit,
            preview,
            progress,
            timeline,
            metrics=metrics,
            fingerprints=fingerprints if fingerprint else None,
        )
        if config.pattern_type == "five" and not views:
            raise ValueError(
                f"{source} 未检测到有效的五面工装交点，请检查清晰度和板型。"
                "旧单板请选择 --board charuco，普通棋盘请选择 --board chessboard"
            )
        return cls(size, views, skipped, metrics, preview, fingerprints)

"""Associate original frame names without assuming every camera sees every instant."""

import csv
from heapq import merge
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from .targets import list_calibration_images


def video_metadata(path):
    cap = cv2.VideoCapture(str(path))
    try:
        fps, count = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not cap.isOpened() or not np.isfinite(count) or count < 1:
            raise ValueError(f"无法确认视频帧数 {path}")
        return round(fps, 3), int(count)
    finally:
        cap.release()


def read_timestamps(path, tolerance):
    """CSV rows refer to actual decoded frames, never reconstructed sequence numbers."""
    photos = path.is_dir()
    csv_path = path.parent / ((path.name if photos else path.stem) + ".csv")
    files = {p.name for p in list_calibration_images(path)} if photos else None
    rows = []
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames or []
        if "timestamp_us" not in columns or (photos and "filename" not in columns):
            raise ValueError(f"{csv_path} 需要 timestamp_us 列，照片还需要 filename 列")
        for i, row in enumerate(reader):
            try:
                stamp = int(row["timestamp_us"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{csv_path} 第 {reader.line_num} 行需要整数微秒时间戳") from exc
            if rows:
                gap = stamp - rows[-1][0]
                if gap <= 0:
                    raise ValueError(f"{csv_path} 时间戳必须严格递增，不能重复或倒序")
                if gap <= 2 * tolerance:
                    raise ValueError(f"{csv_path} 时间窗可能匹配多个相邻帧，请减小 --sync-us")
            if photos:
                filename = row["filename"]
                if filename not in files:
                    raise ValueError(f"{csv_path} 中照片名重复或不存在 {filename}")
                files.remove(filename)
            else:
                filename = f"{i:09d}.jpg"
            rows.append((stamp, filename))
    if not rows or files or (not photos and len(rows) != video_metadata(path)[1]):
        raise ValueError(f"{csv_path} 的时间戳数量与实际照片或视频帧数不一致")
    return rows


def groups(series, tolerance):
    """Disjoint time windows. Even the two furthest cameras must be within tolerance."""

    def events_for(name, rows):
        return ((t, name, file) for t, file in rows)

    events = merge(*(events_for(name, rows) for name, rows in series.items()))
    first, group = None, {}
    for stamp, name, filename in events:
        if first is None or stamp - first > tolerance:
            if group:
                yield first, group
            first, group = stamp, {}
        group[name] = (stamp, filename)
    if group:
        yield first, group


def plan(sources, step, limit, *, timestamps=False, sync_us=None):
    """Return {camera: {original stem: shared key}} and pre-sampling diagnostics."""
    photos = next(iter(sources.values())).is_dir()
    timelines = dict.fromkeys(sources)
    if not timestamps:
        if sync_us is not None:
            raise ValueError("--sync-us 需要同时指定 --timestamps")
        if photos and (step not in (1, None) or limit is not None):
            keys = sorted(
                {p.stem for src in sources.values() for p in list_calibration_images(src)}
            )
            selected = set(keys[:: step or 1][:limit])
            timelines = dict.fromkeys(sources, selected)
        return timelines, {
            "method": "filename" if photos else "aligned",
            "warnings": [
                (
                    f"按{'同名照片' if photos else '视频帧号'}配对，未核验曝光时刻。"
                    "启动偏差或丢帧可能导致外参错误，即使重投影误差很小。"
                )
            ],
        }

    tolerance = 1000 if sync_us is None else sync_us
    if tolerance < 0:
        raise ValueError("--sync-us 不能为负数")
    series = {name: read_timestamps(src, tolerance) for name, src in sources.items()}
    batches = list(groups(series, tolerance))
    shared = [g for _, g in batches if len(g) > 1]
    if not shared:
        raise ValueError("没有在时间容差内配对的帧，请检查时间戳单位和时钟来源")
    spans = [max(t for t, _ in g.values()) - min(t for t, _ in g.values()) for g in shared]
    if photos or step is not None:
        selected = batches[:: step or 1][:limit]
    else:
        n = len(batches)
        selected = [batches[i] for i in np.linspace(0, n - 1, min(n, limit or 80), dtype=int)]
    timelines = {name: {} for name in sources}
    sampled = []
    for key, batch in selected:
        row = {}
        for name, (stamp, filename) in batch.items():
            timelines[name][Path(filename).stem] = str(key)
            row[name] = {"frame": filename, "timestamp_us": stamp}
        sampled.append({"key": str(key), "cameras": row})
    if not all(timelines.values()):
        raise ValueError("采样后有相机没有图像，请检查时间戳、--step 和 --limit")
    complete = sum(len(g) == len(sources) for _, g in batches)
    return timelines, {
        "method": "timestamps",
        "sync_us": tolerance,
        "groups": len(batches),
        "complete_groups": complete,
        "shared_groups": len(shared),
        "single_camera_groups": len(batches) - len(shared),
        "span_max_us": max(spans),
        "span_p95_us": float(np.percentile(spans, 95)),
        "cameras": {
            name: {
                "frames": len(rows),
                "missing_groups": len(batches) - len(rows),
                "sampled": len(timelines[name]),
            }
            for name, rows in series.items()
        },
        "pairs": [
            {"source": a, "target": b, "groups": sum(a in g and b in g for g in shared)}
            for a, b in combinations(sources, 2)
        ],
        "sampled": sampled,
        "warnings": (
            [f"{len(batches) - complete} 组时间戳缺少部分相机，仅配对时间窗内的原始帧。"]
            if complete < len(batches)
            else []
        ),
    }

"""Generate print targets and extract native-resolution AprilGrid or ChArUco corner measurements."""

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

from . import BOARDS
from .camera import STREAMS, object_points
from .recording import load_recording, matched_frame_indices, read_matched_frames


def create_detector(family, device):
    """Only AprilGrid needs the optional CPU/CUDA AprilTag extension."""
    directory = os.getenv("EGO_SCRIPTS")
    if directory:
        sys.path.insert(0, str(Path(directory).expanduser().resolve()))
    try:
        from ego_detector import create_detector as factory
    except ImportError as exc:
        raise RuntimeError(
            "AprilGrid 需要 ego-apriltag，请设置 EGO_SCRIPTS。五面 ChArUco 使用 --target charuco。"
        ) from exc
    return factory(family, device)


def layout(g, count):
    if min(g["tagCols"], g["tagRows"], g["tagSize"], g["tagSpacing"], count) <= 0:
        raise ValueError("Invalid target dimensions")
    n = g["tagCols"] * g["tagRows"]
    if n * count > 587:
        raise ValueError("Too many tag36h11 IDs")
    for i in range(n * count):
        row, col = divmod(i % n, g["tagCols"])
        size = g["tagSize"]
        pos = np.array([col, g["tagRows"] - 1 - row, 0]) * size * (1 + g["tagSpacing"])
        yield i, i // n, object_points(size) + pos


def targets(g, count, out):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    size = g["tagSize"] * 1000
    parts = [[] for _ in range(count)]
    for i, b, p in layout(g, count):
        marker = cv2.aruco.generateImageMarker(dictionary, i, 8)[::-1, ::-1]
        x, y = p[3, :2] * 1000 + size
        path = "".join(f"M{c} {r}h1v1h-1z" for r, c in zip(*np.where(marker == 0)))
        parts[b].append(f'<path transform="translate({x} {y}) scale({size / 8})" d="{path}"/>')
    w, h = [size * (2 + (g[k] - 1) * (1 + g["tagSpacing"])) for k in ("tagCols", "tagRows")]
    for b, items in enumerate(parts):
        (out / f"board{b}.svg").write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}mm" height="{h}mm" viewBox="0 0 {w} {h}">'
            '<rect width="100%" height="100%" fill="white"/>' + "\n".join(items) + "</svg>"
        )


def export_bag(path, images):
    from rosbags.rosbag1 import Writer
    from rosbags.typesys import Stores, get_typestore

    store = get_typestore(Stores.ROS1_NOETIC)
    types = store.types
    kind = "sensor_msgs/msg/Image"
    with Writer(path) as writer:
        con = [writer.add_connection(f"/cam{i}/image_raw", kind, typestore=store) for i in range(4)]
        for f, c, t, im in images:
            stamp = types["builtin_interfaces/msg/Time"](t // 1000000, t % 1000000 * 1000)
            header = types["std_msgs/msg/Header"](f, stamp, f"cam_{c}")
            msg = types[kind](header, *im.shape, "mono8", 0, im.shape[1], im.ravel())
            writer.write(con[c], t * 1000, store.serialize_ros1(msg, kind))


def refined_corners(gray, corners):
    raw = np.ascontiguousarray(corners, dtype=np.float32)
    h, w = gray.shape
    if np.any(raw < 5) or np.any(raw > np.array([w, h]) - 6):
        return None
    result = cv2.cornerSubPix(
        gray,
        raw.copy(),
        (2, 2),
        (-1, -1),
        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.05),
    )
    if np.max(np.linalg.norm(result - raw, axis=1)) > 1.5:
        return None
    return result.tolist()


def extract(a, g):
    src = a.source.resolve()
    meta, cams, times = load_recording(src)
    timeline = times["cam_0"][a.start :]
    if a.step is None:
        # One-command calibration spans the entire recording regardless of FPS.
        ref = timeline[np.linspace(0, len(timeline) - 1, min(len(timeline), a.limit), dtype=int)]
    else:
        ref = timeline[:: a.step][: a.limit]
    if not len(ref):
        raise ValueError("No reference frames")
    factory, readers, caps, matches = [], [], [], []
    for k, stream in STREAMS.items():
        cam = cams[k]
        factory.append(
            {
                "size": [cam.width, cam.height],
                "kb": [cam.K[0, 0], cam.K[1, 1], *cam.K[:2, 2], *cam.D],
                "T": np.vstack([np.c_[cam.R, cam.t], [0, 0, 0, 1]]).tolist(),
            }
        )
        idx = matched_frame_indices(ref, times[k], a.sync_us)
        matches.append(idx)
        cap = cv2.VideoCapture(str(src / meta["files"]["video_" + stream]))
        caps.append(cap)
        readers.append(read_matched_frames(cap, idx, k))
    is_charuco = g.get("target_type") == "charuco"
    if is_charuco:
        from camcal.fixture import Detector

        detector = Detector(g)
    else:
        detector = create_detector("tag36h11", a.device)
        valid = {i for i, b, p in layout(g, a.boards)}
    rows, stamps = [], []

    def images():
        for f, frames in enumerate(zip(*readers)):
            if any(im is None for im in frames):
                continue
            ts = [int(times[k][matches[c][f]]) for c, k in enumerate(STREAMS)]
            stamps.append([f, *ts])
            for c, im in enumerate(frames):
                if list(im.shape[1::-1]) != factory[c]["size"]:
                    raise ValueError(f"Unexpected resolution in cam_{c}")
                gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
                if is_charuco:
                    rows.extend([f, c, *hit] for hit in detector.detect(gray))
                else:
                    hits = [
                        d
                        for d in detector.detect(gray)
                        if d["hamming"] == 0 and d["margin"] >= 35 and d["id"] in valid
                    ]
                    ids = [d["id"] for d in hits]
                    for d in hits:
                        if ids.count(d["id"]) == 1:
                            corners = refined_corners(gray, d["lb-rb-rt-lt"])
                            if corners is not None:
                                rows.append([f, c, int(d["id"]), corners])
                yield f, c, ts[c], gray

    try:
        if a.bag:
            export_bag(a.out / "ego.bag", images())
        else:
            for _ in images():
                pass
    finally:
        for cap in caps:
            cap.release()
    data = {
        "source": str(src),
        "device": meta.get("device", {}),
        "grid": g,
        "boards": a.boards,
        "factory": factory,
        "frames": stamps,
        "hits": rows,
    }
    (a.out / "observations.json").write_text(json.dumps(data))
    if is_charuco:
        totals = np.zeros((4, a.boards), dtype=int)
        for _, camera, board, ids, _ in rows:
            totals[camera, board] += len(ids)
        print(
            "同步帧组",
            len(stamps),
            "四路累计棋盘角点",
            "（屏幕）" if a.boards == 1 else "（中 左 右 上 下）",
        )
        print(totals)
        if not rows:
            print("未发现 ChArUco 交点，请检查板型、拍摄距离、曝光和对焦。")
    else:
        print(
            "同步帧组", len(stamps), "各路标签数", [sum(r[1] == i for r in rows) for i in range(4)]
        )
    if not stamps:
        raise ValueError("No synchronized images")
    return data


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source", nargs="?", type=Path, help="omit to generate SVGs")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument(
        "--target",
        choices=["charuco", "aprilgrid"],
        help="default: charuco, the 420 mm five-face layout",
    )
    ap.add_argument("--grid", type=Path)
    ap.add_argument("--boards", type=int)
    ap.add_argument("--step", type=int, default=15)
    ap.add_argument("--limit", type=int, default=120)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--sync-us", type=int, default=1000)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--bag", action="store_true")
    a = ap.parse_args()
    if min(a.step, a.limit) < 1 or min(a.start, a.sync_us) < 0:
        ap.error("抽帧间隔和数量必须为正，起始帧和同步容差不能为负")
    if a.grid is None:
        a.grid = BOARDS / ("charuco_five.yaml" if a.target != "aprilgrid" else "aprilgrid.yaml")
    g = yaml.safe_load(a.grid.read_text())
    kind = g.get("common", {}).get("_type_", g.get("target_type", "aprilgrid"))
    if kind not in ("charuco", "aprilgrid") or (a.target and kind != a.target):
        ap.error("板型与配置不符")
    if kind == "charuco":
        from camcal.fixture import configuration

        if a.boards not in (None, 5) or a.device != "cpu":
            ap.error("ChArUco 五面板使用 CPU，板数固定为 5")
        if not a.source:
            ap.error("请传入录像。生成 420 mm PDF 使用 python print_charuco.py")
        a.boards = 5
        g = configuration(a.grid)
    elif a.boards is None:
        a.boards = 1
    a.out.mkdir(parents=True, exist_ok=False)
    if a.source:
        extract(a, g)
    else:
        targets(g, a.boards, a.out)

"""CamCal — 单目、双目、多目相机标定与 EGO 专用流程。"""

import argparse
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import cv2

from camcal.intrinsics import MODELS, calibrate_source, save_json
from camcal.observations import samples
from camcal.rectify import create_undistort_maps, load_calibration
from camcal.targets import DEFAULT_BOARD, IMAGE_EXTENSIONS, PRESETS, list_calibration_images

ADAPTERS = {
    "ego": ("calibrate_charuco.py", "EGOViewer 或 MCAP 四目联合标定和独立评估"),
    "gazebo": ("run_gazebo.py", "Gazebo 五面工装仿真"),
    "screen": ("screen_charuco.py", "显示单块 ChArUco 棋盘"),
    "print": ("print_charuco.py", "检查或再生成五面打印图纸"),
}
VIDEOS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm", ".mpg", ".mpeg", ".mjpeg"}


def board_config(a):
    preset = PRESETS[a.board]
    if a.board == "five":
        if (
            any(p is not None for p in (a.cols, a.rows, a.square_mm, a.marker_mm, a.dictionary))
            or a.legacy
        ):
            raise ValueError(
                "five 使用仓库内的固定板型。自定义单板请加 --board charuco 或 --board chessboard"
            )
        return preset
    chess = a.board == "chessboard"
    if chess and (a.dictionary or a.legacy or a.marker_mm is not None):
        raise ValueError("普通棋盘格不使用字典、码长或旧版布局开关")

    def value(x, default):
        return x if x is not None else default

    config = replace(
        preset,
        dictionary_name=a.dictionary or preset.dictionary_name,
        squares_horizontal=value(a.cols, preset.squares_horizontal),
        squares_vertical=value(a.rows, preset.squares_vertical),
        square_length=value(a.square_mm, preset.square_length * 1000) / 1000,
        marker_length=value(a.marker_mm, preset.marker_length * 1000) / 1000,
        legacy_pattern=a.legacy,
    )
    config.validate()
    return config


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    gui = commands.add_parser("gui", help="单目实时采集、标定和矫正")
    gui.add_argument(
        "--workspace", type=Path, default=Path("runs/gui"), help="每台相机使用自己的工作目录"
    )
    for name, help_text in [
        ("mono", "从图像目录或视频标定单目内参"),
        ("rig", "从同步图像目录或同步视频标定两路及以上相机"),
        ("undistort", "从内参 JSON 矫正图像或视频帧"),
    ]:
        p = commands.add_parser(name, help=help_text, description=help_text)
        p.add_argument("source", type=Path)
        p.add_argument("--out", type=Path, required=True, help="新建的输出目录")
        p.add_argument(
            "--step",
            type=int,
            default=1 if name == "undistort" else None,
            help="指定帧间隔。标定视频未指定时全程均匀抽取最多 80 帧",
        )
        p.add_argument("--limit", type=int, help="最多读取的采样帧数")
        if name == "undistort":
            p.add_argument("--intrinsics", type=Path, required=True)
            p.add_argument("--balance", type=float, default=0, help="0 到 1，越大保留视场越宽")
            continue
        p.add_argument("--model", choices=MODELS, required=True)
        p.add_argument(
            "--board",
            choices=tuple(PRESETS),
            default=DEFAULT_BOARD.pattern_type,
            help="默认 five（420 mm 五面工装），可选 charuco 单板或 chessboard 普通棋盘",
        )
        p.add_argument("--cols", type=int, help="横向方格数，普通棋盘填内角点数")
        p.add_argument("--rows", type=int, help="纵向方格数，普通棋盘填内角点数")
        p.add_argument("--square-mm", type=float, help="实际单格边长，毫米")
        p.add_argument("--marker-mm", type=float, help="ArUco 外框边长，毫米")
        p.add_argument("--dictionary", help="例如 DICT_5X5_100")
        p.add_argument(
            "--legacy", action="store_true", help="单块偶数行 ChArUco 使用 OpenCV 4.5 旧版布局"
        )
        p.add_argument("--preview", action="store_true", help="保存角点检测图")
        p.add_argument("--no-reject", action="store_true", help="关闭单目重投影误差离群筛选")
        if name == "rig":
            p.add_argument(
                "--fix-intrinsics",
                action="store_true",
                help="固定各路独立标定的内参，仅优化外参和各板位姿",
            )
            p.add_argument(
                "--lens",
                action="append",
                default=[],
                metavar="NAME=MODEL",
                help="按相机名覆盖默认镜头模型，可重复",
            )
            p.add_argument("--reference", help="参考相机名，默认为按名称排序的第一路")
            p.add_argument(
                "--aligned", action="store_true", help="确认同编号视频帧已同步，视频输入必填"
            )
    for name, (_, help_text) in ADAPTERS.items():
        commands.add_parser(name, help=help_text)
    return root


def rig_sources(a):
    if not a.source.is_dir():
        raise ValueError("rig 输入应为包含各相机的上级目录")
    paths = sorted(p for p in a.source.iterdir() if not p.name.startswith("."))
    folders = [p for p in paths if p.is_dir() and list_calibration_images(p)]
    videos = [p for p in paths if p.is_file() and p.suffix.lower() in VIDEOS]
    empty = [p.name for p in paths if p.is_dir() and p not in folders]
    if folders and empty:
        raise ValueError(f"相机目录中没有可读图像 {empty}")
    if folders and videos:
        raise ValueError("同一个 rig 目录请仅放相机图片目录或仅放视频")
    if videos:
        if not a.aligned:
            raise ValueError("请先同步视频。确认同编号帧是同一时刻后加 --aligned")
        metadata = []
        for p in videos:
            cap = cv2.VideoCapture(str(p))
            try:
                fps, count = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if not cap.isOpened() or fps <= 0 or count <= 0:
                    raise ValueError(f"无法确认帧率或帧数 {p}")
                metadata.append((round(fps, 3), count))
            finally:
                cap.release()
        if len(set(metadata)) != 1:
            raise ValueError(f"多路视频帧率或总帧数不一致 {metadata}")
    sources = {p.name: p for p in folders} if folders else {p.stem: p for p in videos}
    if len(sources) < 2 or len(sources) != len(folders or videos):
        raise ValueError("至少需要两个名称不同的相机目录或视频")
    if any(n in {".", "..", "rig.json"} for n in sources):
        raise ValueError("请更换相机名称")
    if a.reference is not None and a.reference not in sources:
        raise ValueError(f"参考相机不存在，可选 {list(sources)}")
    models = dict.fromkeys(sources, a.model)
    for entry in a.lens:
        name, _, model = entry.partition("=")
        if name not in sources or model not in MODELS:
            raise ValueError(f"无效的镜头配置 {entry}，可选相机 {list(sources)}，模型 {MODELS}")
        models[name] = model
    return sources, models


def undistort(a):
    info = load_calibration(a.intrinsics)
    size = tuple(info.get("image_size", []))
    if len(size) != 2 or not 0 <= a.balance <= 1:
        raise ValueError("需要有效的 image_size，balance 范围为 0 至 1")
    single = a.source.is_file() and a.source.suffix.lower() in IMAGE_EXTENSIONS
    seq = (
        [
            (
                a.source.name,
                cv2.imread(str(a.source), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION),
            )
        ]
        if single
        else samples(a.source, a.step, a.limit)
    )
    count = 0
    for name, image in seq:
        if image is None or image.shape[1::-1] != size:
            raise ValueError(f"无法解码 {name} 或与标定分辨率 {size} 不符")
        if count == 0:
            mx, my, K = create_undistort_maps(info, size, a.balance)
            a.out.mkdir(parents=True, exist_ok=False)
        path = a.out / (Path(name).stem + ".png")
        if not cv2.imwrite(str(path), cv2.remap(image, mx, my, cv2.INTER_LINEAR)):
            raise OSError(path)
        count += 1
    if not count:
        raise ValueError("没有可矫正的图像")
    save_json(
        a.out / "intrinsics.json",
        {"model": "pinhole", "image_size": list(size), "K": K.tolist(), "D": [[0.0]] * 5},
    )
    print(f"已保存 {count} 张矫正图和新投影内参至 {a.out.resolve()}")


def calibrate(a):
    cfg = board_config(a)
    rig = a.command == "rig"
    print(
        "标定板",
        {"five": "五面 ChArUco（420 mm）", "charuco": "单块 ChArUco", "chessboard": "普通棋盘格"}[
            cfg.pattern_type
        ],
    )
    sources, models = rig_sources(a) if rig else ({"mono": a.source}, {"mono": a.model})
    if not a.source.exists():
        raise FileNotFoundError(a.source)
    if next(iter(sources.values())).is_dir():
        a.step = a.step or 1
    if rig and a.source.resolve() in a.out.resolve().parents:
        raise ValueError("请将多目标定的输出保存在输入目录之外")
    a.out.mkdir(parents=True, exist_ok=False)
    solutions = {}
    # Subsample image folders on a common timeline so one missing file cannot shift a pair.
    timeline = None
    if rig and next(iter(sources.values())).is_dir() and (a.step != 1 or a.limit is not None):
        keys = sorted(
            {p.stem for folder in sources.values() for p in list_calibration_images(folder)}
        )
        timeline = set(keys[:: a.step][: a.limit])
    for name, path in sources.items():
        dest = a.out / name if rig else a.out
        solutions[name] = calibrate_source(
            path,
            cfg,
            models[name],
            None if rig else dest / "intrinsics.json",
            preview=dest / "detections" if a.preview else None,
            step=a.step,
            limit=a.limit,
            auto_reject=not a.no_reject,
            timeline=timeline,
        )
        r = solutions[name][0]
        print(
            ("单目初值 " if rig else "")
            + f"{name}  {r['model']}  {r['images_used']} 张  RMS {r['rms']:.4f} px  P95 {r['p95_px']:.4f} px  覆盖 {r['hull_fraction']:.1%}"
        )
        if r.get("panel_frames"):
            print("有效帧数", "  ".join(f"{label} {n}" for label, n in r["panel_frames"].items()))
        if r["recovered_poses"]:
            print("重新估计板面位姿", len(r["recovered_poses"]), "次")
        if not rig:
            for warning in r["warnings"]:
                print("提示", warning)
    if rig:
        from camcal.rig import solve_rig

        result, reports = solve_rig(solutions, a.reference, fix_intrinsics=a.fix_intrinsics)
        for name, report in reports.items():
            save_json(a.out / name / "intrinsics.json", report)
        print(result["backend"], "固定内参" if a.fix_intrinsics else "内外参联合优化")
        save_json(a.out / "rig.json", result)
        print(
            f"参考相机 {result['reference']}  共视 {result['shared_frames']} 帧  RMS {result['rms_px']:.4f} px  P95 {result['p95_px']:.4f} px"
        )
        for warning in result["warnings"]:
            print("提示", warning)
    print("标定结果", a.out.resolve())


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in ADAPTERS:
        script = Path(__file__).resolve().with_name(ADAPTERS[argv[0]][0])
        return subprocess.run([sys.executable, str(script), *argv[1:]], check=False).returncode
    ap = parser()
    a = ap.parse_args(argv)
    cv2.setNumThreads(4)
    try:
        if a.command == "gui":
            from camcal.gui import main as desktop

            return desktop(a.workspace)
        if (a.step is not None and a.step < 1) or (a.limit is not None and a.limit < 1):
            ap.error("step 和 limit 必须是正整数")
        if a.command == "undistort":
            undistort(a)
        else:
            calibrate(a)
    except (cv2.error, ValueError, RuntimeError, OSError, ImportError) as e:
        ap.error(str(e))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

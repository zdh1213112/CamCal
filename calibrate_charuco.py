"""Offline EGO-4B calibration with five 420 mm ChArUco boards or a single measured display."""

import argparse
import json
from pathlib import Path

import yaml

from camcal.angular import coverage_warnings, format_angular
from camcal.fixture import configuration, screen_configuration
from ego_calibration.capture import extract
from ego_calibration.evaluate import evaluate
from ego_calibration.solve import solve


def read_views(source, folder, limit, sync_us, grid):
    folder.mkdir()
    args = argparse.Namespace(
        source=source,
        out=folder,
        start=0,
        step=None,
        limit=limit,
        sync_us=sync_us,
        boards=len(grid["offsets"]),
        bag=False,
        device="cpu",
    )
    return extract(args, grid)


def print_comparison(stats):
    print("留出或独立验证集，各路出厂 → 候选重投影误差（px）")
    for key, candidate in stats["candidate"].items():
        factory = stats["factory"][key]
        print(
            f"cam_{key}   RMS {factory['rms_px']:.3f} → {candidate['rms_px']:.3f}"
            f"    P95 {factory['p95_px']:.3f} → {candidate['p95_px']:.3f}"
        )
        print("候选分区 RMS", format_angular(candidate["angular_errors"]))


def run(
    train,
    check,
    out,
    limit=120,
    sync_us=1000,
    screen_mm=None,
    *,
    filter_corners=False,
    baseline=None,
):
    if filter_corners and screen_mm is not None:
        raise ValueError("--filter-corners 仅适用于五面 ChArUco 工装")
    previous = None
    if baseline is not None:
        if check is None:
            raise ValueError("--baseline 需要另提供独立验证录像")
        baseline = Path(baseline)
        if baseline.is_dir():
            baseline = baseline / "cal/candidate.yaml"
        previous = yaml.safe_load(baseline.read_text())
        if not isinstance(previous, dict) or "cameras" not in previous:
            raise ValueError("请提供原 EGO 标定输出目录或 candidate.yaml")
    if limit < 12 or sync_us < 0:
        raise ValueError("每段至少抽取 12 组，时间容差不能为负数")
    for path in [train, check]:
        if path is not None and not path.exists():
            raise FileNotFoundError(path)
    if check and check.samefile(train):
        raise ValueError("训练和验证请使用不同录像")
    grid = configuration() if screen_mm is None else screen_configuration(screen_mm)
    out.mkdir(parents=True, exist_ok=False)
    data = read_views(train, out / "train", limit, sync_us, grid)
    report = solve(data, out / "cal", filter_corners=filter_corners)
    print("候选参数", out / "cal/candidate.yaml")
    print("训练集角点凸包占比", [f"{h:.1%}" for h in report["hull_fraction"]])
    if report["outlier_corners"]:
        print(f"训练集剔除 {len(report['outlier_corners'])} 个异常交点")
    print_comparison(report)
    for warning in report["warnings"]:
        print("注意", warning)
    if not check:
        print("只完成了训练录像内的分组验证，请另录一段进行独立验证。")
        return report
    verify = read_views(check, out / "check", limit, sync_us, grid)
    serial, other = (d["device"].get("serial_number") for d in (data, verify))
    if serial and other and serial != other:
        raise ValueError("训练和验证设备序列号不同")
    if not serial or not other:
        print("未取得完整序列号，请确认两段录像来自同一头环。")
    candidate = yaml.safe_load((out / "cal/candidate.yaml").read_text())
    stats, _ = evaluate(verify, candidate, None, baseline=previous)
    for name, camera in stats["candidate"].items():
        training = report["training"][name]["angular_errors"]
        gaps = coverage_warnings(training, camera["angular_errors"])
        stats["warnings"].extend(f"cam_{name} {w}" for w in gaps)
    stats["training_warnings"] = report["warnings"]
    if stats["warnings"] or report["warnings"]:
        stats["status"] = "review"
    if previous is not None:
        stats["baseline_comparison"]["source"] = str(baseline)
    (out / "comparison.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print("独立录像", check)
    print_comparison(stats)
    if previous is not None:
        comparison = stats["baseline_comparison"]
        print("基准对照", "请复核" if comparison["warnings"] else "已比较指标无退化")
    for warning in stats["warnings"]:
        print("注意", warning)
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("train", type=Path, help="MCAP file or EGOViewer directory")
    ap.add_argument("check", type=Path, nargs="?", help="separate validation recording")
    ap.add_argument("--out", type=Path, required=True, help="new run directory")
    ap.add_argument(
        "--limit", type=int, default=120, help="maximum synchronized samples per recording"
    )
    ap.add_argument("--sync-us", type=int, default=1000)
    ap.add_argument("--filter-corners", action="store_true", help="开启五面板训练集逐角点筛选")
    ap.add_argument("--baseline", type=Path, help="用同一段独立验证录像对照原 EGO 标定输出目录")
    ap.add_argument(
        "--screen-mm",
        type=float,
        nargs=2,
        metavar=("WIDTH", "HEIGHT"),
        help="单屏实拍时填棋盘横纵各十格的实测长度（毫米），不含白边",
    )
    a = ap.parse_args()
    run(
        a.train,
        a.check,
        a.out,
        a.limit,
        a.sync_us,
        a.screen_mm,
        filter_corners=a.filter_corners,
        baseline=a.baseline,
    )

"""Full-screen planar ChArUco target. Measure both axes before using the recording."""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from camcal.fixture import charuco


def raster(width, height, side=1200):
    # 10 squares across, marker/square ratio 4:5, 5 payload bits + 2 border cells.
    if side < 400 or side % 50 or side + 80 > min(width, height):
        raise ValueError("棋盘像素边长须为 50 的倍数、至少 400，四周留出至少 40 像素")
    canvas = np.full((height, width), 255, dtype=np.uint8)
    y, x = (height - side) // 2, (width - side) // 2
    canvas[y : y + side, x : x + side] = charuco(0).draw((side, side), marginSize=0)
    return canvas


def display(name, side, list_only=False):
    from PyQt5.QtCore import Qt
    from PyQt5.QtGui import QImage, QPixmap
    from PyQt5.QtWidgets import QApplication, QLabel

    QApplication.setAttribute(Qt.AA_DisableHighDpiScaling)
    app = QApplication([sys.argv[0]])
    screens = app.screens()
    for screen in screens:
        print(screen.name(), screen.size().width(), screen.size().height())
    if list_only:
        return 0
    if name:
        found = [s for s in screens if s.name() == name]
        if not found:
            raise ValueError("未找到指定显示器，请用 --list 核对名称")
        screen = found[0]
    else:
        screen = max(screens, key=lambda s: s.physicalSize().height())
    w, h = screen.size().width(), screen.size().height()
    if screen.devicePixelRatio() != 1:
        raise ValueError("请将显示器缩放设为 100%")
    canvas = raster(w, h, side)

    class Target(QLabel):
        def keyPressEvent(self, event):
            if event.key() in (Qt.Key_Escape, Qt.Key_Q):
                self.close()

    view = Target()
    view.setWindowTitle("EGO ChArUco")
    view.setWindowFlags(Qt.Window | Qt.FramelessWindowHint)
    view.setCursor(Qt.BlankCursor)
    view.setAlignment(Qt.AlignCenter)
    view.setGeometry(screen.geometry())
    view.winId()
    view.windowHandle().setScreen(screen)
    view.setPixmap(
        QPixmap.fromImage(QImage(canvas.data, w, h, canvas.strides[0], QImage.Format_Grayscale8))
    )
    print(
        f"显示在 {screen.name()}，棋盘 {side} × {side} px。请实测棋盘横纵各 10 格总长，不含白边。Esc 退出。",
        flush=True,
    )
    view.showFullScreen()
    return app.exec_()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    action = ap.add_mutually_exclusive_group()
    action.add_argument("--list", action="store_true", help="列出显示器")
    action.add_argument("--screen", help="显示器名称，默认选物理高度最大的屏幕")
    action.add_argument("--png", type=Path, help="仅导出 2560 × 1440 图案")
    ap.add_argument("--side", type=int, default=1200, help="棋盘区域像素边长")
    args = ap.parse_args()
    if args.png:
        if not cv2.imwrite(str(args.png), raster(2560, 1440, args.side)):
            raise OSError(args.png)
    else:
        sys.exit(display(args.screen, args.side, args.list))

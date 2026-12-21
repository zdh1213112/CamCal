"""Print and check five MultiCal-compatible boards in the local OpenCV 4.5 layout."""

import argparse
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.units import mm
from reportlab.pdfgen.canvas import Canvas

from camcal.fixture import (
    CONFIG,
    NAMES,
    Detector,
    charuco,
    configuration,
    object_points,
)

ROOT = Path(__file__).resolve().parent
PDF = ROOT / "boards/EGO-4B_ChArUco_420mm_A2.pdf"
VIEW = ROOT / "boards/charuco_420.png"
AR = cv2.aruco
DICT = AR.getPredefinedDictionary(AR.DICT_5X5_1000)


def draw_face(pdf, offset):
    # Scale-free vector cells. Odd squares are black. Board 0 starts at upper left.
    for row in range(10):
        for col in range(10):
            x, y = 10 + 40 * col, 497 - 40 * (row + 1)
            pdf.setFillGray(0)
            if (row + col) % 2:
                pdf.rect(x, y, 40, 40, fill=1, stroke=0)
                continue
            idx = offset + row * 5 + col // 2
            bits = AR.drawMarker(DICT, idx, 7)
            pdf.rect(x + 4, y + 4, 32, 32, fill=1, stroke=0)
            pdf.setFillGray(1)
            for r, c in zip(*np.where(bits == 255)):
                pdf.rect(
                    x + 4 + c * 32 / 7, y + 4 + (6 - r) * 32 / 7, 32 / 7, 32 / 7, fill=1, stroke=0
                )


def print_pdf(path, offsets):
    pdf = Canvas(str(path), pagesize=(420 * mm, 594 * mm), invariant=True)
    pdf.setTitle("EGO-4B | ChArUco | 420 mm | A2")
    for page, (start, (_, name)) in enumerate(zip(offsets, NAMES), 1):
        pdf.scale(mm, mm)
        pdf.setFillColorRGB(0.05, 0.16, 0.23)
        pdf.setFont("Helvetica-Bold", 9)
        pdf.drawString(16, 560, "EGO-4B    /    ChArUco    /    " + name)
        pdf.drawRightString(404, 560, f"{page:02d}   /   05")
        pdf.setFont("Helvetica", 5.3)
        pdf.drawString(
            16,
            541,
            "DICT_5X5_1000     |     OpenCV 4.5 legacy     |     10 x 10     |     40 mm square     |     32 mm marker",
        )
        pdf.drawRightString(404, 541, f"ID  {start} - {start + 49}")
        # Use both A2 long edges as the vertical trim edges. Keep the square white.
        pdf.setLineWidth(0.25)
        for y, sign in [(87, -1), (507, 1)]:
            pdf.line(12, y, 408, y)
            pdf.setFont("Helvetica", 3.8)
            pdf.drawCentredString(210, y + sign * 6 - 1.2, "TRIM    /    420 x 420 mm")
        pdf.setFont("Helvetica-Bold", 6.5)
        pdf.drawString(16, 53, "A2    /    PRINT AT 100%")
        pdf.setFont("Helvetica", 4.8)
        pdf.drawString(16, 38, "Check the 100 mm reference and the 400 x 400 mm chessboard.")
        pdf.drawString(
            16, 26, "Keep the full paper width. Trim the top and bottom. Label the back."
        )
        pdf.line(304, 42, 404, 42)
        for x in (304, 404):
            pdf.line(x, 39, x, 45)
        pdf.drawCentredString(354, 49, "100 mm")
        draw_face(pdf, start)
        pdf.showPage()
    pdf.save()


def verify(pdf, offsets, folder):
    subprocess.run(["pdftoppm", "-r", "101.6", "-gray", str(pdf), str(folder / "page")], check=True)
    paths = sorted(folder.glob("page-*.pgm"))
    assert len(paths) == 5
    params = AR.DetectorParameters_create()
    for key, value in yaml.safe_load(CONFIG.read_text())["aruco_params"].items():
        setattr(params, key, value)
    detector = Detector(configuration())
    seen = set()
    for path, start in zip(paths, offsets):
        img = cv2.imread(str(path), 0)
        points, ids, _ = AR.detectMarkers(img, DICT, parameters=params)
        assert (
            ids is not None and len(ids) == 50 and set(ids.ravel()) == set(range(start, start + 50))
        )
        seen.update(ids.ravel())
        for i, pts in zip(ids.ravel() - start, points):
            r, s = divmod(i, 5)
            c = 2 * s + r % 2
            xy = (np.array([10, 97]) + [40 * c, 40 * r] + 4) * 4
            np.testing.assert_allclose(
                pts[0], xy + [[0, 0], [128, 0], [128, 128], [0, 128]], atol=2
            )
        board = charuco(start)
        n, corners, indices = AR.interpolateCornersCharuco(points, ids - start, img, board)
        assert n == 81 and set(indices.ravel()) == set(range(81))
        pos = board.chessboardCorners[indices.ravel(), :2]
        expected = (np.array([10, 497]) + pos * [1000, -1000]) * 4
        np.testing.assert_allclose(corners[:, 0, :], expected, atol=1.6)
        # Verify the exact cropped target with the production detection code.
        cropped = img[87 * 4 : 507 * 4, : 420 * 4]
        ((face, local, detected),) = detector.detect(cropped)
        assert face == start // 50 and sorted(local) == list(range(81))
        np.testing.assert_allclose(
            detected, (object_points(local)[:, :2] * 1000 + 10) * 4, atol=1.6
        )
        print(f"ID {start}-{start + 49}: {len(ids)} codes, {n} chessboard corners OK")
    assert len(seen) == 250


def preview(offsets):
    # Generate the view from the same dictionary and MultiCal's board definitions.
    img = Image.new("RGB", (1700, 680), "#eff4f6")
    pen = ImageDraw.Draw(img)

    def label(x, y, msg, size, bold=False, color="#13334a", anchor="mm"):
        weight = "Bold" if bold else "Regular"
        font = ImageFont.truetype(
            f"/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc", size, index=2
        )
        pen.text((x, y), msg, font=font, anchor=anchor, fill=color)

    label(30, 42, "五面 ChArUco 标定板    /    420 mm", 36, True, anchor="lm")
    label(1670, 42, "下方放大每块板左上角的第一个码", 26, anchor="rm")
    for j, start in enumerate(offsets):
        x = 186 + 332 * j
        pen.rounded_rectangle((x - 160, 88, x + 160, 659), radius=14, fill="white")
        label(x, 124, NAMES[j][0] + "   " + str(start) + "–" + str(start + 49), 29, True)
        grid = charuco(start).draw((1400, 1400), marginSize=0)
        thumb = cv2.resize(grid, (280, 280), interpolation=cv2.INTER_AREA)
        img.paste(Image.fromarray(thumb), (x - 140, 165))
        pen.rectangle((x - 144, 161, x - 109, 196), outline="#e45a1d", width=3)
        img.paste(Image.fromarray(AR.drawMarker(DICT, start, 126)), (x - 63, 474))
        label(x, 628, f"ID {start}", 25, True, "#aa410f")
    img.save(VIEW)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify the published PDF without overwriting any boards",
    )
    args = parser.parse_args()
    offsets = configuration()["offsets"]
    if args.check:
        with tempfile.TemporaryDirectory() as tmp:
            verify(PDF, offsets, Path(tmp))
        return
    PDF.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=PDF.parent) as work:
        path = Path(work) / PDF.name
        print_pdf(path, offsets)
        verify(path, offsets, Path(work))
        preview(offsets)
        path.replace(PDF)


if __name__ == "__main__":
    main()

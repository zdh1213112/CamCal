import cv2
import numpy as np
import yaml
from reportlab.lib.units import mm
from reportlab.pdfgen.canvas import Canvas

from . import BOARDS, ROOT
from .capture import layout


def generate():
    g = yaml.safe_load((BOARDS / "aprilgrid.yaml").read_text())
    assert (g["tagSize"], g["tagRows"], g["tagCols"], g["tagSpacing"]) == (0.06, 6, 6, 1 / 3)
    dest = ROOT / "output/pdf"
    dest.mkdir(exist_ok=True, parents=True)
    pdf = Canvas(str(dest / "EGO-4B_A1.pdf"), pagesize=(594 * mm, 841 * mm))
    pdf.setTitle("EGO-4B | AprilGrid | 60 mm | A1")
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    for board, name in enumerate(["CENTER", "LEFT", "RIGHT", "TOP", "BOTTOM"]):
        pdf.scale(mm, mm)
        pdf.setFont("Helvetica-Bold", 12)
        pdf.drawString(37, 774, "EGO-4B    /    " + name)
        pdf.drawRightString(
            557, 774, f"0{board}    /    ID {board * 36:03d} - {board * 36 + 35:03d}"
        )
        pdf.setFont("Helvetica", 6)
        pdf.drawString(
            37,
            750,
            "AprilGrid    /    tag36h11    /    6 x 6    /    60 mm black edge    /    20 mm gap",
        )
        pdf.setLineWidth(0.35)
        for x, dx in [(37, -1), (557, 1)]:
            for y, dy in [(160.5, -1), (680.5, 1)]:
                pdf.line(x + dx * 2, y, x + dx * 12, y)
                pdf.line(x, y + dy * 2, x, y + dy * 12)
        for i, b, p in layout(g, 5):
            if b != board:
                continue
            x, y = p[3, :2] * 1000 + 60
            marker = cv2.aruco.generateImageMarker(d, i, 8)[::-1, ::-1]
            for r, c in zip(*np.where(marker == 0)):
                pdf.rect(37 + x + 7.5 * c, 680.5 - y - 7.5 * (r + 1), 7.5, 7.5, stroke=0, fill=1)
        pdf.setFont("Helvetica-Bold", 7)
        pdf.drawString(37, 90, "A1    /    100% ACTUAL SIZE")
        pdf.setFont("Helvetica", 6)
        pdf.drawString(37, 71, "Disable scaling. Check the 100 mm line before mounting.")
        pdf.drawString(37, 56, "Trim to 520 x 520 mm along the crop marks.")
        pdf.line(457, 76, 557, 76)
        for x in [457, 557]:
            pdf.line(x, 72, x, 80)
        pdf.drawCentredString(507, 87, "100 mm")
        pdf.showPage()
    pdf.save()


if __name__ == "__main__":
    generate()

"""Draw the AGENTIC_EVALUATION_PRO method (design plus r0.6 corrections).

Usage:
    python -m pip install reportlab
    python scripts/plot_agentic_pro_overview.py --out-dir output/pdf

Writes vector PDF and SVG. With Poppler's pdftoppm on PATH, also writes a PNG.
No video/model inputs are needed: this is a method schematic, not measured data.
All coordinates are points, specified from the top left for easy editing.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import shutil
import subprocess

from reportlab.graphics import renderPDF, renderSVG
from reportlab.graphics.shapes import Drawing, Polygon, PolyLine, Rect, String
from reportlab.lib.colors import HexColor
from reportlab.pdfbase.pdfmetrics import stringWidth


W, H = 540, 438
INK = "#172B3A"
MUTED = "#52616D"
BORDER = "#C5CED5"
BLUE = "#216A9A"
TEAL = "#16796E"
PURPLE = "#715397"
ORANGE = "#A45925"


class Figure:
    def __init__(self):
        self.drawing = Drawing(W, H)
        self.box(0, 0, W, H, fill="#FFFFFF", stroke=None, radius=0)

    def box(self, x, y, w, h, fill="#FFFFFF", stroke=BORDER, radius=5):
        self.drawing.add(Rect(
            x, H - y - h, w, h, rx=radius, ry=radius,
            fillColor=HexColor(fill),
            strokeColor=HexColor(stroke) if stroke else None,
            strokeWidth=0.65,
        ))

    def text(self, x, y, value, size=8, bold=False, color=INK,
             anchor="start", max_width=None):
        font = "Helvetica-Bold" if bold else "Helvetica"
        if max_width is not None and stringWidth(value, font, size) > max_width:
            raise ValueError(f"Text exceeds allocated width: {value!r}")
        self.drawing.add(String(
            x, H - y, value, fontName=font, fontSize=size,
            fillColor=HexColor(color), textAnchor=anchor,
        ))

    def lines(self, x, y, values, size=8, leading=11, **kwargs):
        for i, value in enumerate(values):
            self.text(x, y + i * leading, value, size=size, **kwargs)

    def path(self, points, color=MUTED, dashed=False, arrow=True, width=0.9):
        coords = [v for x, y in points for v in (x, H - y)]
        self.drawing.add(PolyLine(
            coords, strokeColor=HexColor(color), strokeWidth=width,
            strokeDashArray=[3, 2] if dashed else None, fillColor=None,
        ))
        if arrow:
            (ax, ay), (bx, by) = points[-2:]
            angle = math.atan2(by - ay, bx - ax)
            length, half_width = 4, 1.8
            px, py = bx - length * math.cos(angle), by - length * math.sin(angle)
            tri = [(bx, by), (px + half_width * math.sin(angle),
                                 py - half_width * math.cos(angle)),
                   (px - half_width * math.sin(angle),
                    py + half_width * math.cos(angle))]
            self.drawing.add(Polygon(
                [v for x, y in tri for v in (x, H - y)],
                fillColor=HexColor(color), strokeColor=None,
            ))

    def layer(self, y, tag, title, lines, accent, fill):
        self.box(35, y, 248, 44, fill=fill)
        self.box(43, y + 8, 22, 15, fill=accent, stroke=None, radius=3)
        self.text(54, y + 18.5, tag, size=8, bold=True,
                  color="#FFFFFF", anchor="middle")
        self.text(72, y + 17, title, size=9.5, bold=True, max_width=200)
        self.lines(72, y + 29, lines, size=7.6, leading=10, max_width=204)


def build_figure():
    f = Figure()
    f.text(12, 17, "Agentic Evaluation PRO", size=14, bold=True)
    f.text(12, 30, "Grounded annotations and event structure for evaluating video generations",
           size=8.5, color=MUTED)

    # Candidate-independent calibration; r0.6 measures L1 bank floors only.
    f.box(12, 40, 516, 50, fill="#F2F5F7")
    f.text(22, 54, "(a) Freeze the evaluation protocol", size=9.5, bold=True)
    f.lines(22, 67, [
        "Original: discover participants and freeze identities, exposure weights and outcome predicates.",
        "Original-only bank: raw statistics  >  thresholds  >  L1 annotation floors. Freeze before candidates.",
    ], size=8, leading=12, max_width=496)

    # Both videos enter the same per-video pipeline; the original is processed first.
    f.box(35, 105, 119, 30, fill="#EDF4FA", stroke=BLUE)
    f.text(94.5, 117, "Original video", size=9, bold=True, anchor="middle")
    f.text(94.5, 128, "process once; cache records", size=7, anchor="middle")
    f.box(164, 105, 119, 30, fill="#EDF7F4", stroke=TEAL)
    f.text(223.5, 117, "Generated video", size=9, bold=True, anchor="middle")
    f.text(223.5, 128, "process each candidate", size=7, anchor="middle")
    f.path([(159, 90), (159, 98), (94.5, 98), (94.5, 105)])
    f.path([(159, 98), (223.5, 98), (223.5, 105)])
    f.path([(94.5, 135), (94.5, 142), (159, 142)], arrow=False)
    f.path([(223.5, 135), (223.5, 142), (159, 142), (159, 162)])
    f.box(91, 146, 136, 11, fill="#FFFFFF", stroke=None, radius=0)
    f.text(159, 154, "(b) Same L1-L4, independently", size=8,
           bold=True, anchor="middle")
    f.lines(319, 112, ["Inputs on each side", "Frames + crops + perception caches",
                      "Timeline + frozen participant identities"], size=8,
            leading=11, max_width=205)

    layers = [
        (162, "L1", "Anomaly annotation", ["Tool proposals + MLLM window scan",
             "Ground, deduplicate; confirm with two blind looks"], BLUE, "#EDF4FA"),
        (216, "L2", "Interaction detection", ["1 s windows; 0.5 s stride on each video's clock",
             "Grounded tuples  >  merged interaction spans"], TEAL, "#EDF7F4"),
        (270, "L3", "Event structure", ["Change points  >  events + outcome predicates",
             "Causal hypotheses with signed onset latency"], PURPLE, "#F3EFF8"),
        (324, "L4", "Causal plausibility", ["Applicability gates  >  pre-checks + visual rubric",
             "Verdicts cite anomalies; code stamps impact"], ORANGE, "#FBF3EB"),
    ]
    for args in layers:
        f.layer(*args)
    for y in (206, 260, 314):
        f.path([(159, y), (159, y + 10)])

    # A narrow return route makes the confirmation loop explicit.
    f.path([(35, 346), (21, 346), (21, 184), (35, 184)],
           color=ORANGE, dashed=True)
    # Vertical label in the left margin, separate from the arrow route.
    from reportlab.graphics.shapes import Group
    label = Group(String(0, 0, "New anomaly candidates: confirm through L1",
                         fontName="Helvetica", fontSize=7,
                         fillColor=HexColor(ORANGE)))
    label.translate(12, H - 340)
    label.rotate(90)
    f.drawing.add(label)

    # All record types feed the pairwise comparison, not just L4 verdicts.
    for y in (184, 238, 292, 346):
        f.path([(283, y), (299, y)], arrow=False)
    f.path([(299, 184), (299, 346)], arrow=False)
    f.path([(299, 211), (314, 211)])

    f.box(314, 151, 214, 124, fill="#F2F5F9", stroke=BLUE)
    f.text(324, 166, "(c) L5  Compare the two structures", size=9.2, bold=True,
           max_width=194)
    f.lines(324, 181, [
        "1   Estimate tempo (DTW: time alignment only)",
        "2   Match spans by participant-aware assignment",
        "3   Measure order and timing separately",
        "4   Compare events, links and frozen outcomes",
    ], size=7.7, leading=12, max_width=194)
    f.path([(324, 226), (518, 226)], arrow=False, color=BORDER, width=0.65)
    f.lines(324, 239, [
        "Matched / substituted / missing / hallucinated",
        "Typed explanations with cited evidence",
        "Fidelity uses the full reference future.",
    ], size=7.7, leading=12, max_width=194)

    f.path([(421, 275), (421, 291)])
    # Physical scores read per-video records as well as the paired baseline.
    f.path([(299, 346), (306, 346), (306, 324), (314, 324)])
    f.box(314, 291, 214, 77, fill="#FFFFFF", stroke=TEAL)
    f.text(324, 306, "(d) Scores computed by code", size=9.2, bold=True)
    f.text(324, 320, "Physical plausibility", size=8, bold=True, color=TEAL)
    f.text(324, 331, "Paired anomaly quality; plausibility rate", size=7.7)
    f.text(324, 345, "Reference fidelity", size=8, bold=True, color=BLUE)
    f.text(324, 356, "Interaction / event / causal F1; outcome agreement", size=7.4)

    f.box(12, 382, 516, 44, fill="#F2F5F7")
    f.text(22, 395, "Evidence discipline across every layer", size=8.6, bold=True)
    f.text(22, 407, "Observed (present / absent)  |  Unobservable  |  Unresolved  |  Omitted",
           size=8, max_width=496)
    f.text(22, 419, "Conservative headlines + coverage; missing-evidence bounds are separate from bootstrap CIs.",
           size=7.8, max_width=496)
    return f.drawing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("output/pdf"))
    parser.add_argument("--dpi", type=int, default=300, help="PNG resolution")
    parser.add_argument("--no-png", action="store_true")
    args = parser.parse_args()
    if args.dpi <= 0:
        parser.error("--dpi must be positive")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.out_dir / "agentic_pro_overview"
    drawing = build_figure()
    renderPDF.drawToFile(drawing, str(stem.with_suffix(".pdf")),
                         title="Agentic Evaluation PRO: method overview", author="")
    renderSVG.drawToFile(drawing, str(stem.with_suffix(".svg")))
    print(f"Vector PDF: {stem.with_suffix('.pdf').resolve()}")
    print(f"Editable SVG: {stem.with_suffix('.svg').resolve()}")
    if not args.no_png:
        renderer = shutil.which("pdftoppm")
        if renderer:
            subprocess.run([renderer, "-png", "-singlefile", "-r", str(args.dpi),
                            str(stem.with_suffix(".pdf")), str(stem)], check=True)
            print(f"PNG preview: {stem.with_suffix('.png').resolve()}")
        else:
            print("PNG skipped: install Poppler (pdftoppm), or use the vector PDF/SVG.")


if __name__ == "__main__":
    main()

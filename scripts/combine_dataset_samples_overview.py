"""Combine DatasetSamplesC.pdf and fig_dataset_overview_all.pdf vertically.

Top row: DatasetSamplesC.pdf (video sample strips)
Bottom row: fig_dataset_overview_all.pdf (2x4 dataset distribution charts)

Outputs:
- assets/dataset_stats/figures/VewomOODDataset.pdf
- assets/dataset_stats/figures/VewomOODDataset.png
"""

import argparse
from pathlib import Path
import pymupdf

ROOT = Path(__file__).resolve().parent.parent
STATS = ROOT / "assets" / "dataset_stats"
FIGS = STATS / "figures"


def combine_dataset_figures(
    top_pdf_path: Path = FIGS / "DatasetSamplesC.pdf",
    bottom_pdf_path: Path = FIGS / "fig_dataset_overview_all.pdf",
    output_pdf_path: Path = FIGS / "VewomOODDataset.pdf",
    output_png_path: Path = FIGS / "VewomOODDataset.png",
    gap: float = 18.0,
    dpi: int = 200,
):
    """Combine top and bottom PDF pages with vector fidelity into a single PDF and PNG."""
    if not top_pdf_path.exists():
        raise FileNotFoundError(f"Top PDF not found: {top_pdf_path}")
    if not bottom_pdf_path.exists():
        raise FileNotFoundError(f"Bottom PDF not found: {bottom_pdf_path}")

    doc1 = pymupdf.open(top_pdf_path)
    doc2 = pymupdf.open(bottom_pdf_path)

    r1 = doc1[0].rect
    r2 = doc2[0].rect

    # Use the top PDF's width as the target coordinate system width
    target_w = r1.width
    s1 = target_w / r1.width
    h1 = r1.height * s1

    s2 = target_w / r2.width
    h2 = r2.height * s2

    total_h = h1 + gap + h2

    out_doc = pymupdf.open()
    page = out_doc.new_page(width=target_w, height=total_h)

    # Top row: DatasetSamplesC
    rect1 = pymupdf.Rect(0, 0, target_w, h1)
    page.show_pdf_page(rect1, doc1, 0)

    # Bottom row: fig_dataset_overview_all
    rect2 = pymupdf.Rect(0, h1 + gap, target_w, h1 + gap + h2)
    page.show_pdf_page(rect2, doc2, 0)

    output_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    out_doc.save(output_pdf_path)
    print(f"[combine] Saved PDF: {output_pdf_path}")

    # Render PNG from vector combined document
    pix = page.get_pixmap(dpi=dpi)
    pix.save(output_png_path)
    print(f"[combine] Saved PNG: {output_png_path} ({pix.width}x{pix.height})")


def main():
    parser = argparse.ArgumentParser(description="Combine DatasetSamplesC and dataset overview figures")
    parser.add_argument("--top", type=Path, default=FIGS / "DatasetSamplesC.pdf", help="Path to top PDF")
    parser.add_argument("--bottom", type=Path, default=FIGS / "fig_dataset_overview_all.pdf", help="Path to bottom PDF")
    parser.add_argument("--out-pdf", type=Path, default=FIGS / "VewomOODDataset.pdf", help="Output PDF path")
    parser.add_argument("--out-png", type=Path, default=FIGS / "VewomOODDataset.png", help="Output PNG path")
    parser.add_argument("--gap", type=float, default=18.0, help="Vertical gap between rows in points")
    parser.add_argument("--dpi", type=int, default=200, help="Render DPI for PNG")
    args = parser.parse_args()

    combine_dataset_figures(
        top_pdf_path=args.top,
        bottom_pdf_path=args.bottom,
        output_pdf_path=args.out_pdf,
        output_png_path=args.out_png,
        gap=args.gap,
        dpi=args.dpi,
    )


if __name__ == "__main__":
    main()

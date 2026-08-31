
"""PDF output helpers for the manuscript display items (2026-08-22)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mimage
import matplotlib.pyplot as plt
from PIL import Image

MIN_DPI = 300.0


def save_pdf(figure, pdf_path: Path, dpi: int = 300, rasterize_axes=()) -> Path:
    pdf_path = Path(pdf_path)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    for axes in rasterize_axes:
        for artist in list(axes.collections) + list(axes.images):
            artist.set_rasterized(True)
    figure.savefig(pdf_path, dpi=dpi, bbox_inches="tight")
    print(f"  wrote {pdf_path}")
    return pdf_path


def wrap_png(png_path: Path, pdf_path: Path | None = None,
             min_dpi: float = MIN_DPI) -> Path:
    png_path = Path(png_path)
    if pdf_path is None:
        pdf_path = png_path.with_suffix(".pdf")
    with Image.open(png_path) as image:
        width_px, height_px = image.size
        native = float(image.info.get("dpi", (0.0, 0.0))[0] or 0.0)
    dpi = max(round(native), min_dpi) if native else min_dpi
    pixels = mimage.imread(png_path)
    figure = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi)
    figure.figimage(pixels, xo=0, yo=0, origin="upper")
    figure.savefig(pdf_path, dpi=dpi)
    plt.close(figure)
    return pdf_path


"""Supplementary Figs. S15-S23 — one sheet per continental window."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
CLIMATE_WD = Path(__file__).resolve().parents[1]
SOURCE = CLIMATE_WD / "kmeans_region" / "graphs" / "clip_continents9"
DESTINATION = HERE / "regional"
MAIN_FIGURES = HERE

SCENARIOS = ("ssp126", "ssp245", "ssp370")
SCENARIO_LABELS = {"ssp126": "SSP1-2.6", "ssp245": "SSP2-4.5",
                   "ssp370": "SSP3-7.0"}
REGIONS = ("NAM", "SAM", "EUR", "AFR", "WCA", "NAS", "EAS", "SAS", "OCE")
FIRST_NUMBER = 15
GAP = 24
LABEL_BAND = 8
VMIN_KM, VMAX_KM = 50.0, 20_000.0
CMAP = "turbo"


def load_font(size: int, bold: bool = True):
    candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    )
    for candidate in candidates if bold else candidates[1:]:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def render_colorbar(width_px: int) -> Image.Image:
    sys.path.insert(0, str(CLIMATE_WD / "kmeans"))
    import mapping

    mapping.configure_matplotlib()
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.ticker import LogFormatterMathtext

    shrink, aspect = 0.55, 45.0
    figure_width, figure_height = 9.0, 0.72
    bar_height_in = shrink * figure_width / aspect
    figure = plt.figure(figsize=(figure_width, figure_height))
    axes = figure.add_axes((
        (1.0 - shrink) / 2.0,
        0.62,
        shrink,
        bar_height_in / figure_height,
    ))
    mappable = ScalarMappable(
        norm=mapping.log_norm(VMIN_KM, VMAX_KM), cmap=CMAP
    )
    bar = figure.colorbar(mappable, cax=axes, orientation="horizontal")
    bar.formatter = LogFormatterMathtext(10)
    bar.update_ticks()
    bar.ax.set_xlabel(
        "Median analogue distance (km)", fontsize=9
    )
    bar.ax.tick_params(labelsize=8)
    bar.outline.set_linewidth(0.4)
    with tempfile.NamedTemporaryFile(suffix=".png") as handle:
        figure.savefig(handle.name, dpi=300, facecolor="white")
        plt.close(figure)
        strip = Image.open(handle.name).convert("RGB")
        strip.load()
    height = round(strip.height * width_px / strip.width)
    return strip.resize((width_px, height), Image.LANCZOS)


def load_panels(region: str) -> list[Image.Image]:
    panels = []
    for scenario in SCENARIOS:
        path = SOURCE / f"kmeans_{scenario}_2071.2100_{region}_clip.png"
        if not path.exists():
            raise SystemExit(f"missing source map: {path}")
        panels.append(Image.open(path).convert("RGB"))
    return panels


def build_sheet(region: str) -> Image.Image:
    panels = load_panels(region)


    height = min(image.height for image in panels)
    scaled = []
    for image in panels:
        if image.height != height:
            width = round(image.width * height / image.height)
            image = image.resize((width, height), Image.LANCZOS)
        scaled.append(image)

    total_width = sum(image.width for image in scaled) + GAP * (len(scaled) - 1)
    font = load_font(max(28, total_width // 90))
    band = font.size + 2 * LABEL_BAND
    colorbar = render_colorbar(total_width)

    sheet = Image.new(
        "RGB", (total_width, band + height + colorbar.height), "white"
    )
    draw = ImageDraw.Draw(sheet)
    offset = 0
    for letter, image in zip("abc", scaled):
        draw.text((offset + LABEL_BAND, LABEL_BAND), f"({letter})",
                  fill="black", font=font)
        sheet.paste(image, (offset, band))
        offset += image.width + GAP
    sheet.paste(colorbar, (0, band + height))
    return sheet


def colorbar_from_fig5(width_px: int) -> Image.Image:
    import numpy as np

    fig5 = Image.open(CLIMATE_WD / "kmeans" / "graphs" / "maps" / "kmeans"
                      / "kmeans_panels_distance.png").convert("RGB")
    grey = np.asarray(fig5.convert("L"))
    content = np.flatnonzero((grey < 245).any(axis=1))
    start = bottom = int(content[-1])
    for row in reversed(content):


        if start - row > 50:
            break
        start = int(row)
    block = fig5.crop((0, max(0, start - 6),
                       fig5.width, min(fig5.height, bottom + 7)))
    height = round(block.height * width_px / block.width)
    return block.resize((width_px, height), Image.LANCZOS)


def build_column(region: str) -> Image.Image:
    panels = load_panels(region)

    width = min(image.width for image in panels)
    scaled = []
    for image in panels:
        if image.width != width:
            height = round(image.height * width / image.width)
            image = image.resize((width, height), Image.LANCZOS)
        scaled.append(image)


    letter_font = load_font(max(28, round(width * 61 / 1928)))
    scenario_font = load_font(max(26, round(width * 56 / 1928)), bold=False)
    band = letter_font.size + 2 * LABEL_BAND
    colorbar = colorbar_from_fig5(width)

    total_height = (sum(band + image.height for image in scaled)
                    + GAP * (len(scaled) - 1) + colorbar.height)
    sheet = Image.new("RGB", (width, total_height), "white")
    draw = ImageDraw.Draw(sheet)
    offset = 0
    for letter, scenario, image in zip("abc", SCENARIOS, scaled):
        baseline = offset + LABEL_BAND + letter_font.size
        label = f"({letter})"
        draw.text((LABEL_BAND, baseline), label,
                  fill="black", font=letter_font, anchor="ls")
        x = LABEL_BAND + draw.textlength(label, font=letter_font)
        draw.text((x + round(0.5 * scenario_font.size), baseline),
                  SCENARIO_LABELS[scenario],
                  fill="black", font=scenario_font, anchor="ls")
        sheet.paste(image, (0, offset + band))
        offset += band + image.height + GAP
    sheet.paste(colorbar, (0, total_height - colorbar.height))
    return sheet


def main() -> None:
    fig6_only = "--fig6-only" in sys.argv[1:]
    if not fig6_only:
        DESTINATION.mkdir(parents=True, exist_ok=True)
        for index, region in enumerate(REGIONS):
            sheet = build_sheet(region)
            number = FIRST_NUMBER + index
            destination = DESTINATION / f"figS{number}_regional_{region}.png"
            sheet.save(destination, optimize=True)
            print(f"  wrote {destination} ({sheet.width}x{sheet.height})")
    fig6 = MAIN_FIGURES / "fig6_kmeans_eastasia.png"
    column = build_column("EAS")
    column.save(fig6, optimize=True)
    print(f"  wrote {fig6} ({column.width}x{column.height}, main-text Figure 6)")


if __name__ == "__main__":
    main()

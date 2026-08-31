
"""Figure 3 — Köppen flow of every land cell's climate type to its analogue's."""

from __future__ import annotations

import sys
from pathlib import Path

ARTICLE_DIR = Path(__file__).resolve().parent
SUPP_DIR = ARTICLE_DIR
CLIMATE_WD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CLIMATE_WD / "statistics"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import c9_koppen_flow as c9
import viz_common as common
import figure_pdf

def main() -> None:
    common.configure()
    products = common.load_products(common.SCENARIOS, common.PERIODS)
    print("  classifying the 1985-2014 reference normals")
    detailed, families = c9.present_classification(
        products[0].latitude, products[0].longitude
    )
    matrices = [
        c9.transition_matrix(product, families, common.DEFAULT_THRESHOLD)
        for product in products
    ]
    colors = common.family_colors()
    by_scenario = {
        product.scenario: (product, matrix)
        for product, matrix in zip(products, matrices)
    }


    product, matrix = by_scenario["ssp370"]
    figure = plt.figure(figsize=(11.0, 7.8))
    grid = figure.add_gridspec(1, 1, top=0.955, bottom=0.03)
    axes = figure.add_subplot(grid[0])
    c9.draw_alluvial(axes, matrix, colors, minimum_fraction=0.15)
    common.save(figure, ARTICLE_DIR / "fig3_koppen_flow.png", dpi=300)
    figure_pdf.save_pdf(figure, ARTICLE_DIR / "fig3_koppen_flow.pdf")
    plt.close(figure)
    print(f"  wrote {ARTICLE_DIR / 'fig3_koppen_flow.png'}")


    figure = plt.figure(figsize=(11.0, 15.6))
    grid = figure.add_gridspec(
        2, 1, hspace=0.16, top=0.965, bottom=0.02, left=0.045, right=0.985
    )
    for index, scenario in enumerate(("ssp126", "ssp245")):
        product, matrix = by_scenario[scenario]
        axes = figure.add_subplot(grid[index])
        c9.draw_alluvial(axes, matrix, colors, minimum_fraction=0.15)
        axes.set_title(
            f"({chr(ord('a') + index)})  {product.label}",
            fontsize=12, loc="left", pad=22,
        )
    SUPP_DIR.mkdir(parents=True, exist_ok=True)
    common.save(figure, SUPP_DIR / "figS9_koppen_flow_low_scenarios.png", dpi=300)
    figure_pdf.save_pdf(figure, SUPP_DIR / "figS9_koppen_flow_low_scenarios.pdf")
    plt.close(figure)
    print(f"  wrote {SUPP_DIR / 'figS9_koppen_flow_low_scenarios.png'}")


if __name__ == "__main__":
    main()

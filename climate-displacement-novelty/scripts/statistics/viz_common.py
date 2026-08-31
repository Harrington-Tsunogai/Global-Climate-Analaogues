
"""Adapter supplying the ``viz_common`` API that ``c9_koppen_flow`` imports."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_NOVELTY_DIR = Path(__file__).resolve().parent.parent / "novelty"
if str(_NOVELTY_DIR) not in sys.path:
    sys.path.insert(0, str(_NOVELTY_DIR))

import novelty_common as _common
import koppen as _koppen


SCENARIOS = _common.SCENARIOS
PERIODS = _common.PERIODS
ANALOGUE_DIR = _common.ANALOGUE_DIR
GRAPH_DIR = _common.GRAPH_DIR
HISTORICAL_FILE = _common.HISTORICAL_FILE
HISTORICAL_PERIOD = _common.HISTORICAL_PERIOD
DEFAULT_THRESHOLD = _common.DEFAULT_THRESHOLD
INK = _common.INK
MUTED_INK = _common.MUTED_INK
read_monthly_climate = _common.read_monthly_climate
configure = _common.configure
recessive_axes = _common.recessive_axes
save = _common.save
write_csv = _common.write_csv
area_share = _common.area_share
product_label = _common.product_label
period_filename = _common.period_filename


KOPPEN_CLASSES = _koppen.KOPPEN_CLASSES
KOPPEN_FAMILIES = _koppen.KOPPEN_FAMILIES
KOPPEN_FAMILY_LABELS = _koppen.KOPPEN_FAMILY_LABELS
KOPPEN_GROUPS = _koppen.KOPPEN_GROUPS
family_colors = _koppen.family_colors
koppen_family_index = _koppen.koppen_family_index
koppen_group_index = _koppen.koppen_group_index


def koppen_from_climate(climate, period: str) -> np.ndarray:
    return _koppen.koppen_classify(
        climate.tas_celsius,
        climate.precipitation_mm(period),
        climate.latitude,
    )


@dataclass
class Product:

    scenario: str
    period: str
    latitude: np.ndarray
    longitude: np.ndarray
    sigma: np.ndarray
    land: np.ndarray
    flat_index: np.ndarray
    area_km2: np.ndarray

    @property
    def label(self) -> str:
        return _common.product_label(self.scenario, self.period)

    @property
    def shape(self) -> tuple[int, int]:
        return self.sigma.shape


def load_products(scenarios, periods, directory=None) -> list[Product]:
    import netCDF4

    directory = Path(directory) if directory is not None else ANALOGUE_DIR
    products: list[Product] = []
    for path in _common.discover_products(scenarios, periods, directory):
        base = _common.read_analogues(path)
        with netCDF4.Dataset(path) as source:
            source.set_auto_mask(False)
            flat_index = np.asarray(
                source["analogue_flat_index"][:], dtype=np.int64
            )
        products.append(
            Product(
                scenario=base.scenario,
                period=base.period,
                latitude=base.latitude,
                longitude=base.longitude,
                sigma=base.sigma,
                land=base.land,
                flat_index=flat_index,
                area_km2=base.area_km2,
            )
        )
    return products

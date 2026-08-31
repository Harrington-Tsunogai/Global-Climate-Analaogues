
"""Koppen-Geiger classification, self-contained for the novelty_A suite."""

from __future__ import annotations

import contextlib
import warnings

import numpy as np


@contextlib.contextmanager
def _quiet_reductions():
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        with np.errstate(invalid="ignore", divide="ignore"):
            yield


KOPPEN_CLASSES = (
    "Af", "Am", "Aw",
    "BWh", "BWk", "BSh", "BSk",
    "Csa", "Csb", "Csc", "Cwa", "Cwb", "Cwc", "Cfa", "Cfb", "Cfc",
    "Dsa", "Dsb", "Dsc", "Dsd", "Dwa", "Dwb", "Dwc", "Dwd",
    "Dfa", "Dfb", "Dfc", "Dfd",
    "ET", "EF",
)
KOPPEN_INDEX = {name: number for number, name in enumerate(KOPPEN_CLASSES)}


KOPPEN_FAMILIES = (
    "Af", "Am", "Aw", "BW", "BS", "Cs", "Cw", "Cf", "Ds", "Dw", "Df", "ET", "EF"
)
KOPPEN_FAMILY_LABELS = {
    "Af": "Af  rainforest",
    "Am": "Am  monsoon",
    "Aw": "Aw  savanna",
    "BW": "BW  desert",
    "BS": "BS  steppe",
    "Cs": "Cs  mediterranean",
    "Cw": "Cw  dry-winter temperate",
    "Cf": "Cf  humid temperate",
    "Ds": "Ds  dry-summer continental",
    "Dw": "Dw  dry-winter continental",
    "Df": "Df  humid continental",
    "ET": "ET  tundra",
    "EF": "EF  ice cap",
}
KOPPEN_FAMILY_INDEX = {name: number for number, name in enumerate(KOPPEN_FAMILIES)}

KOPPEN_GROUPS = ("A", "B", "C", "D", "E")
KOPPEN_GROUP_LABELS = {
    "A": "A tropical",
    "B": "B arid",
    "C": "C temperate",
    "D": "D continental",
    "E": "E polar/alpine",
}


KOPPEN_GROUP_COLORS = {
    "A": "#009E73",
    "B": "#E69F00",
    "C": "#0072B2",
    "D": "#CC79A7",
    "E": "#56B4E9",
}


def koppen_classify(
    temperature_c: np.ndarray, precipitation_mm: np.ndarray, latitude: np.ndarray
) -> np.ndarray:
    temperature = np.asarray(temperature_c, dtype=np.float64)
    precipitation = np.asarray(precipitation_mm, dtype=np.float64)
    if temperature.shape != precipitation.shape or temperature.shape[0] != 12:
        raise ValueError("expected (12, lat, lon) temperature and precipitation")
    if np.shape(latitude)[0] != temperature.shape[1]:
        raise ValueError("latitude does not match the temperature grid")

    valid = np.all(np.isfinite(temperature), axis=0) & np.all(
        np.isfinite(precipitation), axis=0
    )
    with _quiet_reductions():
        annual_temperature = np.nanmean(temperature, axis=0)
        annual_precipitation = np.nansum(precipitation, axis=0)
        t_cold = np.nanmin(temperature, axis=0)
        t_hot = np.nanmax(temperature, axis=0)
        months_above_10 = np.sum(temperature > 10.0, axis=0)
        p_dry = np.nanmin(precipitation, axis=0)


    northern = (np.asarray(latitude) >= 0.0)[:, None] & np.ones(
        temperature.shape[1:], dtype=bool
    )
    april_september = np.zeros(12, dtype=bool)
    april_september[3:9] = True
    summer_mask = np.where(
        northern[None, :, :],
        april_september[:, None, None],
        ~april_september[:, None, None],
    )

    def half_year(values, mask, reducer):
        filled = np.where(mask, values, np.nan)
        with _quiet_reductions():
            return reducer(filled, axis=0)

    p_summer = half_year(precipitation, summer_mask, np.nansum)
    p_winter = half_year(precipitation, ~summer_mask, np.nansum)
    p_summer_dry = half_year(precipitation, summer_mask, np.nanmin)
    p_summer_wet = half_year(precipitation, summer_mask, np.nanmax)
    p_winter_dry = half_year(precipitation, ~summer_mask, np.nanmin)
    p_winter_wet = half_year(precipitation, ~summer_mask, np.nanmax)

    with _quiet_reductions():
        summer_share = np.where(
            annual_precipitation > 0, p_summer / annual_precipitation, 0.0
        )
        winter_share = np.where(
            annual_precipitation > 0, p_winter / annual_precipitation, 0.0
        )
    threshold = np.where(
        summer_share >= 0.7,
        2.0 * annual_temperature + 28.0,
        np.where(
            winter_share >= 0.7, 2.0 * annual_temperature, 2.0 * annual_temperature + 14.0
        ),
    )

    result = np.full(temperature.shape[1:], -1, dtype=np.int16)

    def assign(mask, name):
        result[mask & valid & (result < 0)] = KOPPEN_INDEX[name]


    arid = annual_precipitation < 10.0 * threshold
    desert = arid & (annual_precipitation < 5.0 * threshold)
    hot = annual_temperature >= 18.0
    assign(desert & hot, "BWh")
    assign(desert & ~hot, "BWk")
    assign(arid & ~desert & hot, "BSh")
    assign(arid & ~desert & ~hot, "BSk")

    tropical = ~arid & (t_cold >= 18.0)
    assign(tropical & (p_dry >= 60.0), "Af")
    monsoon = (
        tropical & (p_dry < 60.0) & (p_dry >= 100.0 - annual_precipitation / 25.0)
    )
    assign(monsoon, "Am")
    assign(tropical & (p_dry < 60.0), "Aw")


    dry_summer = (p_summer_dry < 40.0) & (p_summer_dry < p_winter_wet / 3.0)
    dry_winter = p_winter_dry < p_summer_wet / 10.0

    third_a = t_hot >= 22.0
    third_b = ~third_a & (months_above_10 >= 4)
    third_c = ~third_a & ~third_b
    third_d = t_cold < -38.0

    temperate = ~arid & ~tropical & (t_hot > 10.0) & (t_cold > 0.0) & (t_cold < 18.0)
    continental = ~arid & ~tropical & (t_hot > 10.0) & (t_cold <= 0.0)

    for group, group_mask in (("C", temperate), ("D", continental)):
        for second, second_mask in (
            ("s", dry_summer),
            ("w", ~dry_summer & dry_winter),
            ("f", ~dry_summer & ~dry_winter),
        ):
            base = group_mask & second_mask
            assign(base & third_a, f"{group}{second}a")
            assign(base & third_b, f"{group}{second}b")
            if group == "D":
                assign(base & third_c & third_d, f"{group}{second}d")
            assign(base & third_c, f"{group}{second}c")

    polar = ~arid & (t_hot <= 10.0)
    assign(polar & (t_hot > 0.0), "ET")
    assign(polar & (t_hot <= 0.0), "EF")
    return result


def koppen_family_index(class_index: np.ndarray) -> np.ndarray:
    lookup = np.array(
        [KOPPEN_FAMILY_INDEX[name[:2]] for name in KOPPEN_CLASSES], dtype=np.int16
    )
    result = np.full(np.shape(class_index), -1, dtype=np.int16)
    valid = np.asarray(class_index) >= 0
    result[valid] = lookup[np.asarray(class_index)[valid]]
    return result


def koppen_group_index(class_index: np.ndarray) -> np.ndarray:
    lookup = np.array(
        [KOPPEN_GROUPS.index(name[0]) for name in KOPPEN_CLASSES], dtype=np.int16
    )
    result = np.full(np.shape(class_index), -1, dtype=np.int16)
    valid = np.asarray(class_index) >= 0
    result[valid] = lookup[np.asarray(class_index)[valid]]
    return result


def family_group_index() -> np.ndarray:
    return np.array(
        [KOPPEN_GROUPS.index(name[0]) for name in KOPPEN_FAMILIES], dtype=np.int16
    )


_D65 = np.array([0.3127 / 0.3290, 1.0, (1.0 - 0.3127 - 0.3290) / 0.3290])
_RGB_TO_XYZ = np.array(
    [
        [0.4123908, 0.3575843, 0.1804808],
        [0.2126390, 0.7151687, 0.0721923],
        [0.0193339, 0.1191920, 0.9503041],
    ]
)


def _to_linear(color) -> np.ndarray:
    import matplotlib.colors as mcolors

    srgb = np.asarray(mcolors.to_rgb(color), dtype=np.float64)
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


def _from_linear(linear: np.ndarray):
    import matplotlib.colors as mcolors

    clipped = np.clip(linear, 0.0, 1.0)
    srgb = np.where(
        clipped <= 0.0031308, clipped * 12.92, 1.055 * clipped ** (1 / 2.4) - 0.055
    )
    return mcolors.to_hex(np.clip(srgb, 0.0, 1.0))


def shade(color, lightness: float):
    ratio = (_RGB_TO_XYZ @ _to_linear(color)) / _D65
    f = np.where(ratio > 216 / 24389, np.cbrt(ratio), (24389 / 27 * ratio + 16) / 116)
    lab = np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])
    lab[0] = float(np.clip(lab[0] * lightness, 0.0, 100.0))
    fy = (lab[0] + 16) / 116
    back = np.array([fy + lab[1] / 500, fy, fy - lab[2] / 200])
    cube = back**3
    ratio = np.where(cube > 216 / 24389, cube, (116 * back - 16) * 27 / 24389)
    return _from_linear(np.linalg.solve(_RGB_TO_XYZ, ratio * _D65))


def family_colors() -> dict[str, str]:
    steps = {"A": 3, "B": 2, "C": 3, "D": 3, "E": 2}
    colors = {}
    for group, count in steps.items():
        members = [name for name in KOPPEN_FAMILIES if name[0] == group]
        levels = np.linspace(1.22, 0.80, count) if count > 1 else [1.0]
        for name, level in zip(members, levels):
            colors[name] = shade(KOPPEN_GROUP_COLORS[group], float(level))
    return colors


_STATIONS = {
    "Singapore Af": (
        [26.6, 27.2, 27.6, 27.8, 28.3, 28.3, 27.9, 27.8, 27.7, 27.5, 27.0, 26.6],
        [234, 112, 170, 155, 171, 130, 159, 176, 170, 194, 256, 288],
        1.35,
        "Af",
    ),
    "Cairo BWh": (
        [14.0, 15.0, 17.9, 21.9, 25.4, 27.6, 28.4, 28.2, 26.6, 23.8, 19.5, 15.5],
        [5, 4, 4, 1, 0, 0, 0, 0, 0, 1, 4, 6],
        30.0,
        "BWh",
    ),
    "London Cfb": (
        [5.2, 5.3, 7.6, 9.9, 13.3, 16.4, 18.7, 18.5, 15.7, 12.0, 8.0, 5.5],
        [55, 41, 42, 44, 49, 45, 45, 50, 49, 69, 59, 55],
        51.5,
        "Cfb",
    ),
    "Moscow Dfb": (
        [-6.5, -6.7, -1.0, 6.7, 13.2, 17.0, 19.2, 17.0, 11.3, 5.6, -1.2, -5.2],
        [52, 41, 39, 37, 61, 80, 85, 82, 68, 71, 55, 52],
        55.75,
        "Dfb",
    ),


    "Perth Csa": (
        [24.5, 25.0, 23.3, 20.1, 16.8, 14.4, 13.4, 13.6, 14.9, 16.9, 20.0, 22.6],
        [8, 13, 19, 39, 87, 127, 145, 122, 78, 42, 22, 11],
        -31.95,
        "Csa",
    ),
}


def _self_test() -> None:
    for name, (temperature, precipitation, latitude, expected) in _STATIONS.items():
        result = koppen_classify(
            np.asarray(temperature, dtype=float)[:, None, None],
            np.asarray(precipitation, dtype=float)[:, None, None],
            np.asarray([latitude]),
        )
        got = KOPPEN_CLASSES[int(result[0, 0])]
        if got != expected:
            raise SystemExit(f"Koppen self-test failed for {name}: got {got}")
        print(f"  ok  {name}: {got}")


    families = koppen_family_index(np.arange(len(KOPPEN_CLASSES)))
    groups = koppen_group_index(np.arange(len(KOPPEN_CLASSES)))
    if set(families.tolist()) != set(range(len(KOPPEN_FAMILIES))):
        raise SystemExit("family index does not cover every family")
    if set(groups.tolist()) != set(range(len(KOPPEN_GROUPS))):
        raise SystemExit("group index does not cover every group")
    if np.any(koppen_family_index(np.array([-1])) != -1):
        raise SystemExit("unclassified cells must stay unclassified")
    print("  ok  family and group lookups")

    colors = family_colors()
    if sorted(colors) != sorted(KOPPEN_FAMILIES):
        raise SystemExit("palette does not cover every family")
    if len(set(colors.values())) != len(KOPPEN_FAMILIES):
        raise SystemExit("palette assigns the same colour to two families")
    print("  ok  palette")


    empty = np.full((12, 1, 1), np.nan)
    if int(koppen_classify(empty, empty, np.asarray([0.0]))[0, 0]) != -1:
        raise SystemExit("missing input must classify as -1")
    print("  ok  missing input")
    print("self-test passed")


if __name__ == "__main__":
    _self_test()

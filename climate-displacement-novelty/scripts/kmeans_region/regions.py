
"""Region definitions and grid assignment for the regional k-means stages."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


EARTH_RADIUS_KM = 6371.0088


POLYGONS: dict[str, tuple[tuple[float, float], ...]] = {


    "NAF": (
        (-19.0, 20.0), (-19.0, 30.0), (-11.0, 33.0), (-9.0, 36.0),
        (-2.0, 37.4), (9.0, 37.4), (11.5, 37.6), (13.0, 34.5),
        (25.0, 34.3), (31.0, 32.2), (35.0, 31.5), (35.0, 28.0),
        (37.0, 22.0), (40.0, 15.0), (43.5, 12.4), (43.0, 11.5),
        (38.0, 15.0), (33.0, 17.0), (25.0, 16.0), (15.0, 15.0),
        (5.0, 13.0), (-5.0, 13.0), (-12.0, 14.0), (-17.0, 16.0),
    ),

    "SSA": (
        (-19.0, 16.0), (-19.0, 4.0), (-12.0, 2.0), (0.0, -2.0),
        (8.0, -8.0), (11.0, -16.0), (11.0, -30.0), (15.0, -36.0),
        (24.0, -37.0), (34.0, -36.0), (40.0, -28.0), (50.0, -28.0),
        (54.0, -20.0), (53.0, -10.0), (52.0, 2.0), (52.0, 10.0),
        (51.0, 12.0), (48.0, 12.0), (43.0, 12.0), (38.0, 15.0),
        (33.0, 17.0), (25.0, 16.0), (15.0, 15.0), (5.0, 13.0),
        (-5.0, 13.0), (-12.0, 14.0), (-17.0, 16.0),
    ),


    "WCA": (
        (25.0, 41.0), (29.0, 42.0), (36.0, 43.0), (41.0, 44.0),
        (48.0, 45.0), (53.0, 47.0), (58.0, 52.0), (70.0, 53.0),
        (87.0, 49.0), (82.0, 45.0), (80.0, 42.0), (76.0, 41.0),
        (74.0, 39.0), (75.0, 37.0), (71.0, 36.0), (67.0, 31.0),
        (62.0, 27.0), (60.0, 25.0), (61.0, 22.0), (60.0, 17.0),
        (55.0, 16.0), (52.0, 14.0), (45.0, 12.0), (43.0, 12.0),
        (39.0, 17.0), (35.0, 25.0), (34.0, 29.0), (34.0, 31.5),
        (36.0, 36.0), (32.0, 33.5), (28.0, 34.8), (25.0, 38.0),
    ),

    "EUR": (
        (-32.0, 36.0), (-32.0, 58.0), (-27.0, 64.0), (-16.0, 68.0),
        (-11.0, 72.0), (5.0, 82.0), (60.0, 82.0), (70.0, 74.0),
        (66.0, 68.0), (60.0, 64.0), (59.0, 58.0), (60.0, 53.0),
        (56.0, 48.0), (48.0, 45.0), (41.0, 44.0), (36.0, 43.0),
        (29.0, 42.0), (25.0, 41.0), (27.0, 34.2), (13.0, 34.5),
        (11.5, 37.6), (2.0, 37.4), (-6.0, 36.0), (-10.0, 36.0),
    ),


    "NAM": (
        (-188.0, 50.0), (-188.0, 55.0), (-176.0, 55.0),
        (-172.0, 60.0), (-172.0, 74.0), (-125.0, 82.0), (-80.0, 85.0),
        (-40.0, 85.0), (-10.0, 84.0), (-12.0, 72.0), (-17.0, 68.0),
        (-28.0, 63.0), (-38.0, 57.0), (-48.0, 48.0), (-55.0, 38.0),
        (-60.0, 28.0), (-58.0, 17.0), (-60.0, 8.0), (-77.0, 6.0),
        (-83.0, 6.0), (-88.0, 12.0), (-98.0, 14.0), (-107.0, 19.0),
        (-117.0, 27.0), (-127.0, 37.0), (-140.0, 45.0), (-155.0, 48.0),
    ),


    "SAM": (
        (-82.0, 9.0), (-77.0, 6.0), (-60.0, 8.0), (-52.0, 6.0),
        (-45.0, 2.0), (-34.0, 0.0), (-33.0, -6.0), (-36.0, -13.0),
        (-37.0, -18.0), (-40.0, -23.0), (-46.0, -29.0), (-52.0, -35.0),
        (-56.0, -41.0), (-55.0, -48.0), (-30.0, -52.0), (-30.0, -58.0),
        (-76.0, -58.0), (-77.0, -45.0), (-76.0, -38.0), (-73.0, -30.0),
        (-73.0, -22.0), (-78.0, -14.0), (-82.0, -7.0), (-82.0, -4.0),
        (-93.0, -2.0), (-93.0, 3.0),
    ),


    "NAS": (
        (60.0, 82.0), (191.0, 82.0), (191.0, 64.0), (186.0, 63.0),
        (180.0, 61.0), (174.0, 60.0), (170.0, 58.0), (163.0, 55.0),
        (158.0, 52.0), (150.0, 45.2), (145.5, 44.6),
        (143.0, 45.6), (140.0, 45.0), (137.0, 43.5), (133.0, 42.5),
        (130.6, 42.3), (130.8, 44.0), (131.5, 45.0), (134.7, 48.4),
        (127.5, 50.0), (120.0, 52.0), (116.0, 50.0), (108.0, 49.0),
        (98.0, 50.0), (87.0, 49.0), (70.0, 53.0), (58.0, 52.0),
        (55.0, 58.0), (58.0, 66.0), (66.0, 70.0), (70.0, 74.0),
    ),


    "EAS": (
        (71.0, 38.0), (78.0, 44.0), (85.0, 51.0), (98.0, 52.0),
        (108.0, 51.0), (116.0, 52.0), (120.0, 54.0), (127.0, 52.0),
        (136.0, 50.0), (133.0, 45.0), (137.0, 44.0), (143.0, 45.0),
        (146.0, 44.0), (146.0, 42.0), (142.0, 34.0), (136.0, 30.0),
        (133.0, 30.0), (128.0, 25.0), (123.0, 21.0), (120.0, 20.0),
        (110.0, 18.0), (108.0, 21.0), (102.0, 22.0), (97.0, 25.0),
        (92.0, 28.0), (85.0, 28.0), (80.0, 31.0), (78.0, 35.0),
    ),


    "SAS": (
        (58.0, 23.0), (60.0, 29.0), (65.0, 33.0), (71.0, 38.0),
        (78.0, 38.0), (82.0, 33.0), (87.0, 30.0), (94.0, 30.0),
        (99.0, 27.0), (104.0, 24.0), (110.0, 23.0), (112.0, 18.0),
        (122.0, 21.0), (127.0, 20.0), (128.0, 10.0), (128.0, -2.0),
        (132.0, -2.0), (132.0, -9.0), (124.0, -11.0), (115.0, -11.0),
        (105.0, -8.0), (95.0, -2.0), (92.0, 4.0), (80.0, 2.0),
        (70.0, 2.0), (66.0, 12.0),
    ),


    "OCE": (
        (105.0, -50.0), (105.0, -8.0), (115.0, 0.0), (130.0, 8.0),
        (150.0, 25.0), (170.0, 30.0), (200.0, 32.0), (215.0, 28.0),
        (230.0, 20.0), (235.0, 5.0), (230.0, -15.0), (215.0, -25.0),
        (200.0, -40.0), (190.0, -52.0), (170.0, -55.0), (150.0, -50.0),
        (120.0, -48.0),
    ),
}

ATOMIC_NAMES = {
    "NAF": "North Africa",
    "SSA": "Sub-Saharan Africa",
    "WCA": "West & Central Asia",
    "EUR": "Europe",
    "NAM": "North America",
    "SAM": "South America",
    "NAS": "North Asia",
    "EAS": "East Asia",
    "SAS": "South & Southeast Asia",
    "OCE": "Australia & Oceania",
}


PRIORITY = ("NAF", "SSA", "WCA", "EUR", "NAS", "NAM", "SAM", "EAS", "SAS", "OCE")


SCHEMES: dict[str, tuple[tuple[str, str, tuple[str, ...]], ...]] = {
    "continents9": (
        ("NAM", "North America", ("NAM",)),
        ("SAM", "South America", ("SAM",)),
        ("EUR", "Europe", ("EUR",)),
        ("AFR", "Africa", ("NAF", "SSA")),
        ("WCA", "West & Central Asia", ("WCA",)),
        ("NAS", "North Asia", ("NAS",)),
        ("EAS", "East Asia", ("EAS",)),
        ("SAS", "South & Southeast Asia", ("SAS",)),
        ("OCE", "Australia & Oceania", ("OCE",)),
    ),
    "subcontinents10": tuple(
        (code, ATOMIC_NAMES[code], (code,))
        for code in ("NAM", "SAM", "EUR", "NAF", "SSA", "WCA", "NAS", "EAS", "SAS", "OCE")
    ),
    "broad6": (
        ("AME", "Americas", ("NAM", "SAM")),
        ("EUR", "Europe", ("EUR",)),
        ("AFR", "Africa", ("NAF", "SSA")),
        ("NWA", "North & West Asia", ("WCA", "NAS")),
        ("SEA", "South & East Asia", ("EAS", "SAS")),
        ("OCE", "Australia & Oceania", ("OCE",)),
    ),
}
DEFAULT_SCHEME = "continents9"


@dataclass(frozen=True)
class Region:

    index: int
    code: str
    name: str
    members: tuple[str, ...]

    @property
    def polygons(self) -> list[np.ndarray]:
        return [np.asarray(POLYGONS[member], dtype=np.float64) for member in self.members]


def scheme_regions(scheme: str = DEFAULT_SCHEME) -> list[Region]:
    if scheme not in SCHEMES:
        raise SystemExit(
            f"unknown region scheme {scheme!r}; choose from {', '.join(SCHEMES)}"
        )
    return [
        Region(index=position + 1, code=code, name=name, members=members)
        for position, (code, name, members) in enumerate(SCHEMES[scheme])
    ]


def scheme_priority(regions: list[Region]) -> list[tuple[int, np.ndarray]]:
    owner = {member: region.index for region in regions for member in region.members}
    return [
        (owner[code], np.asarray(POLYGONS[code], dtype=np.float64))
        for code in PRIORITY
        if code in owner
    ]


def wrap180(values):
    return (np.asarray(values, dtype=np.float64) + 180.0) % 360.0 - 180.0


def points_in_polygon(lon: np.ndarray, lat: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    inside = np.zeros(lon.shape, dtype=bool)

    low, high = float(polygon[:, 0].min()), float(polygon[:, 0].max())
    for offset in (-360.0, 0.0, 360.0):
        shifted = lon + offset
        candidate = (shifted >= low - 1.0e-9) & (shifted <= high + 1.0e-9)
        if not np.any(candidate):
            continue
        inside |= candidate & _even_odd(shifted, lat, polygon)
    return inside


def _even_odd(lon: np.ndarray, lat: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    x, y = polygon[:, 0], polygon[:, 1]
    inside = np.zeros(lon.shape, dtype=bool)
    previous = polygon.shape[0] - 1
    for current in range(polygon.shape[0]):
        y_low, y_high = y[current], y[previous]
        crosses = (y_low > lat) != (y_high > lat)
        if np.any(crosses):
            span = y_high - y_low


            edge_lon = x[current] + (lat - y_low) * (x[previous] - x[current]) / span
            inside ^= crosses & (lon < edge_lon)
        previous = current
    return inside


def unit_vectors(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    lon_r, lat_r = np.radians(lon), np.radians(lat)
    return np.stack(
        [np.cos(lat_r) * np.cos(lon_r), np.cos(lat_r) * np.sin(lon_r), np.sin(lat_r)],
        axis=-1,
    )


def assign_points(
    lon: np.ndarray, lat: np.ndarray, regions: list[Region]
) -> np.ndarray:
    result = np.zeros(np.shape(lon), dtype=np.int16)
    for index, polygon in scheme_priority(regions):
        pending = result == 0
        if not np.any(pending):
            break
        hit = points_in_polygon(np.asarray(lon)[pending], np.asarray(lat)[pending], polygon)
        target = np.flatnonzero(pending)[hit]
        result.reshape(-1)[target] = index
    return result


def fill_nearest(
    region_id: np.ndarray, lat_grid: np.ndarray, lon_grid: np.ndarray, mask: np.ndarray
) -> int:
    pending = mask & (region_id == 0)
    if not np.any(pending):
        return 0
    known = mask & (region_id > 0)
    if not np.any(known):
        raise SystemExit("no land cell falls inside any region polygon")

    from scipy.spatial import cKDTree

    tree = cKDTree(unit_vectors(lon_grid[known], lat_grid[known]))
    _, nearest = tree.query(unit_vectors(lon_grid[pending], lat_grid[pending]), k=1)
    region_id[pending] = region_id[known][nearest]
    return int(pending.sum())


def assign_grid(
    latitude: np.ndarray,
    longitude: np.ndarray,
    mask: np.ndarray,
    regions: list[Region],
    fill: bool = True,
) -> tuple[np.ndarray, int]:
    lat_grid, lon_grid = np.meshgrid(latitude, longitude, indexing="ij")
    region_id = np.zeros(mask.shape, dtype=np.int16)
    flat_lat, flat_lon = lat_grid[mask], lon_grid[mask]
    assigned = assign_points(flat_lon, flat_lat, regions)
    region_id[mask] = assigned
    filled = fill_nearest(region_id, lat_grid, lon_grid, mask) if fill else 0
    return region_id, filled


def circular_mean_longitude(values: np.ndarray, weights: np.ndarray | None = None) -> float:
    radians = np.radians(np.asarray(values, dtype=np.float64))
    if weights is None:
        sin_mean, cos_mean = np.sin(radians).mean(), np.cos(radians).mean()
    else:
        total = float(np.sum(weights))
        sin_mean = float(np.sum(np.sin(radians) * weights) / total)
        cos_mean = float(np.sum(np.cos(radians) * weights) / total)
    return float(np.degrees(np.arctan2(sin_mean, cos_mean)))


def longitude_bounds(values: np.ndarray) -> tuple[float, float, float]:
    ordered = np.sort(wrap180(np.asarray(values, dtype=np.float64)))
    if ordered.size == 1:
        value = float(ordered[0])
        return value, value, value
    gaps = np.diff(ordered)
    wrap_gap = ordered[0] + 360.0 - ordered[-1]
    if wrap_gap >= gaps.max():
        west, east = float(ordered[0]), float(ordered[-1])
    else:
        cut = int(np.argmax(gaps))
        west, east = float(ordered[cut + 1]), float(ordered[cut] + 360.0)
    return west, east, (west + east) / 2.0


def region_bounds(
    region_id: np.ndarray, latitude: np.ndarray, longitude: np.ndarray, index: int
) -> tuple[float, float, float, float]:
    rows, columns = np.nonzero(region_id == index)
    if rows.size == 0:
        raise SystemExit(f"region {index} has no cells")
    west, east, _ = longitude_bounds(longitude[columns])
    return west, east, float(latitude[rows].min()), float(latitude[rows].max())


def region_center(
    region_id: np.ndarray, latitude: np.ndarray, longitude: np.ndarray, index: int
) -> tuple[float, float]:
    rows, columns = np.nonzero(region_id == index)
    weights = np.cos(np.radians(latitude[rows]))
    center_lon = circular_mean_longitude(longitude[columns], weights)
    return center_lon, float(np.average(latitude[rows], weights=weights))


LANDMARKS = {

    "Paris": (2.35, 48.86, "EUR"),
    "Reykjavik": (-21.9, 64.1, "EUR"),
    "Moscow": (37.6, 55.8, "EUR"),
    "Nuuk": (-51.7, 64.2, "NAM"),
    "Anchorage": (-149.9, 61.2, "NAM"),
    "Mexico City": (-99.1, 19.4, "NAM"),
    "Panama City": (-79.5, 9.0, "NAM"),
    "Bogota": (-74.1, 4.7, "SAM"),
    "Buenos Aires": (-58.4, -34.6, "SAM"),
    "Cairo": (31.2, 30.0, "NAF"),
    "Algiers": (3.1, 36.8, "NAF"),
    "Nairobi": (36.8, -1.3, "SSA"),
    "Antananarivo": (47.5, -18.9, "SSA"),
    "Cape Town": (18.4, -33.9, "SSA"),
    "Istanbul": (29.0, 41.0, "WCA"),
    "Riyadh": (46.7, 24.7, "WCA"),
    "Tehran": (51.4, 35.7, "WCA"),
    "Almaty": (76.9, 43.2, "WCA"),
    "Kabul": (69.2, 34.5, "WCA"),
    "Novosibirsk": (82.9, 55.0, "NAS"),
    "Yakutsk": (129.7, 62.0, "NAS"),
    "Vladivostok": (131.9, 43.1, "NAS"),
    "Khabarovsk": (135.1, 48.5, "NAS"),
    "Yuzhno-Sakhalinsk": (142.7, 47.0, "NAS"),
    "Petropavlovsk": (158.6, 53.0, "NAS"),
    "Beijing": (116.4, 39.9, "EAS"),
    "Sapporo": (141.35, 43.1, "EAS"),
    "Seoul": (127.0, 37.5, "EAS"),
    "Tokyo": (139.7, 35.7, "EAS"),
    "Urumqi": (87.6, 43.8, "EAS"),
    "Lhasa": (91.1, 29.7, "EAS"),
    "Delhi": (77.2, 28.6, "SAS"),
    "Jakarta": (106.8, -6.2, "SAS"),
    "Manila": (121.0, 14.6, "SAS"),
    "Karachi": (67.0, 24.9, "SAS"),
    "Sydney": (151.2, -33.9, "OCE"),
    "Auckland": (174.8, -36.9, "OCE"),
    "Port Moresby": (147.2, -9.5, "OCE"),
    "Honolulu": (-157.9, 21.3, "OCE"),
    "Suva": (178.4, -18.1, "OCE"),
    "Apia": (-171.8, -13.8, "OCE"),
}


def run_self_test() -> None:
    regions = scheme_regions("subcontinents10")
    codes = {region.index: region.code for region in regions}
    lon = np.array([value[0] for value in LANDMARKS.values()])
    lat = np.array([value[1] for value in LANDMARKS.values()])
    expected = [value[2] for value in LANDMARKS.values()]
    assigned = assign_points(lon, lat, regions)

    wrong = [
        f"{place}: {codes.get(int(index), 'unassigned')} != {want}"
        for place, index, want in zip(LANDMARKS, assigned, expected)
        if codes.get(int(index)) != want
    ]
    if wrong:
        raise SystemExit("landmark misassigned:\n  " + "\n  ".join(wrong))


    nine = assign_points(lon, lat, scheme_regions("continents9"))
    six = assign_points(lon, lat, scheme_regions("broad6"))
    assert np.all(nine > 0) and np.all(six > 0)


    for shift in (-360.0, 0.0, 360.0):
        assert assign_points(np.array([174.8 + shift]), np.array([-36.9]), regions)[0] == (
            assign_points(np.array([174.8]), np.array([-36.9]), regions)[0]
        )

    west, east, center = longitude_bounds(np.array([170.0, 175.0, -175.0, -170.0]))
    assert (west, east) == (170.0, 190.0) and center == 180.0, (west, east, center)
    west, east, center = longitude_bounds(np.array([-10.0, 0.0, 20.0]))
    assert (west, east, center) == (-10.0, 20.0, 5.0)

    print(f"self-test passed: {len(LANDMARKS)} landmarks, 3 schemes")


if __name__ == "__main__":
    run_self_test()

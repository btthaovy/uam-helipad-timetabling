"""Build all sets/parameters (I, J, K, J_restricted, a_ij, R_j, N_jk, distances)
required by the risk & noise-aware vertiport location MILP from:
  - helipad_data.xlsx       -> J
  - population_density.xlsx -> gu-level population density
  - Seoul gu boundary GeoJSON (fetched once, cached) -> polygons for rasterizing I
  - OSM Overpass API (fetched once, cached)          -> K and J_restricted
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from pyproj import Transformer
from shapely.geometry import shape, Point
from shapely.ops import transform as shp_transform
from shapely.strtree import STRtree

EARTH_R_KM = 6371.0088
# Korea 2000 / Central Belt 2010 — meter-based projected CRS, used to build a
# metrically uniform grid instead of approximating degrees-per-meter at a
# single reference latitude.
KOREA_PROJECTED_CRS = "EPSG:5179"
OVERPASS_MIRRORS = [
    "https://overpass-api.de/api/interpreter",
    "https://lz4.overpass-api.de/api/interpreter",
]


def haversine_km(lat1, lon1, lat2, lon2):
    """Vectorized haversine distance in km. Inputs broadcastable numpy arrays."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_R_KM * np.arcsin(np.sqrt(a))


# ----------------------------------------------------------------------------
# J : candidate helipads
# ----------------------------------------------------------------------------
def load_helipads(cfg):
    df = pd.read_excel(cfg["paths"]["helipad_xlsx"])
    df = df.rename(columns={"vert": "j_id", "lat": "lat", "lon": "lon", "name": "name"})
    df = df.reset_index(drop=True)
    df["j_idx"] = np.arange(len(df))  # 0-based positional index used in all matrices
    return df


# ----------------------------------------------------------------------------
# Gu boundaries + population density -> demand grid I
# ----------------------------------------------------------------------------
def load_gu_boundaries(cfg):
    data_dir = Path(cfg["paths"]["data_dir"])
    data_dir.mkdir(parents=True, exist_ok=True)
    cache_path = data_dir / "seoul_gu_boundaries.geojson"
    if not cache_path.exists():
        resp = requests.get(cfg["paths"]["gu_boundary_url"], timeout=30)
        resp.raise_for_status()
        cache_path.write_bytes(resp.content)
    gj = json.loads(cache_path.read_text())
    records = []
    for feat in gj["features"]:
        name = feat["properties"].get("SIG_KOR_NM")
        geom = shape(feat["geometry"])
        records.append({"gu_name": name, "geom": geom})
    return records


def load_population(cfg):
    df = pd.read_excel(cfg["paths"]["population_xlsx"], sheet_name="데이터", header=None)
    # row 0: year header, row 1: column labels, row 2: Seoul total ("합계"), rows 3.. : gu-level
    rows = []
    for r in range(2, len(df)):
        gu = df.iat[r, 1]
        pop = df.iat[r, 3]
        area = df.iat[r, 4]
        dens = df.iat[r, 5]
        if isinstance(gu, str) and gu.strip() and gu.strip() != "소계":
            rows.append({"gu_name": gu.strip(), "population": pop, "area_km2": area, "density_per_km2": dens})
    return pd.DataFrame(rows)


def build_demand_grid(cfg, gu_records, pop_df):
    """Rasterize a uniform grid over the union of gu polygons; each cell gets the
    population density of the gu polygon it falls in, and w_i = density *
    cell_area_km2 (equivalently population attributed to that cell).

    Grid is built in a projected, meter-based CRS (EPSG:5179) so cells are
    metrically uniform (no degrees-per-meter approximation), then the point-in-
    polygon assignment uses an STRtree spatial index instead of testing every
    grid point against every gu polygon.
    """
    dens_by_gu = dict(zip(pop_df["gu_name"], pop_df["density_per_km2"]))

    to_m = Transformer.from_crs("EPSG:4326", KOREA_PROJECTED_CRS, always_xy=True).transform
    to_ll = Transformer.from_crs(KOREA_PROJECTED_CRS, "EPSG:4326", always_xy=True).transform

    names, geoms_m, dens = [], [], []
    for r in gu_records:
        d = dens_by_gu.get(r["gu_name"])
        if d is None:
            continue
        names.append(r["gu_name"])
        geoms_m.append(shp_transform(to_m, r["geom"]))
        dens.append(d)

    minx, miny, maxx, maxy = geoms_m[0].bounds
    for g in geoms_m[1:]:
        b = g.bounds
        minx, miny = min(minx, b[0]), min(miny, b[1])
        maxx, maxy = max(maxx, b[2]), max(maxy, b[3])

    cell_size_m = cfg["grid"]["cell_size_m"]
    cell_area_km2 = (cell_size_m / 1000.0) ** 2

    xs = np.arange(minx, maxx, cell_size_m) + cell_size_m / 2
    ys = np.arange(miny, maxy, cell_size_m) + cell_size_m / 2
    xx, yy = np.meshgrid(xs, ys)
    xx, yy = xx.ravel(), yy.ravel()
    points = [Point(x, y) for x, y in zip(xx, yy)]

    tree = STRtree(geoms_m)
    point_idx, geom_idx = tree.query(points, predicate="within")

    # a point can only fall in one gu polygon; keep the first match per point
    _, first = np.unique(point_idx, return_index=True)
    point_idx, geom_idx = point_idx[first], geom_idx[first]

    lon, lat = to_ll(xx[point_idx], yy[point_idx])
    d_per_km2 = np.array(dens)[geom_idx]
    grid = pd.DataFrame({
        "lat": lat, "lon": lon,
        "density_per_km2": d_per_km2,
        "w": d_per_km2 * cell_area_km2,
    })
    grid["i_idx"] = np.arange(len(grid))
    return grid


# ----------------------------------------------------------------------------
# K (noise-sensitive locations) and J_restricted (no-fly zones)
# ----------------------------------------------------------------------------
def load_noise_sensitive_locations(cfg):
    """K: medical facilities from the user-provided hospital_location.csv,
    filtered to 병원분류 codes in noise_sensitive.include_codes.
    """
    raw = pd.read_csv(cfg["paths"]["hospital_csv"], encoding="cp949")
    include = set(cfg["noise_sensitive"]["include_codes"])
    raw = raw[raw["병원분류"].isin(include)]
    df = raw.rename(columns={"병원위도": "lat", "병원경도": "lon", "기관명": "name"})
    df = df[["lat", "lon", "name", "병원분류", "병원분류명"]].dropna(subset=["lat", "lon"])
    df = df.drop_duplicates(subset=["lat", "lon"]).reset_index(drop=True)
    df["k_idx"] = np.arange(len(df))
    return df


def load_restricted_zones(cfg):
    """J_restricted source: restricted_zones.xlsx with columns name, lat, lon, radius_km.
    A helipad is restricted if it falls within radius_km of any row.
    """
    return pd.read_excel(cfg["paths"]["restricted_zones_xlsx"])


def compute_restricted_helipads(helipad_df, zones_df):
    if len(zones_df) == 0:
        return np.zeros(len(helipad_df), dtype=bool)
    zlat = zones_df["lat"].to_numpy()
    zlon = zones_df["lon"].to_numpy()
    zradius_km = zones_df["radius_km"].to_numpy()
    is_restricted = np.zeros(len(helipad_df), dtype=bool)
    for idx, row in helipad_df.iterrows():
        d_km = haversine_km(row["lat"], row["lon"], zlat, zlon)
        if np.any(d_km <= zradius_km):
            is_restricted[idx] = True
    return is_restricted


# ----------------------------------------------------------------------------
# Matrices: a_ij, R_j, N_jk, d_jj'
# ----------------------------------------------------------------------------
def compute_coverage_and_distance(grid_df, helipad_df, r_cov_km):
    ilat = grid_df["lat"].to_numpy()[:, None]
    ilon = grid_df["lon"].to_numpy()[:, None]
    jlat = helipad_df["lat"].to_numpy()[None, :]
    jlon = helipad_df["lon"].to_numpy()[None, :]
    d_ij = haversine_km(ilat, ilon, jlat, jlon)
    a_ij = (d_ij <= r_cov_km).astype(np.int8)
    return d_ij, a_ij


def compute_jj_distance(helipad_df):
    lat = helipad_df["lat"].to_numpy()
    lon = helipad_df["lon"].to_numpy()
    d = haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    return d


def compute_ground_risk(grid_df, helipad_df, omega_radius_m):
    jlat = helipad_df["lat"].to_numpy()
    jlon = helipad_df["lon"].to_numpy()
    glat = grid_df["lat"].to_numpy()
    glon = grid_df["lon"].to_numpy()
    w = grid_df["w"].to_numpy()  # use population mass (density*area) as rho_m contribution
    R_j = np.zeros(len(helipad_df))
    r_km = omega_radius_m / 1000.0
    for j in range(len(helipad_df)):
        d = haversine_km(jlat[j], jlon[j], glat, glon)
        R_j[j] = w[d <= r_km].sum()
    return R_j


def compute_noise_matrix(helipad_df, k_df, l_src_dba, n_urban=2.6, alpha_atm=0.005, d0_m=100.0):
    """Propagated noise level N_jk from helipad j to noise-sensitive location k.

    Urban path-loss model (10*n_urban*log10(d/d0)) + linear atmospheric
    absorption (alpha_atm*d), replacing idealized free-field spherical
    spreading (which is the n=2 special case with no absorption term).
    n_urban=2.6 > 2 encodes the extra excess attenuation from reflection,
    diffraction, and shielding by high-rise buildings that free-field
    spreading does not capture in a dense urban environment like Seoul;
    alpha_atm=0.005 dB/m is a typical atmospheric absorption coefficient for
    aircraft/rotorcraft noise frequencies. Clipped at 0 dBA since propagation
    loss cannot drive perceived noise negative.
    """
    jlat = helipad_df["lat"].to_numpy()[:, None]
    jlon = helipad_df["lon"].to_numpy()[:, None]
    klat = k_df["lat"].to_numpy()[None, :]
    klon = k_df["lon"].to_numpy()[None, :]
    d_jk_km = haversine_km(jlat, jlon, klat, klon)
    d_jk_m = np.maximum(d_jk_km * 1000.0, 1.0)  # avoid log(0) for coincident points
    N_jk = l_src_dba - 10 * n_urban * np.log10(d_jk_m / d0_m) - alpha_atm * d_jk_m
    N_jk = np.maximum(N_jk, 0.0)
    return N_jk, d_jk_m


def build_all(cfg):
    helipad_df = load_helipads(cfg)
    gu_records = load_gu_boundaries(cfg)
    pop_df = load_population(cfg)
    grid_df = build_demand_grid(cfg, gu_records, pop_df)

    k_df = load_noise_sensitive_locations(cfg)
    zones_df = load_restricted_zones(cfg)
    restricted_mask = compute_restricted_helipads(helipad_df, zones_df)
    helipad_df["restricted"] = restricted_mask

    d_ij, a_ij = compute_coverage_and_distance(grid_df, helipad_df, cfg["model"]["R_cov_km"])
    d_jjp = compute_jj_distance(helipad_df)
    R_j = compute_ground_risk(grid_df, helipad_df, cfg["model"]["omega_radius_m"])
    N_jk, d_jk_m = compute_noise_matrix(
        helipad_df, k_df, cfg["model"]["L_src_dBA"],
        n_urban=cfg["model"]["n_urban"], alpha_atm=cfg["model"]["alpha_atm"],
    )

    return {
        "helipad_df": helipad_df,
        "grid_df": grid_df,
        "k_df": k_df,
        "zones_df": zones_df,
        "d_ij": d_ij,
        "a_ij": a_ij,
        "d_jjp": d_jjp,
        "R_j": R_j,
        "N_jk": N_jk,
        "d_jk_m": d_jk_m,
    }

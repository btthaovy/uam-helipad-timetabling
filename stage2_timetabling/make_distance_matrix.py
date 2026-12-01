"""Build the Stage-2 distance matrix from the vertipads selected in Stage 1.

Pairwise great-circle (Haversine) distances between the selected vertipads;
pairs closer than --min-km (default 10 km) are set to NaN, i.e. no flight arc.
Rows and columns are labelled by the helipad id (j_id).

Usage (from the repository root):
    python stage2_timetabling/make_distance_matrix.py \
        stage1_vertipad_selection/results/outputs_20/selected_vertiports_latlon.xlsx \
        stage2_timetabling/data/distance_matrix_20.xlsx
"""
import argparse

import numpy as np
import pandas as pd

EARTH_RADIUS_KM = 6371.0


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("selected_xlsx", help="Stage-1 selected_vertiports_latlon.xlsx (columns j_id, lat, lon)")
    ap.add_argument("output_xlsx", help="distance matrix to write")
    ap.add_argument("--min-km", type=float, default=10.0, help="minimum leg length (default 10)")
    args = ap.parse_args()

    df = pd.read_excel(args.selected_xlsx)
    lat, lon, ids = df["lat"].values, df["lon"].values, df["j_id"].values
    d = haversine_km(lat[None, :], lon[None, :], lat[:, None], lon[:, None])
    dist = pd.DataFrame(d, index=ids, columns=ids).where(lambda x: x >= args.min_km, np.nan)
    dist.to_excel(args.output_xlsx)
    n_arcs = int(dist.notna().values.sum())
    print(f"{len(ids)} vertipads, {n_arcs} directed arcs >= {args.min_km} km -> {args.output_xlsx}")


if __name__ == "__main__":
    main()

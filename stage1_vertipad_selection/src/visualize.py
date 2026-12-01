"""Plots for the vertiport Pareto results: a 2D scatter of the Pareto front
(coverage vs. risk, noise encoded as color) and a folium map of the selected
vertiports for one chosen solution.
"""
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import folium
import branca.colormap as bcm

# Sequential "blue" ramp, light -> dark. Lightest step
# reads as "near zero" (least noise), darkest as the highest noise in the set.
_SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#1c5cab", "#0d366b"]
_INK = "#0b0b0b"
_MUTED = "#898781"
_GRID = "#e1e0d9"


def plot_pareto_2d(pareto, all_solutions, out_path):
    cmap = LinearSegmentedColormap.from_list("seq_blue", _SEQ_BLUE)

    f3_all = [s["f3_noise"] for s in all_solutions]
    vmin, vmax = min(f3_all), max(f3_all)

    fig, ax = plt.subplots(figsize=(9, 8))
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")

    pareto_ids = {id(s) for s in pareto}
    dominated = [s for s in all_solutions if id(s) not in pareto_ids]
    if dominated:
        ax.scatter(
            [s["f1_coverage"] for s in dominated],
            [s["f2_risk"] for s in dominated],
            c=[s["f3_noise"] for s in dominated],
            cmap=cmap, vmin=vmin, vmax=vmax,
            s=40, alpha=0.45, linewidths=0, marker="o", zorder=2,
        )
    sc = ax.scatter(
        [s["f1_coverage"] for s in pareto],
        [s["f2_risk"] for s in pareto],
        c=[s["f3_noise"] for s in pareto],
        cmap=cmap, vmin=vmin, vmax=vmax,
        s=110, alpha=1.0, linewidths=1.5, edgecolors=_INK, marker="o", zorder=3,
    )

    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("f3: Total acoustic energy  (lighter = less noise)", color=_INK, fontsize=18)
    cbar.ax.tick_params(color=_MUTED, labelcolor=_INK, labelsize=13)
    cbar.outline.set_edgecolor(_GRID)

    ax.set_xlabel("f1: Demand coverage  (further right = covers more people)", color=_INK, fontsize=18)
    ax.xaxis.get_offset_text().set_verticalalignment('bottom')
    ax.set_ylabel("f2: Ground risk score  (lower = safer)", color=_INK, fontsize=18)
    # ax.set_title("Vertiport siting trade-offs: each point = one 30-vertiport plan", color=_INK, pad=12, fontsize=18)

    ax.grid(True, color=_GRID, linewidth=0.8, zorder=0)
    for spine in ax.spines.values():
        spine.set_edgecolor(_GRID)
    ax.tick_params(colors=_MUTED, labelsize=13)

    legend_handles = [
        Line2D([0], [0], marker="o", linestyle="", markersize=10,
               markerfacecolor=_SEQ_BLUE[2], markeredgecolor=_INK, markeredgewidth=1.5,
               label="Pareto-optimal (no other plan beats it on all 3 measures)"),
        Line2D([0], [0], marker="o", linestyle="", markersize=8,
               markerfacecolor=_SEQ_BLUE[2], alpha=0.45, markeredgewidth=0,
               label="Dominated (a Pareto plan beats it on all 3)"),
    ]
    fig.tight_layout(rect=[0, 0.1, 1, 1])
    fig.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, 0.0),
               frameon=False, labelcolor=_INK, fontsize=18)
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_selected_map(helipad_df, x_val, k_df, out_path, r_cov_km=None,
                       zones_df=None, grid_df=None):
    """Folium map of one solution. Layers (toggleable via the layer control,
    top right): vertiports (selected = crimson, not selected = gray), their
    coverage radius, noise-sensitive locations, no-fly zones (drawn as actual
    circular areas from zones_df's radius_km), and the demand grid (colored
    by population weight w, hidden by default since it's ~thousands of points
    and mainly useful for spot-checking the rasterization).
    """
    center = [helipad_df["lat"].mean(), helipad_df["lon"].mean()]
    m = folium.Map(location=center, zoom_start=11, tiles="cartodbpositron")

    fg_grid = folium.FeatureGroup(name="Demand grid", show=False)
    if grid_df is not None and len(grid_df) > 0:
        cmap = bcm.LinearColormap(_SEQ_BLUE, vmin=grid_df["w"].min(), vmax=grid_df["w"].max())
        for _, row in grid_df.iterrows():
            folium.CircleMarker(
                location=[row["lat"], row["lon"]],
                radius=2,
                color=None,
                fill=True,
                fill_color=cmap(row["w"]),
                fill_opacity=0.6,
                popup=f"w={row['w']:.0f}",
            ).add_to(fg_grid)
    fg_grid.add_to(m)

    fg_zones = folium.FeatureGroup(name="No-fly zones", show=True)
    if zones_df is not None and len(zones_df) > 0:
        for _, row in zones_df.iterrows():
            folium.Circle(
                location=[row["lat"], row["lon"]],
                radius=row["radius_km"] * 1000,
                color="black",
                weight=1.5,
                fill=True,
                fill_color="black",
                fill_opacity=0.15,
                popup=f"{row['name']} (radius={row['radius_km']} km)",
            ).add_to(fg_zones)
    fg_zones.add_to(m)

    fg_coverage = folium.FeatureGroup(name="Coverage radius", show=True)
    fg_vertiports = folium.FeatureGroup(name="Vertiports", show=True)
    for _, row in helipad_df.iterrows():
        j = row["j_idx"]
        selected = bool(x_val[j])
        color = "crimson" if selected else "gray"
        radius = 6 if selected else 2
        folium.CircleMarker(
            location=[row["lat"], row["lon"]],
            radius=radius,
            color=color,
            fill=True,
            fill_opacity=0.8 if selected else 0.3,
            popup=f"{row['name']} (selected={selected})",
        ).add_to(fg_vertiports)
        if selected and r_cov_km:
            folium.Circle(
                location=[row["lat"], row["lon"]],
                radius=r_cov_km * 1000,
                color="crimson",
                weight=1,
                fill=False,
                opacity=0.3,
            ).add_to(fg_coverage)
    fg_coverage.add_to(m)
    fg_vertiports.add_to(m)

    fg_hospitals = folium.FeatureGroup(name="Noise-sensitive locations", show=True)
    for _, row in k_df.iterrows():
        folium.CircleMarker(
            location=[row["lat"], row["lon"]],
            radius=2,
            color="royalblue",
            fill=True,
            fill_opacity=0.6,
            popup=row["name"],
        ).add_to(fg_hospitals)
    fg_hospitals.add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    m.save(str(out_path))

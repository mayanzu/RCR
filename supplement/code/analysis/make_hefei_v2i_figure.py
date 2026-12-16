"""Render the Hefei 3,113-node road network with 3 fixed RSUs and site V2I rates beta(x_j)."""
from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.patches import Polygon

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "supplement" / "opt" / "osm_hefei" / "data"
PAPER = ROOT.parent / (ROOT.name + "_runs") / "paper"
PAPER.mkdir(parents=True, exist_ok=True)
OUT_PDF = PAPER / "fig9_osm.pdf"


def wgs84_to_utm50n(lon_deg: float, lat_deg: float) -> tuple[float, float]:
    """Exact WGS84 to EPSG:32650 (UTM Zone 50N) projection without external deps."""
    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    ep2 = e2 / (1.0 - e2)
    k0 = 0.9996
    lon0 = math.radians(117.0)  # Zone 50 central meridian
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sin_l, cos_l, tan_l = math.sin(lat), math.cos(lat), math.tan(lat)
    N = a / math.sqrt(1.0 - e2 * sin_l * sin_l)
    T = tan_l * tan_l
    C = ep2 * cos_l * cos_l
    A = cos_l * (lon - lon0)
    M = a * (
        (1.0 - e2 / 4.0 - 3.0 * e2**2 / 64.0 - 5.0 * e2**3 / 256.0) * lat
        - (3.0 * e2 / 8.0 + 3.0 * e2**2 / 32.0 + 45.0 * e2**3 / 1024.0) * math.sin(2.0 * lat)
        + (15.0 * e2**2 / 256.0 + 45.0 * e2**3 / 1024.0) * math.sin(4.0 * lat)
        - (35.0 * e2**3 / 3072.0) * math.sin(6.0 * lat)
    )
    x = 500000.0 + k0 * N * (
        A + (1.0 - T + C) * A**3 / 6.0
        + (5.0 - 18.0 * T + T**2 + 72.0 * C - 58.0 * ep2) * A**5 / 120.0
    )
    y = k0 * (
        M + N * tan_l * (
            A**2 / 2.0 + (5.0 - T + 9.0 * C + 4.0 * C**2) * A**4 / 24.0
            + (61.0 - 58.0 * T + T**2 + 600.0 * C - 330.0 * ep2) * A**6 / 720.0
        )
    )
    return x, y


def load_graphml_segments(path: Path) -> list[list[tuple[float, float]]]:
    """Parse projected node coordinates and undirected road segments from GraphML XML."""
    ns = "{http://graphml.graphdrawing.org/xmlns}"
    tree = ET.parse(path)
    root = tree.getroot()
    x_key = y_key = None
    for k in root.findall(f"{ns}key"):
        if k.attrib.get("for") == "node":
            if k.attrib.get("attr.name") == "x":
                x_key = k.attrib["id"]
            elif k.attrib.get("attr.name") == "y":
                y_key = k.attrib["id"]
    graph_el = root.find(f"{ns}graph")
    nodes: dict[str, tuple[float, float]] = {}
    for n in graph_el.findall(f"{ns}node"):
        nx = ny = None
        for d in n.findall(f"{ns}data"):
            if d.attrib.get("key") == x_key:
                nx = float(d.text)
            elif d.attrib.get("key") == y_key:
                ny = float(d.text)
        if nx is not None and ny is not None:
            nodes[n.attrib["id"]] = (nx, ny)
    segments, seen = [], set()
    for e in graph_el.findall(f"{ns}edge"):
        u, v = e.attrib["source"], e.attrib["target"]
        if u == v or u not in nodes or v not in nodes:
            continue
        key = (u, v) if u < v else (v, u)
        if key in seen:
            continue
        seen.add(key)
        segments.append([nodes[u], nodes[v]])
    return segments


def compute_v2i_rates(anchors: list[dict]):
    """Exact same 3-RSU 5.9 GHz C-V2X log-distance Shannon model as run_iotj_upgrade_experiments.py."""
    rsu_grid_coords = [(2, 2), (7, 3), (4, 7)]
    by_grid = {(a["grid_x"], a["grid_y"]): (a["x_m"], a["y_m"]) for a in anchors}
    rsus = [by_grid[g] for g in rsu_grid_coords]

    pt_dbm = 23.0
    noise_dbm = -174.0 + 10.0 * math.log10(10e6) + 7.0  # -97.0 dBm
    bw_mhz = 10.0
    h_rsu = 15.0

    raw_rates = {}
    dists = {}
    for (gx, gy), (xm, ym) in by_grid.items():
        d3d = min(math.hypot(xm - rx, ym - ry, h_rsu) for rx, ry in rsus)
        pl_db = 47.8 + 32.0 * math.log10(max(10.0, d3d) / 10.0)
        snr_db = pt_dbm - pl_db - noise_dbm
        cap_mbps = bw_mhz * math.log2(1.0 + 10.0 ** (snr_db / 10.0))
        raw_rates[(gx, gy)] = cap_mbps
        dists[(gx, gy)] = d3d

    ref_mbps = float(np.percentile(list(raw_rates.values()), 90))
    norm_rates = {g: float(min(1.0, max(0.35, c / ref_mbps))) for g, c in raw_rates.items()}
    return rsu_grid_coords, rsus, norm_rates, dists


def main():
    info = json.loads((DATA / "network_summary.json").read_text(encoding="utf-8"))
    anchors = json.loads((DATA / "anchors.json").read_text(encoding="utf-8"))
    segments = load_graphml_segments(DATA / "hefei_drive.graphml")
    rsu_grid_coords, rsus, norm_rates, dists = compute_v2i_rates(anchors)

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig = plt.figure(figsize=(6.8, 3.75), facecolor="white")
    ax = fig.add_axes([0.015, 0.04, 0.65, 0.92])
    ann = fig.add_axes([0.68, 0.05, 0.305, 0.90])
    ann.axis("off")

    ax.add_collection(LineCollection(segments, colors="#cfd5da", linewidths=0.48, zorder=1))

    box = info["grid_bbox_lon_lat"]
    corners = [wgs84_to_utm50n(lon, lat) for lon, lat in (
        (box["west"], box["south"]), (box["east"], box["south"]),
        (box["east"], box["north"]), (box["west"], box["north"]))]
    ax.add_patch(Polygon(corners, closed=True, fill=False, edgecolor="#b1653f",
                         linewidth=1.0, linestyle=(0, (4, 3)), zorder=2))

    # Plot 100 snapped sites colored by normalized V2I rate beta(x_j) in [0.35, 1.00]
    cmap = plt.cm.YlGnBu
    norm = Normalize(vmin=0.35, vmax=1.00)
    site_x = [a["x_m"] for a in anchors]
    site_y = [a["y_m"] for a in anchors]
    site_b = [norm_rates[(a["grid_x"], a["grid_y"])] for a in anchors]
    sc = ax.scatter(site_x, site_y, s=22, c=site_b, cmap=cmap, norm=norm,
                    edgecolors="#1a1f24", linewidths=0.35, zorder=4)

    # Plot 3 fixed urban RSUs with prominent red stars and clean labels
    rsu_offsets = [(-165, -245), (165, -245), (175, 225)]
    for idx, ((rx, ry), (dx, dy)) in enumerate(zip(rsus, rsu_offsets), start=1):
        ax.scatter([rx], [ry], marker="*", s=165, color="#c1121f",
                   edgecolors="white", linewidths=0.75, zorder=6)
        ax.annotate(
            f"RSU {idx}",
            xy=(rx, ry),
            xytext=(rx + dx, ry + dy),
            fontsize=7.6,
            fontweight="bold",
            color="#8a0d16",
            ha="center",
            va="center",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white",
                  "edgecolor": "#c1121f", "linewidth": 0.6, "alpha": 0.92},
            arrowprops={"arrowstyle": "-", "color": "#c1121f", "lw": 0.7},
            zorder=7,
        )

    xs, ys = zip(*corners)
    ax.set_xlim(min(xs) - 620, max(xs) + 620)
    ax.set_ylim(min(ys) - 620, max(ys) + 620)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    # Scale bar and North arrow
    x0, y0 = min(xs) - 440, min(ys) - 450
    ax.plot([x0, x0 + 1000], [y0, y0], color="#30383c", lw=2.2, solid_capstyle="butt", zorder=5)
    ax.text(x0 + 500, y0 + 68, "1 km", ha="center", va="bottom", fontsize=7.5, color="#30383c")
    ax.annotate("N", xy=(max(xs) + 410, max(ys) + 390), xytext=(max(xs) + 410, max(ys) + 85),
                arrowprops={"arrowstyle": "-|>", "color": "#30383c", "lw": 0.9},
                ha="center", va="top", fontsize=8.0, fontweight="bold", color="#30383c")

    # Right legend & summary panel
    ann.text(0.0, 0.97, "Hefei V2I Road Network", fontsize=9.8, fontweight="bold",
             color="#1a1f24", ha="left", va="top", transform=ann.transAxes)
    ann.plot([0.0, 0.17], [0.85, 0.85], color="#b1653f", lw=1.1, linestyle=(0, (4, 3)),
             transform=ann.transAxes, clip_on=False)
    ann.text(0.22, 0.85, "Sampling boundary", va="center", fontsize=7.8, transform=ann.transAxes)
    ann.plot([0.0, 0.17], [0.76, 0.76], color="#aeb7be", lw=1.1,
             transform=ann.transAxes, clip_on=False)
    ann.text(0.22, 0.76, "Drivable road links", va="center", fontsize=7.8, transform=ann.transAxes)
    ann.scatter([0.085], [0.66], marker="*", s=110, color="#c1121f",
                edgecolors="white", linewidths=0.6, transform=ann.transAxes, clip_on=False)
    ann.text(0.22, 0.66, "Fixed RSUs (3 nodes)", va="center", fontsize=7.8,
             fontweight="bold", color="#8a0d16", transform=ann.transAxes)
    ann.scatter([0.085], [0.56], s=24, c="#2c7fb8", edgecolors="#1a1f24", linewidths=0.35,
                transform=ann.transAxes, clip_on=False)
    ann.text(0.22, 0.56, "Sites colored by $\\beta(x_j)$", va="center", fontsize=7.8,
             transform=ann.transAxes)

    # Compact horizontal colorbar for normalized V2I sector rate beta(x_j)
    cax = fig.add_axes([0.685, 0.43, 0.275, 0.038])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal", ticks=[0.35, 0.52, 0.75, 1.00])
    cb.ax.tick_params(labelsize=7.0, length=2.5, width=0.6, pad=1.5)
    cb.set_label("Normalized V2I rate $\\beta(x_j)$", fontsize=7.5, labelpad=2.5, color="#1a1f24")
    cb.outline.set_linewidth(0.6)

    med_d = float(np.median(list(dists.values())))
    ann.text(0.0, 0.31,
             f'{info["component_nodes"]:,} road nodes\n'
             f'{info["component_directed_edges"]:,} directed links\n'
             f'{info["grid_points"]} candidate sites\n'
             f'3 RSUs (5.9 GHz C-V2X)\n'
             f'Median RSU dist.: {med_d:.0f} m',
             linespacing=1.45, fontsize=7.6, color="#3b454b", va="top", transform=ann.transAxes)
    ann.text(0.0, 0.01, "Map data \u00a9 OpenStreetMap\ncontributors \u00b7 ODbL",
             fontsize=6.5, color="#5b666b", va="bottom", transform=ann.transAxes)

    fig.savefig(OUT_PDF, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    print(f"Wrote {OUT_PDF}")


if __name__ == "__main__":
    main()

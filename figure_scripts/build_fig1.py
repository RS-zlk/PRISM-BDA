"""Candidate Fig 1 (fig:study_area): non-destructive preview fixing P0 margin + P1 A2 palette/contrast.

"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from matplotlib.collections import PatchCollection
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe

STROKE_WHITE = [pe.withStroke(linewidth=2.0, foreground="white")]

PROJECT = Path(__file__).resolve().parents[2]
GIS_DIR = PROJECT / "paper/assets/gis_ne"
SPLITS_CSV = PROJECT / "docs/background/raw_results/splits/bright_turkey_spatial_splits.csv"
OUT_DIR = PROJECT / "paper/figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Exact 185.0 x 120.0 mm physical canvas
W_MM, H_MM = 185.0, 120.0
FIG_W, FIG_H = W_MM / 25.4, H_MM / 25.4

# Unified A2 palette (harmonized across Figs. 1-11; zero old #0072B2)
C_PRISM = "#236396"
C_TEST = "#D55E00"
C_TEAL = "#1E847F"
C_TEAL_TXT = "#145956"
C_INK = "#1E293B"
C_GRAY_DK = "#475569"
C_COAST = "#64748B"
C_PROV = "#94A3B8"
SPLIT_COLORS = {"train": "#236396", "val": "#7EC4D9", "test": "#D55E00"}

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica"],
    "mathtext.fontset": "stixsans",
    "font.size": 7.15,
    "axes.titlesize": 9.15,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.15,
    "xtick.labelsize": 7.15,
    "ytick.labelsize": 7.15,
    "legend.fontsize": 7.15,
    "axes.linewidth": 0.65,
    "axes.edgecolor": "#334155",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "hatch.linewidth": 0.45,
})


def load_geojson_polys(path: Path, filter_fn=None) -> list[np.ndarray]:
    data = json.loads(path.read_text(encoding="utf-8"))
    polys = []
    for feat in data["features"]:
        props = feat.get("properties", {})
        if filter_fn and not filter_fn(props):
            continue
        geom = feat["geometry"]
        if not geom:
            continue
        gtype = geom["type"]
        coords = geom["coordinates"]
        if gtype == "Polygon":
            polys.append(np.asarray(coords[0], dtype=float))
        elif gtype == "MultiPolygon":
            for part in coords:
                polys.append(np.asarray(part[0], dtype=float))
    return polys


def _ring_area(ring: np.ndarray) -> float:
    x, y = ring[:, 0], ring[:, 1]
    return 0.5 * float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def load_geojson_land_and_holes(path: Path, min_hole_area: float = 0.01) -> tuple[list[np.ndarray], list[np.ndarray]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    outers: list[np.ndarray] = []
    holes: list[np.ndarray] = []
    for feat in data["features"]:
        geom = feat.get("geometry")
        if not geom:
            continue
        gtype = geom["type"]
        coords = geom["coordinates"]
        parts = [coords] if gtype == "Polygon" else (coords if gtype == "MultiPolygon" else [])
        for part in parts:
            outers.append(np.asarray(part[0], dtype=float))
            for ring in part[1:]:
                arr = np.asarray(ring, dtype=float)
                if len(arr) >= 3 and _ring_area(arr) >= min_hole_area:
                    holes.append(arr)
    return outers, holes


def plot_polys(ax: plt.Axes, polys: list[np.ndarray], fc: str, ec: str, lw: float, zorder: int = 2) -> None:
    patches = [Polygon(p, closed=True) for p in polys if len(p) >= 3]
    if patches:
        pc = PatchCollection(patches, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder)
        ax.add_collection(pc)


def add_geo_scalebar(
    ax: plt.Axes,
    lon_span: tuple[float, float],
    lat_span: tuple[float, float],
    km_len: float,
    loc: str = "bl",
    ref_lat: float | None = None,
    label_override: str | None = None,
    label_ha: str = "center",
) -> None:
    mid_lat = ref_lat if ref_lat is not None else 0.5 * (lat_span[0] + lat_span[1])
    deg_len = km_len / (111.32 * math.cos(math.radians(mid_lat)))
    w = lon_span[1] - lon_span[0]
    h = lat_span[1] - lat_span[0]
    if loc == "bl":
        x0 = lon_span[0] + 0.055 * w
        y0 = lat_span[0] + 0.085 * h
    else:
        x0 = lon_span[1] - 0.055 * w - deg_len
        y0 = lat_span[0] + 0.085 * h
    ax.plot([x0, x0 + deg_len], [y0, y0], color="white", lw=3.0, solid_capstyle="butt", zorder=11.5)
    ax.plot([x0, x0 + deg_len], [y0, y0], color=C_INK, lw=1.7, solid_capstyle="butt", zorder=12)
    ax.plot([x0, x0], [y0 - 0.016 * h, y0 + 0.016 * h], color=C_INK, lw=1.0, zorder=12)
    ax.plot([x0 + deg_len, x0 + deg_len], [y0 - 0.016 * h, y0 + 0.016 * h], color=C_INK, lw=1.0, zorder=12)
    if label_override is not None:
        lbl = label_override
    else:
        lbl = f"{int(km_len):,} km" if km_len >= 1000 else f"{int(km_len)} km"
    tx = (x0 + deg_len) if label_ha == "right" else (x0 if label_ha == "left" else x0 + 0.5 * deg_len)
    ax.text(
        tx, y0 + 0.032 * h, lbl,
        ha=label_ha, va="bottom", fontsize=7.15, fontweight="bold", color=C_INK,
        path_effects=STROKE_WHITE, zorder=13,
    )




def map_axes(fig, left, bottom, width, height):
    return fig.add_axes([left / W_MM, bottom / H_MM, width / W_MM, height / H_MM])


def basemap(record, name):
    path = GIS_DIR / f"fig1_{name}.png"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == record["maps"][name]["sha256"]
    return plt.imread(path)


def tile_bounds(tile, grids):
    grid = grids[tile["region_id"]]
    east, north = grid["origin"]
    dx, dy = grid["pixel_m"]
    left = east + int(tile["mosaic_col"]) * dx
    top = north - int(tile["mosaic_row"]) * dy
    return left, top - 1024 * dy, 1024 * dx, 1024 * dy


def draw_tiles(axis, tiles, grids, detail=False):
    for tile in tiles:
        left, bottom, width, height = tile_bounds(tile, grids)
        split = tile["split"]
        color = mpl.colors.to_rgba(SPLIT_COLORS[split], 0.52 if detail else 0.87)
        axis.add_patch(Rectangle((left, bottom), width, height, fc=color, ec="white",
                                 hatch=("///" if detail else "/////") if split == "val" else None,
                                 lw=0.74 if detail else 0.22, zorder=3))


def draw_splits(fig, regions, record):
    grids = record["grids"]
    zoom = record["maps"]["osmaniye"]["bounds"]
    west, south, east, north = zoom
    for left, title in [(2.6, "(b) Spatial splits (BRIGHT-Opt)"), (127.0, "(c) Buffer detail (Osmaniye)")]:
        fig.text(left / W_MM, 60.5 / H_MM, title, va="center", fontsize=9.15, weight="bold", color=C_INK)
    totals = Counter(tile["split"] for tiles in regions.values() for tile in tiles)
    assert totals == {"train": 661, "val": 92, "test": 193}
    handles = [Rectangle((0, 0), 1, 1, fc=SPLIT_COLORS[key], ec="white", lw=0.2,
                         hatch="/////" if key == "val" else None, label=f"{label} ({totals[key]})")
               for key, label in [("train", "Train"), ("val", "Val buffer"), ("test", "Test")]]
    fig.legend(handles=handles, loc="center right", bbox_to_anchor=(121.5 / W_MM, 60.5 / H_MM),
               ncol=3, frameon=False, fontsize=7.15, handlelength=1.1, handletextpad=0.32, columnspacing=0.85)
    cities = [("turkey_01", "Gaziantep"), ("turkey_03", "Adiyaman"), ("turkey_02", "Osmaniye"),
              ("turkey_04", "Kahramanmaras"), ("turkey_05", "Antakya"), ("turkey_06", "Islahiye")]
    for index, (region, city) in enumerate(cities):
        row, col = divmod(index, 3)
        axis = map_axes(fig, 2.6 + col * 39.8, 31.25 - row * 28.5, 38.7, 38.7 / 1.6)
        tiles = regions[region]
        if region == "turkey_06":
            tiles = tiles + regions["turkey_07"] + regions["turkey_08"]
        axis.set_title(city, fontsize=7.60, color=C_INK, pad=1.8)
        left, bottom, right, top = record["maps"][region]["bounds"]
        streets = basemap(record, region)
        axis.imshow(np.clip(0.98 - (streets - 0.93) * 2.8, 0, 1), extent=(left, right, bottom, top))
        axis.set(xlim=(left, right), ylim=(bottom, top))
        axis.set_axis_off()
        draw_tiles(axis, tiles, grids)
        if region == "turkey_02":
            parent = axis
            axis.add_patch(Rectangle((west, south), east - west, north - south, fc="none", ec=C_INK,
                           lw=0.95, ls=(0, (3, 1.6)), path_effects=STROKE_WHITE, zorder=5))
            axis.text(east + 510, north + 500, "(c)", fontsize=7.15, weight="bold", color=C_INK,
                      path_effects=STROKE_WHITE, zorder=6)
        if index == 3:
            axis.plot([left + 280, left + 2280], [bottom + 400] * 2, color=C_INK, lw=1.1,
                      marker="|", ms=3.4, path_effects=STROKE_WHITE, zorder=5)
            axis.text(left + 1280, bottom + 680, "2 km", ha="center", fontsize=7.15,
                      color=C_INK, weight="bold", path_effects=STROKE_WHITE, zorder=5)

    detail = map_axes(fig, 128.6, 8.5, 48, 48)
    detail.imshow(basemap(record, "osmaniye"), extent=(west, east, south, north))
    detail.set(xlim=(west, east), ylim=(south, north), xticks=[], yticks=[])
    selected = []
    for tile in regions["turkey_02"]:
        left, bottom, width, height = tile_bounds(tile, grids)
        if west < left + width / 2 < east and south < bottom + height / 2 < north:
            selected.append(tile)
    assert Counter(tile["split"] for tile in selected) == {"train": 18, "val": 6, "test": 12}
    draw_tiles(detail, selected, grids, detail=True)
    for spine in detail.spines.values():
        spine.set_zorder(6)
    for key, label in [("test", "Test block"), ("val", "Validation buffer"), ("train", "Train block")]:
        band = [tile_bounds(tile, grids) for tile in selected if tile["split"] == key]
        lower = min(bounds[1] for bounds in band)
        upper = max(bounds[1] + bounds[3] for bounds in band)
        detail.text(west + 65, (upper + lower) / 2, label, color=C_INK, fontsize=7.60, weight="bold",
                    va="center", bbox=dict(boxstyle="square,pad=0.20", fc="white", alpha=0.92, ec="none"), zorder=6)
        if key == "val":
            assert abs(upper - lower - 312.5) < 0.01
            for boundary in (lower, upper):
                detail.plot([east, east + 135], [boundary] * 2, color=C_INK, lw=0.65, clip_on=False)
            detail.annotate("", xy=(east + 90, upper), xytext=(east + 90, lower), annotation_clip=False,
                            arrowprops=dict(arrowstyle="<->", shrinkA=0, shrinkB=0, lw=0.9, color=C_INK))
            detail.text(east + 200, (upper + lower) / 2, "Min. gap", color=C_INK, fontsize=7.15,
                        va="center", weight="bold", ha="center", rotation=90)
    for boundary in (north, south):
        start = fig.transFigure.inverted().transform(parent.transData.transform((east, boundary)))
        end = fig.transFigure.inverted().transform(detail.transData.transform((west, boundary)))
        bend = [(123.7 / W_MM, 36 / H_MM)] if boundary == south else []
        fig.add_artist(Line2D(*zip(start, *bend, end), transform=fig.transFigure,
                       ls=(0, (3, 2)), lw=0.55, color=C_COAST, zorder=2, path_effects=STROKE_WHITE))
    fig.text(154.5 / W_MM, 4.8 / H_MM, "Minimum train\u2013test gap \u2248 312.5 m", ha="center", va="center",
             fontsize=7.60, weight="bold", color=C_INK)


def make_fig1() -> None:
    record = json.loads((GIS_DIR / "fig1_grid.json").read_text())
    assert hashlib.sha256(SPLITS_CSV.read_bytes()).hexdigest() == record["splits_sha256"]
    bm_a2 = np.asarray(Image.open(GIS_DIR / "esri_imagery_c_a2.png").convert("RGB"))
    bm_a3 = np.asarray(Image.open(GIS_DIR / "esri_imagery_c_a3.png").convert("RGB"))

    land_outers, land_holes = load_geojson_land_and_holes(GIS_DIR / "land_coastline.geojson")
    prov_tr = load_geojson_polys(GIS_DIR / "provinces_tr_jp.geojson", filter_fn=lambda p: p.get("adm0_a3") == "TUR")
    prov_jp = load_geojson_polys(GIS_DIR / "provinces_tr_jp.geojson", filter_fn=lambda p: p.get("adm0_a3") == "JPN")

    rows = list(csv.DictReader(open(SPLITS_CSV, encoding="utf-8")))
    reg_tiles: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        reg_tiles[r["region_id"]].append(r)

    ne_extra = len(reg_tiles["turkey_07"]) + len(reg_tiles["turkey_08"])
    assert len(reg_tiles["turkey_01"]) == 181
    assert len(reg_tiles["turkey_02"]) == 179
    assert len(reg_tiles["turkey_03"]) == 171
    assert len(reg_tiles["turkey_04"]) == 160
    assert len(reg_tiles["turkey_05"]) == 130
    assert len(reg_tiles["turkey_06"]) == 123
    assert ne_extra == 2

    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="white")
    # Shifted ax1 right from 9.0 -> 10.0 mm (width 70.3 mm) to ensure left text margin >= 2.8 mm
    ax1 = map_axes(fig, 10.0, 77.5, 70.3, 35.0)
    west, south, east, north = record["maps"]["overview"]["bounds"]
    lon1, lat1 = (15.0, east), (0.0, 68.0)
    overview = basemap(record, "overview")
    gray = overview @ [0.299, 0.587, 0.114]
    softened = 0.58 * (0.38 * overview + 0.62 * gray[..., None]) + 0.42
    ax1.imshow(softened, extent=[west, east, south, north], aspect="auto", zorder=1)
    plot_polys(ax1, land_outers, "none", C_COAST, 0.36)
    plot_polys(ax1, land_holes, "none", C_COAST, 0.32)
    ax1.set_xlim(*lon1)
    ax1.set_ylim(*lat1)

    ax1.add_patch(Rectangle((34.4, 35.5), 5.2, 3.4, fc="none", ec=C_PRISM, lw=1.35, zorder=6))
    ax1.add_patch(Rectangle((134.8, 35.1), 5.4, 3.5, fc="none", ec=C_TEST, lw=1.35, zorder=6))
    ax1.text(37.0, 42.5, "SE Turkey (a2)", ha="center", va="bottom",
             fontsize=7.15, fontweight="bold", color=C_PRISM, path_effects=STROKE_WHITE, zorder=8)
    ax1.text(146.5, 42.5, "Noto, Japan (a3)", ha="right", va="bottom",
             fontsize=7.15, fontweight="bold", color=C_TEST, path_effects=STROKE_WHITE, zorder=8)

    # Geographic overview (0-68N): linear scale bar and north arrow omitted due to latitudinal distortion & explicit graticule

    ax1.set_xticks([30, 60, 90, 120, 150])
    ax1.set_xticklabels(["30°E", "60°E", "90°E", "120°E", "150°E"])
    ax1.set_yticks([0, 20, 40, 60])
    ax1.set_yticklabels(["0°", "20°N", "40°N", "60°N"])
    ax1.grid(color="#94A3B8", ls=":", lw=0.45, alpha=0.45, zorder=3)
    ax1.set_title("(a1) Study regions", loc="left", pad=4, fontsize=9.15)

    # (a2) SE Turkey
    ax2 = map_axes(fig, 89.4, 77.5, 35 * 5.2 * math.cos(math.radians(37.2)) / 3.4, 35)
    lon2, lat2 = (34.4, 39.6), (35.5, 38.9)
    ax2.imshow(bm_a2, extent=[lon2[0], lon2[1], lat2[0], lat2[1]], aspect="auto", zorder=1)
    plot_polys(ax2, prov_tr, "none", C_PROV, 0.38, zorder=2.5)
    plot_polys(ax2, land_outers, "none", C_COAST, 0.55, zorder=3)
    ax2.set_xlim(*lon2)
    ax2.set_ylim(*lat2)
    ax2.set_aspect(1.0 / math.cos(math.radians(37.2)), adjustable="box")

    bright_cities = [
        ("Kahramanmaras", 36.93, 37.58, (36.45, 38.24), "center", "bottom", True),
        ("Adiyaman",      38.28, 37.76, (38.28, 37.56), "center", "top",    False),
        ("Gaziantep",     37.38, 37.07, (37.62, 37.04), "left",   "center", False),
        ("Osmaniye",      36.25, 37.07, (36.04, 37.24), "right",  "bottom", True),
        ("Antakya",       36.16, 36.20, (36.46, 36.06), "left",   "center", False),
        ("Islahiye",      36.64, 37.02, (37.04, 36.52), "left",   "top",    True),
    ]
    for nm, lo, la, (tx, ty), ha, va, use_leader in bright_cities:
        ax2.scatter([lo], [la], s=20, color=C_PRISM, edgecolors="white", lw=0.65, zorder=8)
        if use_leader:
            ann = ax2.annotate(
                nm, xy=(lo, la), xytext=(tx, ty),
                ha=ha, va=va, fontsize=7.15, fontweight="bold", color=C_INK,
                arrowprops=dict(arrowstyle="-", color=C_PRISM, lw=0.68, shrinkA=1.5, shrinkB=2.5),
                zorder=10,
            )
            ann.set_path_effects(STROKE_WHITE)
        else:
            ax2.text(tx, ty, nm, ha=ha, va=va, fontsize=7.15, fontweight="bold", color=C_INK,
                     path_effects=STROKE_WHITE, zorder=10)

    ax2.scatter([36.74], [37.17], s=26, marker="D", color=C_TEAL, edgecolors="white", lw=0.65, zorder=9)
    ann_nu = ax2.annotate(
        "Nurdagi", xy=(36.74, 37.17), xytext=(35.88, 37.76),
        ha="right", va="bottom", fontsize=7.15, fontweight="bold", color=C_TEAL_TXT,
        arrowprops=dict(arrowstyle="-", color=C_TEAL_TXT, lw=0.72, shrinkA=1.5, shrinkB=2.5),
        zorder=11,
    )
    ann_nu.set_path_effects(STROKE_WHITE)

    add_geo_scalebar(ax2, lon2, lat2, km_len=100, loc="bl")
    ax2.set_xticks([35, 37, 39])
    ax2.set_xticklabels(["35°E", "37°E", "39°E"])
    ax2.set_yticks([36, 37, 38])
    ax2.set_yticklabels(["36°N", "37°N", "38°N"])
    ax2.grid(color="#94A3B8", ls=":", lw=0.45, alpha=0.45, zorder=3)
    ax2.set_title("(a2) SE Turkey", loc="left", pad=4, fontsize=9.15)

    # (a3) Noto Peninsula, Japan
    ax3 = map_axes(fig, 140.8, 77.5, 35 * 5.4 * math.cos(math.radians(37.0)) / 3.5, 35)
    lon3, lat3 = (134.8, 140.2), (35.1, 38.6)
    ax3.imshow(bm_a3, extent=[lon3[0], lon3[1], lat3[0], lat3[1]], aspect="auto", zorder=1)
    plot_polys(ax3, prov_jp, "none", C_PROV, 0.38, zorder=2.5)
    plot_polys(ax3, land_outers, "none", C_COAST, 0.55, zorder=3)
    ax3.set_xlim(*lon3)
    ax3.set_ylim(*lat3)
    ax3.set_aspect(1.0 / math.cos(math.radians(37.0)), adjustable="box")

    noto_towns = [
        ("Wajima",  136.90, 37.39, (136.20, 37.86), "right", "bottom"),
        ("Suzu",    137.26, 37.44, (137.90, 37.86), "left",  "bottom"),
        ("Anamizu", 136.91, 37.23, (136.44, 37.22), "right", "center"),
        ("Nanao",   136.97, 37.04, (137.76, 36.86), "left",  "top"),
    ]
    for nm, lo, la, (tx, ty), ha, va in noto_towns:
        ax3.scatter([lo], [la], s=17, marker="^", color=C_TEST, edgecolors="white", lw=0.72, zorder=8)
        ann = ax3.annotate(
            nm, xy=(lo, la), xytext=(tx, ty),
            ha=ha, va=va, fontsize=7.15, fontweight="bold", color=C_INK,
            arrowprops=dict(arrowstyle="-", color=C_TEST, lw=0.68, shrinkA=1.5, shrinkB=2.5),
            zorder=10,
        )
        ann.set_path_effects(STROKE_WHITE)

    add_geo_scalebar(ax3, lon3, lat3, km_len=100, loc="br")
    ax3.set_xticks([135, 137, 139])
    ax3.set_xticklabels(["135°E", "137°E", "139°E"])
    ax3.set_yticks([36, 37, 38])
    ax3.set_yticklabels(["36°N", "37°N", "38°N"])
    ax3.grid(color="#94A3B8", ls=":", lw=0.45, alpha=0.45, zorder=3)
    ax3.set_title("(a3) Noto Peninsula, Japan", loc="left", pad=4, fontsize=9.15)

    for axis in (ax1, ax2, ax3):
        axis.tick_params(pad=1.8, length=2.5)
        axis.set_title(axis.get_title(loc="left"), loc="left", pad=4, color=C_INK)
    map_handles = [
        Line2D([0], [0], marker="o", ms=4.8, mfc=C_PRISM, mec="white", mew=0.6, ls="none", label="BRIGHT-Opt (6 cities)"),
        Line2D([0], [0], marker="D", ms=4.6, mfc=C_TEAL, mec="white", mew=0.6, ls="none", label="Nurdagi"),
        Line2D([0], [0], marker="^", ms=4.8, mfc=C_TEST, mec="white", mew=0.6, ls="none", label="Noto (4 towns)"),
    ]
    fig.legend(
        handles=map_handles, loc="center", bbox_to_anchor=(0.5, 68.5 / H_MM),
        ncol=3, frameon=False, fontsize=7.15, handletextpad=0.35, columnspacing=1.5,
    )

    draw_splits(fig, reg_tiles, record)

    pdf_out = OUT_DIR / "Fig1_study_area_and_zero_leakage_splits.pdf"
    png_stem = OUT_DIR / "Fig1_study_area_and_zero_leakage_splits"
    fig.savefig(pdf_out, dpi=360, facecolor="white", metadata={"CreationDate": None})
    plt.close(fig)
    subprocess.run(["pdftoppm", "-png", "-r", "300", "-singlefile", str(pdf_out), str(png_stem)], check=True)
    print(f"[SAVED] {pdf_out}")


if __name__ == "__main__":
    make_fig1()

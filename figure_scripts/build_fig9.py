"""Final Fig 9 (fig:district_mapping): District-Scale Building Damage Mapping in Antakya (v3 final).

Final manuscript output:
  paper/figures/Fig9_antakya_district_mapping.{pdf,png}

Strict print & scientific standards:
- Exact 185.0 x 198.0 mm physical canvas; NO bbox_inches="tight"; strict Swiss-grid rulers [15.0, 182.6] mm.
- Arial/Helvetica; strict 3-tier typography [7.15, 8.15, 9.15] pt; pdf.fonttype = 42; PNG rendered at 300 dpi via pdftoppm.
- Merged Panel (a) ('(a) Antakya district map and zoomed views'): contiguous 5x3 test mosaic (15 tiles, 1.116 km^2
  valid coverage, EPSG:32637 -> WGS84 graticule, minimalist North arrow, 500 m scale bar, external A/B badges)
  plus Zoom A and Zoom B rows (25 m scale bars, natural English 'Connected components', zero '8-CC').
- Panel (b) ('(b) District-scale counts'): horizontal count bars for total instances/components and damaged counts.
- Preserves all geographic corner, mosaic count, foreground XOR, and zoom IoU/class assertions intact.
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Patch, Polygon, Rectangle
from matplotlib.legend_handler import HandlerBase
from scipy.ndimage import binary_erosion
from scipy.optimize import linear_sum_assignment

PROJECT = Path(__file__).resolve().parents[2]
ANTAKYA_DIR = PROJECT / "paper/assets/stage_b/gpu_outputs/antakya_27"
OUT_DIR = PROJECT / "paper/figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Exact 185.0 x 200.0 mm physical canvas (+2.0 mm height for >=2.5 mm top & bottom margins; tiles 100% preserved)
W_MM, H_MM = 185.0, 200.0
FIG_W, FIG_H = W_MM / 25.4, H_MM / 25.4

C_TEAL = "#1E847F"
C_ORANGE = "#D55E00"
C_BLUE = "#236396"
C_AMBER = "#E6A336"
C_SLATE_BAR = "#64748B"
C_BASE_GRAY = "#D2D8E0"
C_INK = "#1E293B"
C_GRAY_DK = "#475569"
C_GRID = "#E2E8F0"
C_INVALID_BG = "#CBD5E1"
C_INVALID_FG = "#64748B"

STROKE_DARK = [pe.withStroke(linewidth=1.9, foreground="#0F172A")]
STROKE_DARK_TIGHT = [pe.withStroke(linewidth=1.35, foreground="#0F172A")]

CC8_PALETTE = np.array([
    [56, 189, 248],
    [244, 114, 182],
    [163, 230, 53],
    [251, 191, 36],
    [167, 139, 250],
    [45, 212, 191],
    [251, 146, 60],
    [129, 140, 248],
    [248, 113, 113],
    [74, 222, 128],
], dtype=np.float32)

W_UTM = 242933.313640
N_UTM = 4012529.063200
DX_M = 0.305184931681
DY_M = -0.305177734807
MOSAIC_W = 5120
MOSAIC_H = 3072

GRID_SIDS = [
    ["bright_turkey_00000816", "bright_turkey_00000817", "bright_turkey_00000818", "bright_turkey_00000819", "bright_turkey_00000820"],
    ["bright_turkey_00000821", "bright_turkey_00000822", "bright_turkey_00000823", "bright_turkey_00000824", "bright_turkey_00000825"],
    ["bright_turkey_00000830", "bright_turkey_00000831", "bright_turkey_00000832", "bright_turkey_00000833", "bright_turkey_00000834"],
]

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica"],
    "font.size": 7.15,
    "axes.titlesize": 8.15,
    "axes.labelsize": 8.15,
    "xtick.labelsize": 7.15,
    "ytick.labelsize": 7.15,
    "axes.linewidth": 0.70,
    "axes.edgecolor": "#334155",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


class MultiColorSwatchHandler(HandlerBase):
    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        cols = ["#38BDF8", "#FBBF24", "#A78BFA"]
        sw = width / 3.0
        artists = [Rectangle((xdescent + i * sw, ydescent), sw, height, fc=c, ec="none", transform=trans) for i, c in enumerate(cols)]
        artists.append(Rectangle((xdescent, ydescent), width, height, fc="none", ec="#0F172A", lw=0.60, transform=trans))
        return artists


class DamagedSwatchHandler(HandlerBase):
    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        bg = Rectangle((xdescent, ydescent), width, height, fc=C_ORANGE, ec="none", transform=trans)
        ht = Rectangle((xdescent, ydescent), width, height, fc="none", ec="#FFF8E0", hatch="\\\\\\\\", lw=0.0, transform=trans)
        bd = Rectangle((xdescent, ydescent), width, height, fc="none", ec="#000000", lw=1.35, transform=trans)
        return [bg, ht, bd]


class ZoomBoxHandler(HandlerBase):
    def __init__(self, dashed: bool = False):
        super().__init__()
        self.dashed = dashed

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        ls = (0, (2.6, 1.5)) if self.dashed else "-"
        outer = Rectangle((xdescent, ydescent), width, height, fc="none", ec="#0F172A", lw=1.9, ls=ls, transform=trans)
        inner = Rectangle((xdescent, ydescent), width, height, fc="none", ec="#FDE047", lw=0.95, ls=ls, transform=trans)
        return [outer, inner]


def utm37n_to_wgs84(E: np.ndarray | float, N: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    E = np.asarray(E, dtype=np.float64)
    N = np.asarray(N, dtype=np.float64)
    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    ep2 = e2 / (1.0 - e2)
    k0 = 0.9996
    lon0 = math.radians(39.0)
    x = E - 500000.0
    M = N / k0
    mu = M / (a * (1.0 - e2 / 4.0 - 3.0 * e2**2 / 64.0 - 5.0 * e2**3 / 256.0))
    e1 = (1.0 - math.sqrt(1.0 - e2)) / (1.0 + math.sqrt(1.0 - e2))
    phi1 = (
        mu
        + (3.0 * e1 / 2.0 - 27.0 * e1**3 / 32.0) * np.sin(2.0 * mu)
        + (21.0 * e1**2 / 16.0 - 55.0 * e1**4 / 32.0) * np.sin(4.0 * mu)
        + (151.0 * e1**3 / 96.0) * np.sin(6.0 * mu)
        + (1097.0 * e1**4 / 512.0) * np.sin(8.0 * mu)
    )
    sinp = np.sin(phi1)
    cosp = np.cos(phi1)
    tanp = np.tan(phi1)
    N1 = a / np.sqrt(1.0 - e2 * sinp**2)
    T1 = tanp**2
    C1 = ep2 * cosp**2
    R1 = a * (1.0 - e2) / (1.0 - e2 * sinp**2) ** 1.5
    D = x / (N1 * k0)
    lat = phi1 - (N1 * tanp / R1) * (
        D**2 / 2.0
        - (5.0 + 3.0 * T1 + 10.0 * C1 - 4.0 * C1**2 - 9.0 * ep2) * D**4 / 24.0
        + (61.0 + 90.0 * T1 + 298.0 * C1 + 45.0 * T1**2 - 252.0 * ep2 - 3.0 * C1**2) * D**6 / 720.0
    )
    lon = lon0 + (
        D
        - (1.0 + 2.0 * T1 + C1) * D**3 / 6.0
        + (5.0 - 2.0 * C1 + 28.0 * T1 - 3.0 * C1**2 + 8.0 * ep2 + 24.0 * T1**2) * D**5 / 120.0
    ) / cosp
    return np.degrees(lon), np.degrees(lat)


def px_to_wgs84(px_x: np.ndarray | float, px_y: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    E = W_UTM + np.asarray(px_x, dtype=np.float64) * DX_M
    N = N_UTM + np.asarray(px_y, dtype=np.float64) * DY_M
    return utm37n_to_wgs84(E, N)


def border_tick_pos(axis: str, target_val: float, fixed_coord: float) -> float | None:
    if axis == "x":
        xs = np.linspace(0.0, float(MOSAIC_W), 2001)
        ys = np.full_like(xs, fixed_coord)
        lons, _ = px_to_wgs84(xs, ys)
        if lons.min() <= target_val <= lons.max():
            return float(np.interp(target_val, lons, xs))
    else:
        ys = np.linspace(0.0, float(MOSAIC_H), 2001)
        xs = np.full_like(ys, fixed_coord)
        _, lats = px_to_wgs84(xs, ys)
        if lats.min() <= target_val <= lats.max():
            return float(np.interp(target_val, lats[::-1], ys[::-1]))
    return None


def apply_invalid_hatch(rgb: np.ndarray, valid_mask: np.ndarray, period: int = 12, width: int = 3) -> np.ndarray:
    inv = ~valid_mask.astype(bool)
    if not inv.any():
        return rgb
    out = rgb.copy()
    h, w = inv.shape
    yy, xx = np.mgrid[0:h, 0:w]
    stripe = ((xx + yy) % period) < width
    out[inv] = np.array([226, 232, 240], dtype=np.uint8)
    out[inv & stripe] = np.array([148, 163, 184], dtype=np.uint8)
    return out


def render_instances_crop(base_rgb: np.ndarray, inst_map: np.ndarray, inst_cls: np.ndarray, valid_crop: np.ndarray) -> np.ndarray:
    vis = base_rgb.astype(np.float32) * 0.85
    h, w = inst_map.shape
    yy, xx = np.mgrid[0:h, 0:w]
    stripe_grid = ((xx - yy) % 6) < 1
    for iid in np.unique(inst_map):
        if iid <= 0:
            continue
        m = inst_map == int(iid)
        if m.sum() < 16:
            continue
        is_dmg = int(inst_cls[int(iid) - 1]) == 2
        if is_dmg:
            fill = np.array([213, 94, 0], dtype=np.float32)
            vis[m] = 0.40 * vis[m] + 0.60 * fill
            er1 = binary_erosion(m, iterations=1)
            er3 = binary_erosion(m, iterations=3)
            hatch_m = er3 & stripe_grid
            vis[hatch_m] = 0.22 * vis[hatch_m] + 0.78 * np.array([255, 248, 224], dtype=np.float32)
            outer_halo = m & (~er1)
            bold_blk = er1 & (~er3)
            vis[outer_halo] = np.array([255, 250, 235], dtype=np.float32)
            vis[bold_blk] = np.array([0, 0, 0], dtype=np.float32)
        else:
            fill = np.array([30, 132, 127], dtype=np.float32)
            edge = np.array([240, 253, 250], dtype=np.float32)
            vis[m] = 0.64 * vis[m] + 0.36 * fill
            b = m & (~binary_erosion(m, iterations=1))
            vis[b] = edge
    return apply_invalid_hatch(np.clip(vis, 0, 255).astype(np.uint8), valid_crop, period=6, width=2)


def render_cc8_crop(base_rgb: np.ndarray, cc8_map: np.ndarray, valid_crop: np.ndarray, highlight_ids: dict[int, tuple] | None = None) -> np.ndarray:
    vis = base_rgb.astype(np.float32) * 0.80
    highlight_ids = highlight_ids or {}
    for cid in np.unique(cc8_map):
        if cid <= 0:
            continue
        cid_int = int(cid)
        m = cc8_map == cid_int
        if m.sum() < 16:
            continue
        col = np.array(highlight_ids[cid_int], dtype=np.float32) if cid_int in highlight_ids else CC8_PALETTE[(cid_int * 3 + 1) % len(CC8_PALETTE)]
        vis[m] = 0.45 * vis[m] + 0.55 * col
        b = m & (~binary_erosion(m, iterations=1))
        vis[b] = np.array([255, 255, 255], dtype=np.float32)
    return apply_invalid_hatch(np.clip(vis, 0, 255).astype(np.uint8), valid_crop, period=6, width=2)


def match_full_tile(gt_full: np.ndarray, pr_full: np.ndarray, valid_mask: np.ndarray) -> tuple[dict, dict, np.ndarray, np.ndarray]:
    vm = valid_mask.astype(bool)
    gt_f = (gt_full * vm).astype(np.int32)
    pr_f = (pr_full * vm).astype(np.int32)
    g_cnt = np.bincount(gt_f.ravel())
    p_cnt = np.bincount(pr_f.ravel())
    g_all = [int(i) for i in range(1, len(g_cnt)) if g_cnt[i] >= 16]
    p_all = [int(i) for i in range(1, len(p_cnt)) if p_cnt[i] >= 16]
    g_idx = {g: i for i, g in enumerate(g_all)}
    p_idx = {p: i for i, p in enumerate(p_all)}
    mask_both = (gt_f > 0) & (pr_f > 0)
    max_p = int(pr_f.max()) + 1
    codes = gt_f[mask_both].astype(np.int64) * max_p + pr_f[mask_both].astype(np.int64)
    u_codes, u_cnts = np.unique(codes, return_counts=True)
    iou = np.zeros((len(g_all), len(p_all)), dtype=np.float64)
    for code, inter in zip(u_codes, u_cnts):
        g = int(code // max_p)
        p = int(code % max_p)
        if g in g_idx and p in p_idx:
            iou[g_idx[g], p_idx[p]] = inter / (g_cnt[g] + p_cnt[p] - inter)
    ri, ci = linear_sum_assignment(-iou) if (len(g_all) and len(p_all)) else ([], [])
    g2p = {g_all[r]: (p_all[c], float(iou[r, c])) for r, c in zip(ri, ci) if iou[r, c] >= 0.5}
    p2g = {p: g for g, (p, _) in g2p.items()}
    return g2p, p2g, gt_f, pr_f


def add_scale_bar(ax: plt.Axes, sz_w: float, sz_h: float, bar_px: float, label_txt: str,
                  loc: str = "br", fontsize: float = 7.15) -> None:
    pad_x = max(7.0, sz_w * 0.04)
    pad_y = max(7.0, sz_h * 0.05)
    if loc == "br":
        x1 = sz_w - pad_x
        x0 = x1 - bar_px
    else:
        x0 = pad_x
        x1 = x0 + bar_px
    y = sz_h - pad_y
    ax.plot([x0, x1], [y, y], color="white", lw=2.6, solid_capstyle="butt", zorder=14)
    ax.plot([x0, x1], [y, y], color="#0F172A", lw=1.2, solid_capstyle="butt", zorder=15)
    ax.text(
        0.5 * (x0 + x1), y - max(4.0, sz_h * 0.025), label_txt, ha="center", va="bottom",
        fontsize=fontsize, fontweight="bold", color="white", path_effects=STROKE_DARK, zorder=16,
    )


def draw_clean_north_arrow(ax: plt.Axes, cx: float, y_bot: float, height: float = 340.0, half_w: float = 105.0) -> None:
    y_top = y_bot - height
    y_notch = y_bot - height * 0.24
    ax.add_patch(Polygon([(cx, y_top), (cx - half_w, y_bot), (cx, y_notch)], closed=True,
                         facecolor="#0F172A", edgecolor="#0F172A", lw=0.75, zorder=18))
    ax.add_patch(Polygon([(cx, y_top), (cx + half_w, y_bot), (cx, y_notch)], closed=True,
                         facecolor="white", edgecolor="#0F172A", lw=0.75, zorder=18))
    txt = ax.text(cx, y_top - 45.0, "N", ha="center", va="bottom",
                  fontsize=8.15, fontweight="bold", color="#0F172A", zorder=19)
    txt.set_path_effects([pe.withStroke(linewidth=2.0, foreground="white")])


def build_mosaic_2x() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    ds = 2
    H_d, W_d = MOSAIC_H // ds, MOSAIC_W // ds
    gt_vis = np.zeros((H_d, W_d, 3), dtype=np.uint8)
    pr_vis = np.zeros((H_d, W_d, 3), dtype=np.uint8)
    gt_dmg_ds = np.zeros((H_d, W_d), dtype=bool)
    pr_dmg_ds = np.zeros((H_d, W_d), dtype=bool)
    vm_ds = np.zeros((H_d, W_d), dtype=bool)
    tot_gt = tot_gt_dmg = tot_pr = tot_pr_dmg = tot_cc = tot_val_px = 0

    for r_idx, row_sids in enumerate(GRID_SIDS):
        for c_idx, sid in enumerate(row_sids):
            z = np.load(ANTAKYA_DIR / f"{sid}.npz")
            vm = z["valid_mask"].astype(bool)
            tot_val_px += int(vm.sum())
            gt_f = (z["gt_inst_map"] * vm).astype(np.int32)
            pr_f = (z["v2_04_inst_map"] * vm).astype(np.int32)
            cc_f = (z["cc8_inst_map"] * vm).astype(np.int32)
            gc = z["gt_inst_classes"]
            pc = z["v2_04_inst_classes"]

            g_cnt = np.bincount(gt_f.ravel())
            p_cnt = np.bincount(pr_f.ravel())
            c_cnt = np.bincount(cc_f.ravel())
            g_ids = [i for i in range(1, len(g_cnt)) if g_cnt[i] >= 16]
            p_ids = [i for i in range(1, len(p_cnt)) if p_cnt[i] >= 16]
            c_ids = [i for i in range(1, len(c_cnt)) if c_cnt[i] >= 16]

            tot_gt += len(g_ids)
            tot_gt_dmg += sum(1 for i in g_ids if int(gc[i - 1]) == 2)
            tot_pr += len(p_ids)
            tot_pr_dmg += sum(1 for i in p_ids if int(pc[i - 1]) == 2)
            tot_cc += len(c_ids)

            base = z["post_rgb"].astype(np.float32) * 0.80
            gt_cls_lut = np.zeros(int(gt_f.max()) + 1, dtype=np.uint8)
            for i in g_ids:
                gt_cls_lut[i] = int(gc[i - 1])
            gt_sem = gt_cls_lut[gt_f]

            pr_cls_lut = np.zeros(int(pr_f.max()) + 1, dtype=np.uint8)
            for i in p_ids:
                pr_cls_lut[i] = int(pc[i - 1])
            pr_sem = pr_cls_lut[pr_f]

            def paint_sem(sem: np.ndarray, inst_f: np.ndarray, cls_arr: np.ndarray, valid_ids: list[int]) -> np.ndarray:
                img = base.copy()
                m1 = sem == 1
                img[m1] = 0.50 * img[m1] + 0.50 * np.array([30, 132, 127], dtype=np.float32)
                yy_t, xx_t = np.mgrid[0:1024, 0:1024]
                stripe_t = ((xx_t - yy_t) % 22) < 7
                dmg_ids = [i for i in valid_ids if int(cls_arr[i - 1]) == 2]
                for did in dmg_ids:
                    dm = inst_f == did
                    img[dm] = 0.14 * img[dm] + 0.86 * np.array([224, 102, 4], dtype=np.float32)
                    hm = dm & stripe_t
                    img[hm] = 0.15 * img[hm] + 0.85 * np.array([255, 250, 232], dtype=np.float32)
                img_d = img.reshape(512, 2, 512, 2, 3).mean(axis=(1, 3))
                return np.clip(img_d, 0, 255).astype(np.uint8)

            ry0, ry1 = r_idx * 512, (r_idx + 1) * 512
            cx0, cx1 = c_idx * 512, (c_idx + 1) * 512
            gt_vis[ry0:ry1, cx0:cx1] = paint_sem(gt_sem, gt_f, gc, g_ids)
            pr_vis[ry0:ry1, cx0:cx1] = paint_sem(pr_sem, pr_f, pc, p_ids)
            gt_dmg_ds[ry0:ry1, cx0:cx1] = (gt_sem == 2).reshape(512, 2, 512, 2).any(axis=(1, 3))
            pr_dmg_ds[ry0:ry1, cx0:cx1] = (pr_sem == 2).reshape(512, 2, 512, 2).any(axis=(1, 3))
            vm_ds[ry0:ry1, cx0:cx1] = vm.reshape(512, 2, 512, 2).mean(axis=(1, 3)) >= 0.5

    gt_vis = apply_invalid_hatch(gt_vis, vm_ds, period=18, width=4)
    pr_vis = apply_invalid_hatch(pr_vis, vm_ds, period=18, width=4)

    area_km2 = tot_val_px * abs(DX_M) * abs(DY_M) / 1e6
    assert tot_gt == 1358 and tot_gt_dmg == 141
    assert tot_pr == 1320 and tot_pr_dmg == 163
    assert tot_cc == 571
    assert abs(area_km2 - 1.116) < 0.001

    return gt_vis, pr_vis, gt_dmg_ds, pr_dmg_ds, dict(
        gt_total=tot_gt, gt_damaged=tot_gt_dmg,
        prism_total=tot_pr, prism_pred_damaged=tot_pr_dmg,
        cc8_total=tot_cc, valid_px=tot_val_px, valid_area_km2=round(area_km2, 4),
    )


def make_fig9() -> dict:
    corners = {
        "TL": tuple(float(v) for v in px_to_wgs84(0.0, 0.0)),
        "TR": tuple(float(v) for v in px_to_wgs84(float(MOSAIC_W), 0.0)),
        "BR": tuple(float(v) for v in px_to_wgs84(float(MOSAIC_W), float(MOSAIC_H))),
        "BL": tuple(float(v) for v in px_to_wgs84(0.0, float(MOSAIC_H))),
    }
    expected_corners = {
        "TL": (36.140017, 36.223478),
        "TR": (36.157382, 36.223892),
        "BR": (36.157688, 36.215450),
        "BL": (36.140325, 36.215036),
    }
    max_err_deg = 0.0
    for k, (lon, lat) in corners.items():
        elon, elat = expected_corners[k]
        err = max(abs(lon - elon), abs(lat - elat))
        max_err_deg = max(max_err_deg, err)
        assert err < 1e-4

    gt_mosaic, pr_mosaic, gt_dmg_ds, pr_dmg_ds, stats = build_mosaic_2x()
    print(f"[Fig9 mosaic] 15 official tiles: GT={stats['gt_total']} ({stats['gt_damaged']} dmg), "
          f"PRISM={stats['prism_total']} ({stats['prism_pred_damaged']} pred. dmg), "
          f"CC={stats['cc8_total']}, area={stats['valid_area_km2']:.4f} km^2, max_corner_err={max_err_deg:.2e} deg [ASSERT OK]")

    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="white")

    # GLOBAL SWISS-GRID RULERS (exact mm)
    X_TITLE = 2.40
    X_L = 15.00        # Main visual body left edge
    X_R = 182.60       # Main visual body right edge
    BODY_W = X_R - X_L  # 167.60 mm

    # =========================================================================
    # PANEL (a): Antakya District Map + Zoom A & Zoom B (Merged Unified Panel)
    # =========================================================================
    fig.text(
        X_TITLE / W_MM, 1.0 - 3.1 / H_MM,
        "(a) Antakya district map and zoomed views",
        fontsize=9.15, fontweight="bold", color=C_INK, ha="left", va="top",
    )

    map_gap_mm = 4.40
    map_w_mm = (BODY_W - map_gap_mm) / 2.0        # 81.60 mm
    map_h_mm = map_w_mm * (MOSAIC_H / MOSAIC_W)   # 48.96 mm
    map_top_mm = 12.90
    map_bot_fig = 1.0 - (map_top_mm + map_h_mm) / H_MM

    lon_ticks = [36.145, 36.150, 36.155]
    lat_ticks = [36.216, 36.220, 36.224]
    x_bot_ticks = [(val, border_tick_pos("x", val, float(MOSAIC_H))) for val in lon_ticks]
    x_top_ticks = [(val, border_tick_pos("x", val, 0.0)) for val in lon_ticks]
    y_left_ticks = [(val, border_tick_pos("y", val, 0.0)) for val in lat_ticks]
    y_right_ticks = [(val, border_tick_pos("y", val, float(MOSAIC_W))) for val in lat_ticks]

    box_A = (4096 + 177, 2048 + 150, 256, 256)
    box_B = (2048 + 87, 0 + 592, 256, 256)

    for m_idx, (m_title, m_img, m_dmg, is_left) in enumerate([
        ("Ground Truth", gt_mosaic, gt_dmg_ds, True),
        ("PRISM-BDA", pr_mosaic, pr_dmg_ds, False),
    ]):
        ax_x0_mm = X_L + m_idx * (map_w_mm + map_gap_mm)
        ax = fig.add_axes([ax_x0_mm / W_MM, map_bot_fig, map_w_mm / W_MM, map_h_mm / H_MM])
        ax.imshow(m_img, extent=[0, MOSAIC_W, MOSAIC_H, 0], interpolation="bilinear")
        ax.contour(
            m_dmg.astype(float), levels=[0.5], extent=[0, MOSAIC_W, MOSAIC_H, 0], origin="upper",
            colors=["#000000"], linewidths=0.85, zorder=6,
        )
        ax.set_xlim(0, MOSAIC_W)
        ax.set_ylim(MOSAIC_H, 0)
        ax.set_aspect("equal")

        for (_, xb), (_, xt) in zip(x_bot_ticks, x_top_ticks):
            if xb is not None and xt is not None:
                ax.plot([xt, xb], [0, MOSAIC_H], color="#334155", lw=0.45, ls=":", alpha=0.45, zorder=4)
        for (_, yl), (_, yr) in zip(y_left_ticks, y_right_ticks):
            if yl is not None and yr is not None:
                ax.plot([0, MOSAIC_W], [yl, yr], color="#334155", lw=0.45, ls=":", alpha=0.45, zorder=4)

        xt_pos = [pos for _, pos in x_bot_ticks if pos is not None]
        xt_lbl = [f"{val:.3f}\u00b0E" for val, pos in x_bot_ticks if pos is not None]
        ax.set_xticks(xt_pos)
        ax.set_xticklabels(xt_lbl, fontsize=7.15, color=C_INK)
        ax.tick_params(axis="x", length=2.6, width=0.65, pad=2.0)

        yt_pos = [pos for _, pos in y_left_ticks if pos is not None]
        yt_lbl = [f"{val:.3f}\u00b0N" for val, pos in y_left_ticks if pos is not None]
        ax.set_yticks(yt_pos)
        if is_left:
            ax.set_yticklabels(yt_lbl, fontsize=7.15, color=C_INK)
            ax.tick_params(axis="y", length=2.6, width=0.65, pad=2.0)
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=2.2, width=0.55)

        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor("#334155")
            sp.set_linewidth(0.70)

        fig.text(
            (ax_x0_mm + 0.5 * map_w_mm) / W_MM, 1.0 - (map_top_mm - 1.6) / H_MM,
            m_title, ha="center", va="bottom",
            fontsize=8.15, fontweight="bold", color=C_INK if is_left else C_BLUE,
        )

        # Distinct frame styles (Zoom A = solid yellow, Zoom B = dashed yellow): zero badges or cross-district leaders over buildings
        ax.add_patch(Rectangle((box_A[0], box_A[1]), box_A[2], box_A[3], fc="none", ec="#0F172A", lw=2.3, ls="-", zorder=10))
        ax.add_patch(Rectangle((box_A[0], box_A[1]), box_A[2], box_A[3], fc="none", ec="#FDE047", lw=1.25, ls="-", zorder=11))
        ax.add_patch(Rectangle((box_B[0], box_B[1]), box_B[2], box_B[3], fc="none", ec="#0F172A", lw=2.3, ls=(0, (3.0, 1.8)), zorder=10))
        ax.add_patch(Rectangle((box_B[0], box_B[1]), box_B[2], box_B[3], fc="none", ec="#FDE047", lw=1.25, ls=(0, (3.0, 1.8)), zorder=11))

        if is_left:
            draw_clean_north_arrow(ax, cx=420.0, y_bot=730.0, height=340.0, half_w=105.0)
            add_scale_bar(ax, MOSAIC_W, MOSAIC_H, 500.0 / abs(DX_M), "500 m", loc="bl", fontsize=7.15)

    # --- Zoom A & Zoom B rows inside Panel (a) ---
    bar_25m = 25.0 / abs(DX_M)
    tile_gap_mm = 2.00
    tile_mm = (BODY_W - 3 * tile_gap_mm) / 4.0  # 40.40 mm square
    row_gap_mm = 2.80
    zoom_top_mm = 74.10

    col_headers = ["Post-event", "Ground Truth", "Connected components", "PRISM-BDA"]
    zoom_specs = [
        dict(key="zoom_A", sid="bright_turkey_00000834", y0=150, x0=177, sz=256, lbl="Zoom A"),
        dict(key="zoom_B", sid="bright_turkey_00000818", y0=592, x0=87, sz=256, lbl="Zoom B"),
    ]
    zoom_audit = {}

    def leader_tag(ax: plt.Axes, txt: str, xy: tuple[float, float], xytext: tuple[float, float],
                   ha: str = "center", col: str = "white", lcol: str = "white",
                   stroke: list | None = None, linespacing: float = 1.18) -> plt.Annotation:
        ann = ax.annotate(
            txt, xy=xy, xytext=xytext, ha=ha, va="center", linespacing=linespacing,
            fontsize=7.15, fontweight="bold", color=col,
            arrowprops=dict(arrowstyle="-|>", color=lcol, lw=1.0, mutation_scale=7.0, shrinkA=2.0, shrinkB=2.0),
            zorder=16,
        )
        ann.set_path_effects(STROKE_DARK if stroke is None else stroke)
        if ann.arrow_patch is not None:
            ann.arrow_patch.set_path_effects([pe.Stroke(linewidth=2.1, foreground="#0F172A"), pe.Normal()])
        return ann

    for z_idx, zs in enumerate(zoom_specs):
        z = np.load(ANTAKYA_DIR / f"{zs['sid']}.npz")
        y0, x0, sz = zs["y0"], zs["x0"], zs["sz"]
        vm = z["valid_mask"].astype(bool)
        g2p, p2g, gt_f, pr_f = match_full_tile(z["gt_inst_map"], z["v2_04_inst_map"], vm)
        cc_f = (z["cc8_inst_map"] * vm).astype(np.int32)

        vm_c = vm[y0:y0 + sz, x0:x0 + sz]
        post_c = z["post_rgb"][y0:y0 + sz, x0:x0 + sz]
        gt_c = gt_f[y0:y0 + sz, x0:x0 + sz]
        cc_c = cc_f[y0:y0 + sz, x0:x0 + sz]
        pr_c = pr_f[y0:y0 + sz, x0:x0 + sz]

        xor_px = int(((cc_c > 0) ^ (pr_c > 0)).sum())
        assert xor_px == 0
        if zs["key"] == "zoom_A":
            assert int((z["cc8_inst_map"] == 14).sum()) == 12587
            for p_chk, g_chk, iou_exp in [(39, 62, 0.90), (38, 70, 0.75), (35, 63, 0.82), (31, 51, 0.90)]:
                assert p2g[p_chk] == g_chk and abs(g2p[g_chk][1] - iou_exp) < 0.01
            assert int(z["v2_04_inst_classes"][35 - 1]) == 2
            cc_hl = {14: (251, 191, 36), 21: (167, 139, 250)}
            zoom_audit["zoom_A"] = dict(
                tile_id=zs["sid"], y0=y0, x0=x0, size=sz, xor_px=xor_px,
                blob14_px=12587, split_ious={"P39->#62": round(g2p[62][1], 3), "P38->#70": round(g2p[70][1], 3),
                                             "P35->#63": round(g2p[63][1], 3), "P31->#51": round(g2p[51][1], 3)},
            )
        else:
            for g_chk, iou_exp, cls_exp in [(16, 0.85, 1), (17, 0.93, 1), (20, 0.92, 2)]:
                p_m, iou_v = g2p[g_chk]
                assert abs(iou_v - iou_exp) < 0.01
                assert int(z["v2_04_inst_classes"][p_m - 1]) == cls_exp
            cc_hl = {}
            zoom_audit["zoom_B"] = dict(
                tile_id=zs["sid"], y0=y0, x0=x0, size=sz, xor_px=xor_px,
                damaged_gts={
                    f"#{g}": dict(pred_id=g2p[g][0], iou=round(g2p[g][1], 3),
                                  pred_cls=int(z["v2_04_inst_classes"][g2p[g][0] - 1]),
                                  prob=round(float(z["v2_04_inst_prob"][g2p[g][0] - 1]), 3))
                    for g in [16, 17, 20]
                },
            )

        imgs_z = [
            apply_invalid_hatch(post_c, vm_c, period=6, width=2),
            render_instances_crop(post_c, gt_c, z["gt_inst_classes"], vm_c),
            render_cc8_crop(post_c, cc_c, vm_c, highlight_ids=cc_hl),
            render_instances_crop(post_c, pr_c, z["v2_04_inst_classes"], vm_c),
        ]

        row_top_mm = zoom_top_mm + z_idx * (tile_mm + row_gap_mm)
        row_bot_fig = 1.0 - (row_top_mm + tile_mm) / H_MM
        row_h_fig = tile_mm / H_MM
        row_yc_mm = row_top_mm + 0.5 * tile_mm

        # Clean horizontally centered 'Zoom A' / 'Zoom B' with matching frame swatch below in left rail
        fig.text(
            7.70 / W_MM, 1.0 - (row_yc_mm - 2.1) / H_MM, zs["lbl"],
            ha="center", va="center", fontsize=8.15, fontweight="bold", color=C_INK,
        )
        sw_w_mm, sw_h_mm = 5.4, 3.0
        sw_x_fig = (7.70 - 0.5 * sw_w_mm) / W_MM
        sw_y_fig = 1.0 - (row_yc_mm + 2.5 + 0.5 * sw_h_mm) / H_MM
        sw_ls = "-" if zs["key"] == "zoom_A" else (0, (2.6, 1.5))
        fig.add_artist(Rectangle((sw_x_fig, sw_y_fig), sw_w_mm / W_MM, sw_h_mm / H_MM,
                                 transform=fig.transFigure, fc="none", ec="#0F172A", lw=1.9, ls=sw_ls))
        fig.add_artist(Rectangle((sw_x_fig, sw_y_fig), sw_w_mm / W_MM, sw_h_mm / H_MM,
                                 transform=fig.transFigure, fc="none", ec="#FDE047", lw=0.95, ls=sw_ls))

        for ci in range(4):
            ax_x0_mm = X_L + ci * (tile_mm + tile_gap_mm)
            ax = fig.add_axes([ax_x0_mm / W_MM, row_bot_fig, tile_mm / W_MM, row_h_fig])
            ax.imshow(imgs_z[ci], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor(C_GRAY_DK)
                sp.set_linewidth(0.55)

            if z_idx == 0:
                fig.text(
                    (ax_x0_mm + 0.5 * tile_mm) / W_MM, 1.0 - (zoom_top_mm - 1.8) / H_MM,
                    col_headers[ci], ha="center", va="bottom",
                    fontsize=8.15, fontweight="bold", color=C_BLUE if ci == 3 else C_INK,
                )

            if ci == 0:
                add_scale_bar(ax, sz, sz, bar_25m, "25 m", loc="br", fontsize=7.15)

            if zs["key"] == "zoom_A":
                if ci == 2:
                    # Keep text at verified 0-px pocket and draw standalone unobstructed arrow pointing to CC #14
                    t_mb = ax.text(
                        105.0, 142.5, "Merged\nblock", ha="left", va="center",
                        linespacing=1.08, fontsize=7.15, fontweight="bold", color="#FEF08A", zorder=16,
                    )
                    t_mb.set_path_effects(STROKE_DARK_TIGHT)
                    a_mb = ax.annotate(
                        "", xy=(85.0, 140.0), xytext=(95.0, 152.0),
                        arrowprops=dict(arrowstyle="-|>", color="#FEF08A", lw=1.0, mutation_scale=7.0, shrinkA=0.0, shrinkB=0.0),
                        zorder=16,
                    )
                    if a_mb.arrow_patch is not None:
                        a_mb.arrow_patch.set_path_effects([pe.Stroke(linewidth=2.1, foreground="#0F172A"), pe.Normal()])
                elif ci == 3:
                    leader_tag(ax, "4 split\nroofs", xy=(79.5, 136.5), xytext=(53.0, 173.0),
                               ha="center", col="white", lcol="white")
                    leader_tag(ax, "Residual\nmerge", xy=(196.0, 132.0), xytext=(111.0, 140.0),
                               ha="left", col="#FEF08A", lcol="#FEF08A",
                               stroke=STROKE_DARK_TIGHT, linespacing=1.08)
            else:
                if ci == 3:
                    leader_tag(ax, "Missed\n(p = 0.12)", xy=(70.0, 91.0), xytext=(3.0, 114.0),
                               ha="left", col="#FEF08A", lcol="#FEF08A")
                    leader_tag(ax, "Missed\n(p = 0.07)", xy=(94.0, 146.0), xytext=(3.0, 158.0),
                               ha="left", col="#FEF08A", lcol="#FEF08A")
                    leader_tag(ax, "Detected\n(p = 0.73)", xy=(120.5, 212.8), xytext=(3.0, 214.0),
                               ha="left", col="white", lcol="white")

    # =========================================================================
    # PANEL (b): District-Scale Counts
    # =========================================================================
    d_title_y_mm = 161.30
    fig.text(
        X_TITLE / W_MM, 1.0 - d_title_y_mm / H_MM,
        "(b) District-scale counts",
        fontsize=9.15, fontweight="bold", color=C_INK, ha="left", va="top",
    )

    d_top_mm = 166.30
    d_h_mm = 16.60
    d_bot_fig = 1.0 - (d_top_mm + d_h_mm) / H_MM
    d_h_fig = d_h_mm / H_MM

    left_map_right_mm = X_L + map_w_mm  # 96.60 mm
    ax_d1 = fig.add_axes([32.3 / W_MM, d_bot_fig, (left_map_right_mm - 32.3) / W_MM, d_h_fig])
    ax_d2 = fig.add_axes([121.8 / W_MM, d_bot_fig, (X_R - 121.8) / W_MM, d_h_fig])

    lbls_1 = ["Ground Truth", "PRISM-BDA", "Connected\ncomponents"]
    vals_1 = [stats["gt_total"], stats["prism_total"], stats["cc8_total"]]
    cols_1 = [C_SLATE_BAR, C_BLUE, C_BASE_GRAY]
    edges_1 = ["none", "none", "#64748B"]
    y1 = np.arange(3)
    ax_d1.grid(axis="x", color=C_GRID, ls=":", lw=0.65, zorder=0)
    for yi, v, fc, ec in zip(y1, vals_1, cols_1, edges_1):
        ax_d1.barh(yi, v, height=0.56, color=fc, edgecolor=ec, lw=0.65 if ec != "none" else 0.0, zorder=3)
        ax_d1.text(v + 30, yi, f"{v:,}", va="center", ha="left", fontsize=7.15, fontweight="bold", color=C_INK)
    ax_d1.set_yticks(y1)
    ax_d1.set_yticklabels(lbls_1, fontsize=7.15, color=C_INK, linespacing=1.36)
    ax_d1.set_ylim(2.65, -0.55)
    ax_d1.set_xlim(0, 1740)
    ax_d1.set_xticks([0, 500, 1000, 1500])
    ax_d1.set_xlabel("Instances / Components", fontsize=8.15, labelpad=2.5)
    ax_d1.spines["top"].set_visible(False)
    ax_d1.spines["right"].set_visible(False)

    lbls_2 = ["Ground Truth", "PRISM-BDA\n(predicted)"]
    vals_2 = [stats["gt_damaged"], stats["prism_pred_damaged"]]
    cols_2 = [C_ORANGE, C_AMBER]
    y2 = np.arange(2)
    ax_d2.grid(axis="x", color=C_GRID, ls=":", lw=0.65, zorder=0)
    ax_d2.barh(y2, vals_2, height=0.50, color=cols_2, edgecolor="none", zorder=3)
    for yi, v, pct in zip(y2, vals_2, [100.0 * stats["gt_damaged"] / stats["gt_total"],
                                       100.0 * stats["prism_pred_damaged"] / stats["prism_total"]]):
        ax_d2.text(v + 5.0, yi, f"{v:,} ({pct:.1f}%)", va="center", ha="left", fontsize=7.15, fontweight="bold", color=C_INK)
    ax_d2.set_yticks(y2)
    ax_d2.set_yticklabels(lbls_2, fontsize=7.15, color=C_INK, linespacing=1.36)
    ax_d2.set_ylim(1.62, -0.55)
    ax_d2.set_xlim(0, 260)
    ax_d2.set_xticks([0, 50, 100, 150, 200])
    ax_d2.set_xlabel("Damaged / Predicted-Damaged Count", fontsize=8.15, labelpad=2.5)
    ax_d2.spines["top"].set_visible(False)
    ax_d2.spines["right"].set_visible(False)

    dmg_proxy = Patch(fc=C_ORANGE, ec="#000000", label="Damaged building")
    cc_proxy = Patch(fc="#FBBF24", ec="#0F172A", label="Connected components (by ID)")
    zoom_a_proxy = Patch(fc="none", ec="#FDE047", label="Zoom A")
    zoom_b_proxy = Patch(fc="none", ec="#FDE047", label="Zoom B")
    handles = [
        Patch(fc=C_TEAL, ec="none", label="Intact building"),
        dmg_proxy,
        Patch(fc=C_INVALID_BG, ec=C_INVALID_FG, hatch="///", lw=0.6, label="Invalid / masked"),
        cc_proxy,
        zoom_a_proxy,
        zoom_b_proxy,
    ]
    fig.legend(
        handles=handles,
        handler_map={
            dmg_proxy: DamagedSwatchHandler(),
            cc_proxy: MultiColorSwatchHandler(),
            zoom_a_proxy: ZoomBoxHandler(dashed=False),
            zoom_b_proxy: ZoomBoxHandler(dashed=True),
        },
        loc="lower center", bbox_to_anchor=((X_L + X_R) / (2.0 * W_MM), 0.008),
        ncol=6, frameon=False, borderaxespad=0.0, fontsize=7.15,
        handlelength=1.15, handletextpad=0.34, columnspacing=0.72,
    )

    pdf_out = OUT_DIR / "Fig9_antakya_district_mapping.pdf"
    png_stem = OUT_DIR / "Fig9_antakya_district_mapping"
    fig.savefig(pdf_out, dpi=300, facecolor="white")
    plt.close(fig)
    subprocess.run(["pdftoppm", "-png", "-r", "300", "-singlefile", str(pdf_out), str(png_stem)], check=True)
    print(f"[SAVED] {pdf_out} & {png_stem}.png (designed {W_MM}x{H_MM} mm)")

    return dict(
        grid_sids=[sid for row in GRID_SIDS for sid in row],
        crs="EPSG:32637",
        affine=dict(W=W_UTM, N=N_UTM, dx=DX_M, dy=DY_M),
        corners_wgs84={k: [round(v[0], 6), round(v[1], 6)] for k, v in corners.items()},
        max_corner_err_deg=round(max_err_deg, 8),
        counts=stats,
        zooms=zoom_audit,
    )


if __name__ == "__main__":
    make_fig9()

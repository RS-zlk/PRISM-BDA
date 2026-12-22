"""Final Fig 10 (fig:errors): Dataset-Level Error Decomposition & Representative Error Cases (v2 final).

Final manuscript output:
  paper/figures/Fig10_corpus_error_decomposition.{pdf,png}

Strict print & scientific standards:
- Exact 185.0 x 196.0 mm physical canvas; NO bbox_inches="tight"; strict Swiss-grid rulers [21.4, 182.6] mm.
- Arial/Helvetica; strict 4-tier typography [7.15, 7.60, 8.15, 9.15] pt; pdf.fonttype = 42; PNG rendered at 300 dpi via pdftoppm.
- Panel (a) ('(a) Dataset-level error decomposition'):
    Two equal-width 0-100% stacked horizontal bars (truncated bottom spines, centered x-labels, clean right
    summary columns 'Total' / 'Missed / total', zero '0-ov' / 'dmg' jargon, zero PDF text overlaps).
- Panel (b) ('(b) Representative error cases'):
    Unified 3x4 equal-gap grid across BRIGHT-Opt, Nurdagi, and Noto with horizontally centered left-rail domain
    labels, zero per-tile micro-stat clutter, sharp rectangular Pre-event/Post-event diagonal badges and
    '4 overlapping false alarms' callout, and local crop scale bars omitted uniformly across Figs. 7, 8, and 10b.
- Clean two-row bottom legend ('>50% background' / '<=50% background', zero 'bg FP' jargon).
- Preserves 100% of underlying corpus and per-crop data assertions verbatim.
"""

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Patch, Polygon, Rectangle
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from scipy.ndimage import binary_erosion
from scipy.optimize import linear_sum_assignment

PROJECT = Path(__file__).resolve().parents[2]
Q_DIR = PROJECT / "paper/assets/qualitative_cases"
G_DIR = PROJECT / "paper/assets/stage_b/gpu_outputs"
BREAKDOWN_JSON = G_DIR / "corpus_error_breakdown_v2_04_s42.json"
SPLITS_CSV = PROJECT / "docs/background/raw_results/splits/bright_turkey_spatial_splits.csv"
OUT_DIR = PROJECT / "paper/figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Exact 185.0 x 200.0 mm physical canvas (accommodates exterior Pre/Post labels with >=2.5 mm margins; tiles 100% preserved)
W_MM, H_MM = 185.0, 200.0
FIG_W, FIG_H = W_MM / 25.4, H_MM / 25.4

C_TEAL = "#1E847F"
C_ORANGE = "#D55E00"
C_BG_FP = "#7B3294"
C_OV_FP = "#56B4E9"
C_UNLOC_D = "#94A3B8"
C_FN_INT = "#67E8F9"
C_FN_DMG = "#C51B7D"
C_FP_DMG = "#E05A47"
C_TP_MUTE = "#CBD5E1"
C_INK = "#1E293B"
C_GRAY_DK = "#475569"
C_GRAY_LT = "#CBD5E1"
C_GRID = "#E2E8F0"

STROKE_DARK = [pe.withStroke(linewidth=1.9, foreground="#0F172A")]

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica"],
    "mathtext.fontset": "stixsans",
    "font.size": 7.15,
    "axes.titlesize": 8.15,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.15,
    "xtick.labelsize": 7.15,
    "ytick.labelsize": 7.15,
    "legend.fontsize": 7.15,
    "axes.linewidth": 0.72,
    "axes.edgecolor": "#334155",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def percentile_stretch(rgb: np.ndarray, p_lo: float = 2.0, p_hi: float = 98.0) -> np.ndarray:
    out = np.empty_like(rgb, dtype=np.uint8)
    for ch in range(3):
        lo, hi = np.percentile(rgb[:, :, ch], [p_lo, p_hi])
        out[:, :, ch] = np.clip(
            (rgb[:, :, ch].astype(np.float32) - lo) / max(1.0, hi - lo) * 255.0, 0, 255
        ).astype(np.uint8)
    return out


class DamagedSwatchHandler(HandlerBase):
    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        bg = Rectangle((xdescent, ydescent), width, height, fc=C_ORANGE, ec="none", transform=trans)
        ht = Rectangle((xdescent, ydescent), width, height, fc="none", ec="#FFF8E0", hatch="\\\\\\\\", lw=0.0, transform=trans)
        bd = Rectangle((xdescent, ydescent), width, height, fc="none", ec="#000000", lw=1.35, transform=trans)
        return [bg, ht, bd]


def paint_damaged_mask(vis: np.ndarray, m: np.ndarray, alpha: float = 0.58) -> None:
    h, w = m.shape
    yy, xx = np.mgrid[0:h, 0:w]
    is_hi = h >= 320
    blk_end = 4 if is_hi else 3
    h_step = 8 if is_hi else 6
    h_w = 2 if is_hi else 1
    stripe_grid = ((xx - yy) % h_step) < h_w
    vis[m] = (1.0 - alpha) * vis[m] + alpha * np.array([213, 94, 0], dtype=np.float32)
    er1 = binary_erosion(m, iterations=1)
    er_blk = binary_erosion(m, iterations=blk_end)
    hatch_m = er_blk & stripe_grid
    vis[hatch_m] = 0.22 * vis[hatch_m] + 0.78 * np.array([255, 248, 224], dtype=np.float32)
    vis[m & (~er1)] = np.array([255, 250, 235], dtype=np.float32)
    vis[er1 & (~er_blk)] = np.array([0, 0, 0], dtype=np.float32)


def paint_mask(vis: np.ndarray, m: np.ndarray, fill_rgb, edge_rgb, alpha: float, ew: int = 1) -> None:
    if alpha > 0:
        vis[m] = (1.0 - alpha) * vis[m] + alpha * np.array(fill_rgb, dtype=np.float32)
    if ew > 0:
        b = m & (~binary_erosion(m, iterations=ew))
        vis[b] = np.array(edge_rgb, dtype=np.float32)


def draw_left_arrow(
    ax: plt.Axes,
    tip_x: float = 305.0,
    tail_x: float = 332.5,
    cy: float = 325.0,
    head_len: float = 12.8,
    head_half_h: float = 6.8,
    shaft_half_h: float = 3.0,
    color: str = "#FFFFFF",
    outline_color: str = "#0F172A",
    outline_lw: float = 1.20,
) -> None:
    """Draw an enlarged (~1.35x) pure-white left-pointing arrow with fine dark outline inside the clear street pocket."""
    hx = tip_x + head_len
    verts = [
        (tip_x, cy),
        (hx, cy - head_half_h),
        (hx, cy - shaft_half_h),
        (tail_x, cy - shaft_half_h),
        (tail_x, cy + shaft_half_h),
        (hx, cy + shaft_half_h),
        (hx, cy + head_half_h),
    ]
    ax.add_patch(Polygon(
        verts, closed=True, facecolor=outline_color, edgecolor=outline_color,
        linewidth=outline_lw, joinstyle="round", zorder=12,
    ))
    ax.add_patch(Polygon(
        verts, closed=True, facecolor=color, edgecolor="none",
        joinstyle="round", zorder=13,
    ))


def add_scale_bar(ax: plt.Axes, sz: int, bar_px: float, label_txt: str, loc: str = "br") -> None:
    pad = max(8, int(round(sz * 0.045)))
    if loc == "br":
        x1 = sz - pad
        x0 = x1 - bar_px
    elif loc == "bc_left":
        x0 = sz * 0.16
        x1 = x0 + bar_px
    else:
        x0 = pad
        x1 = x0 + bar_px
    y = sz - pad - 2
    ax.plot([x0, x1], [y, y], color="white", lw=2.6, solid_capstyle="butt", zorder=15)
    ax.plot([x0, x1], [y, y], color="#0F172A", lw=1.2, solid_capstyle="butt", zorder=16)
    ax.text(
        0.5 * (x0 + x1), y - max(5, sz * 0.025), label_txt, ha="center", va="bottom",
        fontsize=7.15, fontweight="bold", color="white",
        path_effects=STROKE_DARK, zorder=17,
    )


def make_diagonal_split(pre: np.ndarray, post: np.ndarray) -> np.ndarray:
    h, w = pre.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    out = post.copy()
    out[(xx + yy) < h] = pre[(xx + yy) < h]
    return out


def decompose_full_inherited(
    gt_full: np.ndarray, gt_cls: np.ndarray, pr_full: np.ndarray, pr_cls: np.ndarray,
    valid_mask: np.ndarray, y0: int, x0: int, sz: int
) -> dict:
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

    gt_c = gt_f[y0:y0 + sz, x0:x0 + sz]
    pr_c = pr_f[y0:y0 + sz, x0:x0 + sz]
    g_vis = [int(i) for i in np.unique(gt_c) if i > 0 and (gt_c == i).sum() >= 16]
    p_vis = [int(i) for i in np.unique(pr_c) if i > 0 and (pr_c == i).sum() >= 16]

    matched_p_vis = [p for p in p_vis if p in p2g]
    unmat_p_vis = [p for p in p_vis if p not in p2g]
    fp_loc_bg = [p for p in unmat_p_vis if (gt_f[pr_f == p] == 0).mean() > 0.5]
    fp_loc_ov = [p for p in unmat_p_vis if p not in fp_loc_bg]
    fp_loc_zero = [p for p in unmat_p_vis if (gt_f[pr_f == p] == 0).all()]

    fn_int = [g for g in g_vis if g not in g2p and int(gt_cls[g - 1]) != 2]
    fn_dmg_unloc = [g for g in g_vis if g not in g2p and int(gt_cls[g - 1]) == 2]

    tp_dmg_p = [p for p in matched_p_vis if int(gt_cls[p2g[p] - 1]) == 2 and int(pr_cls[p - 1]) == 2]
    tp_int_p = [p for p in matched_p_vis if int(gt_cls[p2g[p] - 1]) != 2 and int(pr_cls[p - 1]) != 2]
    fn_dmg_loc_g = [g for g in g_vis if g in g2p and int(gt_cls[g - 1]) == 2 and int(pr_cls[g2p[g][0] - 1]) != 2]
    fp_dmg_mat_p = [p for p in matched_p_vis if int(gt_cls[p2g[p] - 1]) != 2 and int(pr_cls[p - 1]) == 2]
    fp_dmg_unmat_p = [p for p in unmat_p_vis if int(pr_cls[p - 1]) == 2]

    return dict(
        gt_f=gt_f, pr_f=pr_f, gt_c=gt_c, pr_c=pr_c, g_vis=g_vis, p_vis=p_vis,
        matched_p_vis=matched_p_vis,
        fp_loc_bg=fp_loc_bg, fp_loc_ov=fp_loc_ov, fp_loc_zero=fp_loc_zero,
        fn_int=fn_int, fn_dmg_unloc=fn_dmg_unloc,
        tp_dmg_p=tp_dmg_p, tp_int_p=tp_int_p, fn_dmg_loc_g=fn_dmg_loc_g,
        fp_dmg_mat_p=fp_dmg_mat_p, fp_dmg_unmat_p=fp_dmg_unmat_p,
    )


def make_fig10() -> dict:
    eb = json.loads(BREAKDOWN_JSON.read_text())

    ds_expected = [
        ("BRIGHT_Turkey", "BRIGHT-Opt", 193, 3885, 1563, 2322, 1226, 498, 190, 308, 829),
        ("Turkey_Nurdagi", "Nurdagi", 114, 4127, 3405, 722, 2019, 511, 396, 115, 686),
        ("Japan_Noto", "Noto", 100, 4742, 2548, 2194, 1687, 411, 218, 193, 429),
    ]

    corpus_stats = []
    for key, short, n_tiles, fpl, fpl_bg, fpl_ov, fpl_z, fnd, fnd_u, fnd_m, n_dmg in ds_expected:
        bd = eb[key]["breakdown"]
        assert int(eb[key]["n_tiles"]) == n_tiles
        assert bd["fp_l"] == fpl and bd["fp_l_bg_gt50"] == fpl_bg and bd["fp_l_bg_le50"] == fpl_ov
        assert bd["fp_l_bg_gt50"] + bd["fp_l_bg_le50"] == bd["fp_l"]
        assert bd["fp_l_zero_overlap"] == fpl_z
        assert bd["fn_d"] == fnd and bd["fn_d_unlocalized"] == fnd_u and bd["fn_d_localized_miscls"] == fnd_m
        assert bd["fn_d_unlocalized"] + bd["fn_d_localized_miscls"] == bd["fn_d"]
        assert bd["n_gt_damaged"] == n_dmg
        corpus_stats.append(dict(
            domain=key, short=short, n_tiles=n_tiles,
            fp_l=fpl, fp_l_bg=fpl_bg, fp_l_ov=fpl_ov, fp_l_zero=fpl_z,
            fp_l_bg_pct=100.0 * fpl_bg / fpl, fp_l_ov_pct=100.0 * fpl_ov / fpl,
            fn_d=fnd, fn_d_unloc=fnd_u, fn_d_miscls=fnd_m, n_dmg=n_dmg,
            fn_d_unloc_pct=100.0 * fnd_u / fnd, fn_d_miscls_pct=100.0 * fnd_m / fnd,
        ))

    print("[Fig10a] Corpus mutually exclusive breakdown assertions PASSED:")
    for s in corpus_stats:
        print(f"  {s['short']}: FP-L={s['fp_l']} ({s['fp_l_bg']} bg {s['fp_l_bg_pct']:.1f}% / {s['fp_l_ov']} ov {s['fp_l_ov_pct']:.1f}%, zero={s['fp_l_zero']}) | "
              f"FN-D={s['fn_d']} ({s['fn_d_unloc']} unloc {s['fn_d_unloc_pct']:.1f}% / {s['fn_d_miscls']} miscls {s['fn_d_miscls_pct']:.1f}%, N_dmg={s['n_dmg']})")

    split_rows = {r["sample_id"]: r for r in csv.DictReader(open(SPLITS_CSV))}
    gsd_777 = float(split_rows["bright_turkey_00000777"]["pixel_size_m"])
    assert 60 + 384 <= 474

    rows_cfg = [
        dict(
            domain="BRIGHT-Opt",
            tile_id="bright_turkey_00000777",
            npz="BRIGHT_Turkey_case1_bright_turkey_00000777.npz",
            y0=220, x0=60, sz=384, bar_px=25.0 / gsd_777, bar_lbl="25 m",
            diag_split=False, stretch=False,
            expected=dict(gt_n=17, gt_dmg=2, fpl=0, bg=0, ov=0, zero=0, fn_int=2, fn_d_u=0, tp_d=0, fn_d_l=2, fp_d=0),
        ),
        dict(
            domain="Nurdagi",
            tile_id="nurdagi_00000063",
            npz="Turkey_Nurdagi_case2_nurdagi_00000063.npz",
            y0=280, x0=260, sz=384, bar_px=25.0 / 0.30517578125, bar_lbl="25 m",
            diag_split=True, stretch=False,
            expected=dict(gt_n=36, gt_dmg=1, fpl=60, bg=44, ov=16, zero=17, fn_int=16, fn_d_u=0, tp_d=1, fn_d_l=0, fp_d=5),
        ),
        dict(
            domain="Noto",
            tile_id="noto_00001232",
            npz="Japan_Noto_case1_noto_00001232.npz",
            y0=380, x0=480, sz=256, bar_px=None, bar_lbl=None,
            diag_split=False, stretch=True,
            expected=dict(gt_n=54, gt_dmg=19, fpl=18, bg=9, ov=9, zero=5, fn_int=16, fn_d_u=6, tp_d=0, fn_d_l=13, fp_d=0),
        ),
    ]

    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="white")

    # =========================================================================
    # GLOBAL SWISS-GRID RULERS (exact mm; matches Fig. 7 v4 left rail X_L=21.4)
    # =========================================================================
    X_TITLE = 2.40
    X_L = 21.40
    X_R = 182.60
    BODY_W = X_R - X_L  # 161.20 mm

    # =========================================================================
    # PANEL (a): Dataset-Level Error Decomposition (Two Identical-Width 0-100% Charts)
    # =========================================================================
    fig.text(
        X_TITLE / W_MM, 1.0 - 3.1 / H_MM,
        "(a) Dataset-level error decomposition",
        fontsize=9.15, fontweight="bold", color=C_INK, ha="left", va="top",
    )

    ys = np.arange(len(corpus_stats))
    bh = 0.56
    bar_zone_mm = 61.00  # Exact 0-100% bar width for BOTH left and right charts

    a_top_mm = 17.00
    a_h_mm = 20.60
    a_bot_fig = 1.0 - (a_top_mm + a_h_mm) / H_MM
    a_h_fig = a_h_mm / H_MM

    # (a1) Left chart: 0-100% spans [21.40 .. 82.40] mm; count column sits in [84.0 .. 94.0] mm
    a1_w_mm = 73.20
    a1_xlim = 100.0 * (a1_w_mm / bar_zone_mm)  # 120.0
    ax_a1 = fig.add_axes([X_L / W_MM, a_bot_fig, a1_w_mm / W_MM, a_h_fig])
    ax_a1.grid(axis="x", color=C_GRID, ls=":", lw=0.65, zorder=0)
    bg_p = [s["fp_l_bg_pct"] for s in corpus_stats]
    ov_p = [s["fp_l_ov_pct"] for s in corpus_stats]

    ax_a1.barh(ys, bg_p, height=bh, color=C_BG_FP, edgecolor="white", lw=1.0, label=">50% background", zorder=3)
    ax_a1.barh(ys, ov_p, left=bg_p, height=bh, color=C_OV_FP, edgecolor="white", lw=1.0, label="\u226450% background", zorder=3)

    for i, s in enumerate(corpus_stats):
        ax_a1.text(s["fp_l_bg_pct"] * 0.5, i, f"{s['fp_l_bg_pct']:.1f}%", va="center", ha="center",
                   fontsize=7.15, fontweight="bold", color="white", zorder=5)
        ax_a1.text(s["fp_l_bg_pct"] + s["fp_l_ov_pct"] * 0.5, i, f"{s['fp_l_ov_pct']:.1f}%", va="center", ha="center",
                   fontsize=7.15, fontweight="bold", color="#0F172A", zorder=5)
        ax_a1.text(103.5, i, f"{s['fp_l']:,}", va="center", ha="left",
                   fontsize=7.15, fontweight="bold", color=C_INK, zorder=5)

    # Clean column header for right-side totals
    ax_a1.text(103.5, -0.78, "Total", va="bottom", ha="left", fontsize=7.15, fontweight="bold", color=C_GRAY_DK)

    ax_a1.set_yticks(ys)
    ax_a1.set_yticklabels([s["short"] for s in corpus_stats], fontsize=7.60, fontweight="bold", color=C_INK)
    ax_a1.set_ylim(2.55, -0.58)
    ax_a1.set_xlim(0, a1_xlim)
    ax_a1.set_xticks([0, 25, 50, 75, 100])
    ax_a1.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=7.15)
    ax_a1.spines["bottom"].set_bounds(0, 100)
    ax_a1.axvline(100.0, color=C_GRAY_LT, ls="--", lw=0.7, zorder=2)
    ax_a1.set_xlabel("Share of localization false positives (%)", fontsize=8.15, labelpad=3.0)
    ax_a1.xaxis.set_label_coords(50.0 / a1_xlim, -0.27)

    # Clean single-line title + compact horizontal legend directly above bars
    fig.text(X_L / W_MM, 1.0 - 8.9 / H_MM, "Localization False Positives",
             fontsize=8.15, fontweight="bold", color=C_INK, ha="left", va="top")
    ax_a1.legend(
        loc="lower left", bbox_to_anchor=(-0.015, 1.03), ncol=2, frameon=False,
        borderaxespad=0.0, fontsize=7.15, handlelength=1.05, handletextpad=0.36, columnspacing=0.80,
    )

    # (a2) Right chart: 0-100% spans [102.00 .. 163.00] mm; count column sits in [165.0 .. 181.2] mm
    a2_x0_mm = 102.00
    a2_w_mm = X_R - a2_x0_mm  # 80.60 mm
    a2_xlim = 100.0 * (a2_w_mm / bar_zone_mm)  # 132.13
    ax_a2 = fig.add_axes([a2_x0_mm / W_MM, a_bot_fig, a2_w_mm / W_MM, a_h_fig])
    ax_a2.grid(axis="x", color=C_GRID, ls=":", lw=0.65, zorder=0)
    un_p = [s["fn_d_unloc_pct"] for s in corpus_stats]
    mi_p = [s["fn_d_miscls_pct"] for s in corpus_stats]

    ax_a2.barh(ys, un_p, height=bh, color=C_UNLOC_D, edgecolor="white", lw=1.0, label="Unlocalized", zorder=3)
    ax_a2.barh(ys, mi_p, left=un_p, height=bh, color=C_FN_DMG, edgecolor="white", lw=1.0, label="Misclassified", zorder=3)

    for i, s in enumerate(corpus_stats):
        ax_a2.text(s["fn_d_unloc_pct"] * 0.5, i, f"{s['fn_d_unloc_pct']:.1f}%", va="center", ha="center",
                   fontsize=7.15, fontweight="bold", color=C_INK, zorder=5)
        ax_a2.text(s["fn_d_unloc_pct"] + s["fn_d_miscls_pct"] * 0.5, i, f"{s['fn_d_miscls_pct']:.1f}%", va="center", ha="center",
                   fontsize=7.15, fontweight="bold", color="white", zorder=5)
        ax_a2.text(103.5, i, f"{s['fn_d']:,} / {s['n_dmg']}", va="center", ha="left",
                   fontsize=7.15, fontweight="bold", color=C_INK, zorder=5)

    ax_a2.text(103.5, -0.78, "Missed / total", va="bottom", ha="left", fontsize=7.15, fontweight="bold", color=C_GRAY_DK)

    ax_a2.set_yticks(ys)
    ax_a2.set_yticklabels([])
    ax_a2.set_ylim(2.55, -0.58)
    ax_a2.set_xlim(0, a2_xlim)
    ax_a2.set_xticks([0, 25, 50, 75, 100])
    ax_a2.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=7.15)
    ax_a2.spines["bottom"].set_bounds(0, 100)
    ax_a2.axvline(100.0, color=C_GRAY_LT, ls="--", lw=0.7, zorder=2)
    ax_a2.set_xlabel("Share of missed damaged buildings (%)", fontsize=8.15, labelpad=3.0)
    ax_a2.xaxis.set_label_coords(50.0 / a2_xlim, -0.27)

    fig.text(a2_x0_mm / W_MM, 1.0 - 8.9 / H_MM, "Missed Damaged Buildings",
             fontsize=8.15, fontweight="bold", color=C_INK, ha="left", va="top")
    ax_a2.legend(
        loc="lower left", bbox_to_anchor=(-0.015, 1.03), ncol=2, frameon=False,
        borderaxespad=0.0, fontsize=7.15, handlelength=1.05, handletextpad=0.36, columnspacing=0.80,
    )

    # =========================================================================
    # PANEL (b): Representative Error Cases (Unified 3x4 Grid, Equal Gaps)
    # =========================================================================
    b_title_y_mm = 49.60
    fig.text(
        X_TITLE / W_MM, 1.0 - b_title_y_mm / H_MM,
        "(b) Representative error cases",
        fontsize=9.15, fontweight="bold", color=C_INK, ha="left", va="top",
    )

    col_gap_mm = 2.00
    tile_mm = (BODY_W - 3 * col_gap_mm) / 4.0  # 38.80 mm square
    row_gap_mm = 4.60
    grid_top_mm = 59.80
    lbl_xc_mm = 10.60  # Exact same horizontal center as Fig. 7 v4

    col_headers = ["Optical", "Ground Truth", "Localization Errors", "Damage Errors"]

    crop_audit = []
    for r_idx, rc in enumerate(rows_cfg):
        zq = np.load(Q_DIR / rc["npz"])
        zv = np.load(G_DIR / "tiles" / f"{rc['tile_id']}.npz")

        y0, x0, sz = rc["y0"], rc["x0"], rc["sz"]
        pre_raw = zq["pre_rgb"][y0:y0 + sz, x0:x0 + sz]
        post_raw = zq["post_rgb"][y0:y0 + sz, x0:x0 + sz]
        if rc["stretch"]:
            pre = percentile_stretch(pre_raw, 2.0, 98.0)
            post = percentile_stretch(post_raw, 2.0, 98.0)
        else:
            pre, post = pre_raw.copy(), post_raw.copy()

        col1_img = make_diagonal_split(pre, post) if rc["diag_split"] else post.copy()

        gc = zq["gt_inst_classes"]
        pc = zv["v2_04_inst_classes"]
        st = decompose_full_inherited(
            zq["gt_inst_map"], gc, zv["v2_04_inst_map"], pc, zq["valid_mask"], y0, x0, sz
        )

        n_fpl = len(st["fp_loc_bg"]) + len(st["fp_loc_ov"])
        n_fpd = len(st["fp_dmg_mat_p"]) + len(st["fp_dmg_unmat_p"])
        n_gt_dmg = sum(1 for g in st["g_vis"] if int(gc[g - 1]) == 2)
        exp = rc["expected"]
        assert len(st["g_vis"]) == exp["gt_n"] and n_gt_dmg == exp["gt_dmg"]
        assert n_fpl == exp["fpl"] and len(st["fp_loc_bg"]) == exp["bg"] and len(st["fp_loc_ov"]) == exp["ov"]
        assert len(st["fp_loc_zero"]) == exp["zero"]
        assert len(st["fn_int"]) == exp["fn_int"] and len(st["fn_dmg_unloc"]) == exp["fn_d_u"]
        assert len(st["tp_dmg_p"]) == exp["tp_d"] and len(st["fn_dmg_loc_g"]) == exp["fn_d_l"]
        assert n_fpd == exp["fp_d"]
        gt61_preds = None
        if r_idx == 1:
            gt61_preds = sorted(int(p) for p in np.unique(st["pr_f"][st["gt_f"] == 61]) if p > 0)
            assert gt61_preds == [100, 125, 128, 129]

        print(f"[Fig10b {rc['domain']}] {rc['tile_id']}: GT={len(st['g_vis'])}({n_gt_dmg} dmg) | "
              f"FP-L={n_fpl} ({len(st['fp_loc_bg'])} bg/{len(st['fp_loc_ov'])} ov, zero={len(st['fp_loc_zero'])}) | "
              f"FN-int={len(st['fn_int'])} | FN-D(u)={len(st['fn_dmg_unloc'])} | "
              f"TP-D={len(st['tp_dmg_p'])} | FN-D(l)={len(st['fn_dmg_loc_g'])} | FP-D={n_fpd} [ASSERT OK]")

        gt_m, pr_m = st["gt_c"], st["pr_c"]

        vis_gt = post.astype(np.float32) * 0.85
        for g in st["g_vis"]:
            is_d = int(gc[g - 1]) == 2
            if is_d:
                paint_damaged_mask(vis_gt, gt_m == g, alpha=0.58)
            else:
                paint_mask(vis_gt, gt_m == g, [30, 132, 127], [224, 247, 245], 0.28, ew=1)

        vis_loc = post.astype(np.float32) * 0.80
        for p in st["matched_p_vis"]:
            paint_mask(vis_loc, pr_m == p, [203, 213, 225], [226, 232, 240], 0.16, ew=1)
        for p in st["fp_loc_bg"]:
            paint_mask(vis_loc, pr_m == p, [123, 50, 148], [233, 213, 255], 0.44, ew=1)
        for p in st["fp_loc_ov"]:
            paint_mask(vis_loc, pr_m == p, [86, 180, 233], [224, 242, 254], 0.52, ew=1)
        for g in st["fn_dmg_unloc"]:
            paint_mask(vis_loc, gt_m == g, [197, 27, 125], [255, 228, 240], 0.58, ew=2)

        vis_dmg = post.astype(np.float32) * 0.80
        for p in st["tp_int_p"]:
            paint_mask(vis_dmg, pr_m == p, [203, 213, 225], [226, 232, 240], 0.14, ew=1)
        for p in st["tp_dmg_p"]:
            paint_damaged_mask(vis_dmg, pr_m == p, alpha=0.62)
        for g in st["fn_dmg_loc_g"]:
            paint_mask(vis_dmg, gt_m == g, [197, 27, 125], [255, 228, 240], 0.64, ew=2)
        for p in st["fp_dmg_mat_p"]:
            paint_mask(vis_dmg, pr_m == p, [224, 90, 71], [254, 226, 226], 0.62, ew=2)
        for p in st["fp_dmg_unmat_p"]:
            paint_mask(vis_dmg, pr_m == p, [224, 90, 71], [255, 255, 255], 0.52, ew=2)

        imgs = [
            col1_img,
            np.clip(vis_gt, 0, 255).astype(np.uint8),
            np.clip(vis_loc, 0, 255).astype(np.uint8),
            np.clip(vis_dmg, 0, 255).astype(np.uint8),
        ]

        row_top_mm = grid_top_mm + r_idx * (tile_mm + row_gap_mm)
        row_bot_fig = 1.0 - (row_top_mm + tile_mm) / H_MM
        row_h_fig = tile_mm / H_MM
        row_yc_mm = row_top_mm + 0.5 * tile_mm

        # Clean horizontally centered domain name only (matches Fig. 7 v4)
        fig.text(
            lbl_xc_mm / W_MM, 1.0 - row_yc_mm / H_MM, rc["domain"],
            ha="center", va="center", fontsize=8.15, fontweight="bold", color=C_INK,
        )

        for c_idx in range(4):
            ax_x0_mm = X_L + c_idx * (tile_mm + col_gap_mm)
            ax = fig.add_axes([ax_x0_mm / W_MM, row_bot_fig, tile_mm / W_MM, row_h_fig])
            ax.imshow(imgs[c_idx], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor(C_GRAY_DK)
                sp.set_linewidth(0.55)

            if r_idx == 0:
                fig.text(
                    (ax_x0_mm + 0.5 * tile_mm) / W_MM, 1.0 - (grid_top_mm - 1.8) / H_MM,
                    col_headers[c_idx], ha="center", va="bottom",
                    fontsize=8.15, fontweight="bold", color=C_INK,
                )

            if c_idx == 0:
                if rc["diag_split"]:
                    ax.plot([0, sz - 1], [sz - 1, 0], color="#0F172A", lw=2.3, zorder=11)
                    ax.plot([0, sz - 1], [sz - 1, 0], color="#FFFFFF", lw=1.25, zorder=12)
                    # Exterior Pre-event / Post-event labels strictly outside the tile (0 px building occlusion)
                    fig.text(
                        ax_x0_mm / W_MM, 1.0 - (row_top_mm - 0.85) / H_MM,
                        "Pre-event", ha="left", va="bottom",
                        fontsize=7.15, fontweight="bold", color=C_INK,
                    )
                    fig.text(
                        (ax_x0_mm + tile_mm) / W_MM, 1.0 - (row_top_mm + tile_mm + 0.85) / H_MM,
                        "Post-event", ha="right", va="top",
                        fontsize=7.15, fontweight="bold", color=C_INK,
                    )

            if c_idx == 2 and st["fn_int"]:
                fn_int_mask = np.isin(gt_m, st["fn_int"]).astype(float)
                ax.contour(fn_int_mask, levels=[0.5], colors=["#0F172A"], linewidths=1.7, linestyles="-", zorder=9)
                ax.contour(fn_int_mask, levels=[0.5], colors=[C_FN_INT], linewidths=1.1, linestyles=["--"], zorder=10)

            if r_idx == 1 and c_idx == 2:
                draw_left_arrow(ax)

        crop_audit.append(dict(
            domain=rc["domain"], tile_id=rc["tile_id"], y0=y0, x0=x0, size=sz,
            scale_bar=None, diag_split=rc["diag_split"], stretch=rc["stretch"],
            gt_n=len(st["g_vis"]), gt_dmg=n_gt_dmg,
            fp_l_total=n_fpl, fp_l_bg_gt50=len(st["fp_loc_bg"]), fp_l_bldg_ov=len(st["fp_loc_ov"]),
            fp_l_zero_overlap=len(st["fp_loc_zero"]),
            fn_int=len(st["fn_int"]), fn_dmg_unloc=len(st["fn_dmg_unloc"]),
            tp_dmg=len(st["tp_dmg_p"]), fn_dmg_loc=len(st["fn_dmg_loc_g"]),
            fp_dmg_total=n_fpd, fp_dmg_mat=len(st["fp_dmg_mat_p"]), fp_dmg_unmat=len(st["fp_dmg_unmat_p"]),
            gt61_overlapping_preds=gt61_preds,
        ))

    # =========================================================================
    # CLEAN TWO-ROW BOTTOM LEGEND (Zero 'bg FP' jargon; GT orange explicitly covered)
    # =========================================================================
    grid_xc_fig = (X_L + X_R) / (2.0 * W_MM)
    leg1_top_mm = grid_top_mm + 3 * tile_mm + 2 * row_gap_mm + 2.6  # 188.00 mm
    leg2_top_mm = leg1_top_mm + 4.70                                 # 192.70 mm

    handles_loc = [
        Patch(fc="none", ec="none", label="Localization:"),
        Patch(fc=C_BG_FP, ec="none", label=">50% background"),
        Patch(fc=C_OV_FP, ec="#0284C7", lw=0.45, label="\u226450% background"),
        Line2D([0], [0], color=C_FN_INT, lw=1.6, ls="--",
               path_effects=[pe.withStroke(linewidth=2.6, foreground="#0F172A")],
               label="Missed intact"),
        Patch(fc=C_FN_DMG, ec="none", label="Missed damaged"),
    ]
    dmg_proxy = Patch(fc=C_ORANGE, ec="#000000", label="Damaged (truth / detected)")
    handles_dmg = [
        Patch(fc="none", ec="none", label="Damage / Truth:"),
        Patch(fc=C_TEAL, ec="none", label="Intact (truth)"),
        dmg_proxy,
        Patch(fc=C_FN_DMG, ec="none", label="Misclassified as intact"),
        Patch(fc=C_FP_DMG, ec="none", label="False damage alarm"),
        Patch(fc=C_TP_MUTE, ec="#94A3B8", lw=0.6, label="Matched / correct"),
    ]
    leg_l = fig.legend(
        handles=handles_loc, loc="upper center", bbox_to_anchor=(grid_xc_fig, 1.0 - leg1_top_mm / H_MM),
        ncol=5, frameon=False, borderaxespad=0.0, fontsize=7.15, handlelength=1.10, handletextpad=0.35, columnspacing=0.80,
    )
    leg_l.get_texts()[0].set_fontweight("bold")
    leg_d = fig.legend(
        handles=handles_dmg, handler_map={dmg_proxy: DamagedSwatchHandler()},
        loc="upper center", bbox_to_anchor=(grid_xc_fig, 1.0 - leg2_top_mm / H_MM),
        ncol=6, frameon=False, borderaxespad=0.0, fontsize=7.15, handlelength=1.10, handletextpad=0.32, columnspacing=0.58,
    )
    leg_d.get_texts()[0].set_fontweight("bold")

    pdf_out = OUT_DIR / "Fig10_corpus_error_decomposition.pdf"
    png_stem = OUT_DIR / "Fig10_corpus_error_decomposition"
    fig.savefig(pdf_out, dpi=300, facecolor="white")
    plt.close(fig)
    subprocess.run(["pdftoppm", "-png", "-r", "300", "-singlefile", str(pdf_out), str(png_stem)], check=True)
    print(f"[SAVED] {pdf_out} & {png_stem}.png (designed {W_MM}x{H_MM} mm)")
    return dict(corpus_panel_a=corpus_stats, failure_crops=crop_audit)


if __name__ == "__main__":
    make_fig10()

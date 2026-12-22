"""Final Fig 7 (fig:qualitative): Matched-Regime Multi-Domain Qualitative Comparison (v4 final).

Final manuscript output:
  paper/figures/Fig7_matched_regime_qualitative.{pdf,png}

Strict print & scientific standards:
- Exact 185.0 x 114.0 mm physical canvas; NO bbox_inches="tight".
- Arial/Helvetica; strict 2-tier typography [7.15, 8.15] pt; pdf.fonttype = 42; PNG rendered at 300 dpi via pdftoppm.
- Fixed 5 single-line column headers tightly aligned 2.0 mm above Row 1:
    Pre-event | Post-event | Ground Truth | MambaBDA (+Replay) | PRISM-BDA (#236396)
- Ultra-clean horizontally centered domain names ('BRIGHT-Opt', 'Nurdagi', 'Noto') in the left rail (no (a)/(b)/(c)).
- Local crop scale bars omitted uniformly across Figs. 7, 8, and 10b (GSDs and crop sizes reported in Table 1 / Table S2).
- Full 1024x1024 valid_mask filtering, min_area >= 16 px, 1-to-1 Hungarian matching (IoU >= 0.50)
  inherited onto visible (>= 16 px) crop instances, with strict assertions on every count.
"""

from __future__ import annotations

import csv
import subprocess
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Patch, Rectangle
from matplotlib.legend_handler import HandlerBase
from scipy.ndimage import binary_dilation, binary_erosion, convolve
from scipy.optimize import linear_sum_assignment

PROJECT = Path(__file__).resolve().parents[2]
Q_DIR = PROJECT / "paper/assets/qualitative_cases"
G_DIR = PROJECT / "paper/assets/stage_b/gpu_outputs"
SPLITS_CSV = PROJECT / "docs/background/raw_results/splits/bright_turkey_spatial_splits.csv"
OUT_DIR = PROJECT / "paper/figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Exact 185.0 x 114.0 mm canvas (NO bbox_inches="tight")
W_MM, H_MM = 185.0, 114.0
FIG_W, FIG_H = W_MM / 25.4, H_MM / 25.4

C_TEAL = "#1E847F"
C_ORANGE = "#D55E00"
C_BLUE = "#236396"
C_INK = "#1E293B"
C_GRAY_DK = "#475569"
C_INVALID_BG = "#CBD5E1"
C_INVALID_FG = "#64748B"

STROKE_DARK = [pe.withStroke(linewidth=1.9, foreground="#0F172A")]

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica"],
    "font.size": 7.15,
    "axes.titlesize": 8.15,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def apply_gamma(rgb: np.ndarray, gamma: float) -> np.ndarray:
    if abs(gamma - 1.0) < 1e-6:
        return rgb.copy()
    x = np.clip(rgb.astype(np.float32) / 255.0, 0.0, 1.0)
    return np.clip((x ** gamma) * 255.0, 0, 255).astype(np.uint8)


def percentile_stretch_pair(
    pre: np.ndarray, post: np.ndarray, valid_crop: np.ndarray, p_lo: float = 2.0, p_hi: float = 98.0
) -> tuple[np.ndarray, np.ndarray]:
    vm = valid_crop.astype(bool)
    out_pre = np.empty_like(pre, dtype=np.uint8)
    out_post = np.empty_like(post, dtype=np.uint8)
    for ch in range(3):
        lo_pre, hi_pre = np.percentile(pre[:, :, ch][vm], [p_lo, p_hi])
        lo_post, hi_post = np.percentile(post[:, :, ch][vm], [p_lo, p_hi])
        out_pre[:, :, ch] = np.clip(
            (pre[:, :, ch].astype(np.float32) - lo_pre) / max(1.0, hi_pre - lo_pre) * 255.0, 0, 255
        ).astype(np.uint8)
        out_post[:, :, ch] = np.clip(
            (post[:, :, ch].astype(np.float32) - lo_post) / max(1.0, hi_post - lo_post) * 255.0, 0, 255
        ).astype(np.uint8)
    return out_pre, out_post


def apply_invalid_hatch(rgb: np.ndarray, valid_crop: np.ndarray) -> np.ndarray:
    inv = ~valid_crop.astype(bool)
    if not inv.any():
        return rgb
    out = rgb.copy()
    h, w = inv.shape
    yy, xx = np.mgrid[0:h, 0:w]
    stripe = ((xx + yy) % 6) < 2
    out[inv] = np.array([203, 213, 225], dtype=np.uint8)
    out[inv & stripe] = np.array([100, 116, 139], dtype=np.uint8)
    inv_edge = inv & (~binary_erosion(inv, iterations=1))
    out[inv_edge] = np.array([71, 85, 105], dtype=np.uint8)
    return out


class DamagedSwatchHandler(HandlerBase):
    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        bg = Rectangle((xdescent, ydescent), width, height, fc=C_ORANGE, ec="none", transform=trans)
        ht = Rectangle((xdescent, ydescent), width, height, fc="none", ec="#FFF8E0", hatch="\\\\\\\\", lw=0.0, transform=trans)
        bd = Rectangle((xdescent, ydescent), width, height, fc="none", ec="#000000", lw=1.35, transform=trans)
        return [bg, ht, bd]


def render_instances(
    base_rgb: np.ndarray,
    inst_map: np.ndarray,
    inst_cls: np.ndarray,
    valid_crop: np.ndarray,
    preserve_bridge_ids: set[int] | None = None,
) -> np.ndarray:
    preserve_bridge_ids = preserve_bridge_ids or set()
    vis = base_rgb.astype(np.float32) * 0.86
    h, w = inst_map.shape
    yy, xx = np.mgrid[0:h, 0:w]
    is_hi = h >= 320
    blk_end = 4 if is_hi else 3
    h_step = 8 if is_hi else 6
    h_w = 2 if is_hi else 1
    stripe_grid = ((xx - yy) % h_step) < h_w

    for iid in np.unique(inst_map):
        if iid <= 0:
            continue
        iid_int = int(iid)
        m = inst_map == iid_int
        if m.sum() < 16:
            continue
        is_dmg = int(inst_cls[iid_int - 1]) == 2
        if is_dmg:
            fill = np.array([213, 94, 0], dtype=np.float32)
            vis[m] = 0.42 * vis[m] + 0.58 * fill
            er1 = binary_erosion(m, iterations=1)
            er_blk = binary_erosion(m, iterations=blk_end)
            hatch_m = er_blk & stripe_grid
            vis[hatch_m] = 0.22 * vis[hatch_m] + 0.78 * np.array([255, 248, 224], dtype=np.float32)
            outer_halo = m & (~er1)
            bold_blk = er1 & (~er_blk)
            vis[outer_halo] = np.array([255, 250, 235], dtype=np.float32)
            vis[bold_blk] = np.array([0, 0, 0], dtype=np.float32)
        else:
            fill = np.array([30, 132, 127], dtype=np.float32)
            edge = np.array([224, 247, 245], dtype=np.float32)
            if iid_int in preserve_bridge_ids:
                k3 = np.ones((3, 3), dtype=np.int32)
                nbr_cnt = convolve(m.astype(np.int32), k3, mode="constant", cval=0)
                outer = binary_dilation(m, iterations=1) & (~m) & (inst_map == 0) & (nbr_cnt <= 3)
                vis[outer] = 0.40 * vis[outer] + 0.60 * edge
                vis[m] = 0.25 * vis[m] + 0.75 * fill
            else:
                vis[m] = 0.66 * vis[m] + 0.34 * fill
                b = m & (~binary_erosion(m, iterations=1))
                vis[b] = edge
    out = np.clip(vis, 0, 255).astype(np.uint8)
    return apply_invalid_hatch(out, valid_crop)


def match_full_tile(
    gt_full: np.ndarray, pr_full: np.ndarray, valid_mask: np.ndarray
) -> tuple[dict, dict, np.ndarray, np.ndarray]:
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


def compute_inherited_counts(
    gt_f: np.ndarray, gt_cls: np.ndarray, pr_f: np.ndarray, pr_cls: np.ndarray,
    g2p: dict, p2g: dict, y0: int, x0: int, sz: int
) -> dict:
    gt_c = gt_f[y0:y0 + sz, x0:x0 + sz]
    pr_c = pr_f[y0:y0 + sz, x0:x0 + sz]
    g_vis = [int(i) for i in np.unique(gt_c) if i > 0 and (gt_c == i).sum() >= 16]
    p_vis = [int(i) for i in np.unique(pr_c) if i > 0 and (pr_c == i).sum() >= 16]

    tp_loc = [g for g in g_vis if g in g2p]
    tp_d = sum(1 for g in tp_loc if int(gt_cls[g - 1]) == 2 and int(pr_cls[g2p[g][0] - 1]) == 2)
    fn_d = sum(1 for g in tp_loc if int(gt_cls[g - 1]) == 2 and int(pr_cls[g2p[g][0] - 1]) != 2) + sum(
        1 for g in g_vis if g not in g2p and int(gt_cls[g - 1]) == 2
    )
    fp_d = sum(1 for p in p_vis if p in p2g and int(gt_cls[p2g[p] - 1]) != 2 and int(pr_cls[p - 1]) == 2) + sum(
        1 for p in p_vis if p not in p2g and int(pr_cls[p - 1]) == 2
    )
    return dict(
        gt_n=len(g_vis),
        gt_dmg=sum(1 for g in g_vis if int(gt_cls[g - 1]) == 2),
        tp_loc=len(tp_loc),
        p_n=len(p_vis),
        tp_d=tp_d,
        fp_d=fp_d,
        fn_d=fn_d,
        g_vis=g_vis,
    )


def add_scale_bar(ax: plt.Axes, sz: int, bar_px: float, label_txt: str) -> None:
    pad = max(7, int(round(sz * 0.045)))
    x1 = sz - pad
    x0 = x1 - bar_px
    y = sz - pad - 2
    ax.plot([x0, x1], [y, y], color="white", lw=2.6, solid_capstyle="butt", zorder=14)
    ax.plot([x0, x1], [y, y], color="#0F172A", lw=1.2, solid_capstyle="butt", zorder=15)
    ax.text(
        0.5 * (x0 + x1), y - max(4, sz * 0.026), label_txt, ha="center", va="bottom",
        fontsize=7.15, fontweight="bold", color="white",
        path_effects=STROKE_DARK, zorder=16,
    )


def draw_outlined_yellow_arrow(
    ax: plt.Axes, xy: tuple[float, float], xytext: tuple[float, float],
    label: str = "", color: str = "#FEF08A"
) -> None:
    ax.annotate(
        "", xy=xy, xytext=xytext,
        arrowprops=dict(arrowstyle="-|>", mutation_scale=9.5, color="#0F172A", lw=2.4, shrinkA=2.0, shrinkB=2.0),
        zorder=11,
    )
    ann = ax.annotate(
        label, xy=xy, xytext=xytext,
        fontsize=7.15, fontweight="bold", color=color, ha="center", va="center",
        arrowprops=dict(arrowstyle="-|>", mutation_scale=8.5, color=color, lw=1.2, shrinkA=2.0, shrinkB=2.0),
        zorder=12,
    )
    if label:
        ann.set_path_effects(STROKE_DARK)


def make_fig7() -> list[dict]:
    split_rows = {r["sample_id"]: r for r in csv.DictReader(open(SPLITS_CSV))}
    gsd_777 = float(split_rows["bright_turkey_00000777"]["pixel_size_m"])
    assert 474 >= 60 + 384, "Fig 7a must have zero pixel overlap with Fig 10b!"

    cases = [
        dict(
            row_id="Row_a_BRIGHT",
            row_domain="BRIGHT-Opt",
            tile_id="bright_turkey_00000777",
            q_npz="BRIGHT_Turkey_case1_bright_turkey_00000777.npz",
            y0=508, x0=474, sz=256, stretch="none", gamma=1.0,
            bar_px=20.0 / gsd_777, bar_lbl="20 m",
            expected=dict(gt_n=8, gt_dmg=1, inv_px=0, p0_loc=3, p0_d=(0, 0, 1), v2_loc=5, v2_d=(1, 0, 0)),
            callouts=[
                dict(id=46, lbl="B", offset=(62, -46), cols=(1, 2, 4), label_cols=(2, 4)),
                dict(id=45, lbl="A", offset=(46, -50), cols=(2, 4), label_cols=(2, 4)),
            ],
        ),
        dict(
            row_id="Row_b_Nurdagi",
            row_domain="Nurdagi",
            tile_id="nurdagi_00000106",
            q_npz="Turkey_Nurdagi_case1_nurdagi_00000106.npz",
            y0=180, x0=128, sz=384, stretch="gamma085", gamma=0.85,
            bar_px=25.0 / 0.30517578125, bar_lbl="25 m",
            expected=dict(gt_n=14, gt_dmg=1, inv_px=0, p0_loc=9, p0_d=(0, 0, 1), v2_loc=12, v2_d=(1, 0, 0)),
            callouts=[
                dict(id=19, lbl="", offset=(-78, -64), cols=(1, 2, 3, 4), label_cols=()),
            ],
        ),
        dict(
            row_id="Row_c_Noto",
            row_domain="Noto",
            tile_id="noto_00001232",
            q_npz="Japan_Noto_case1_noto_00001232.npz",
            y0=100, x0=628, sz=256, stretch="pct_2_98", gamma=1.0,
            bar_px=None, bar_lbl=None,
            expected=dict(gt_n=35, gt_dmg=14, inv_px=190, p0_loc=6, p0_d=(2, 6, 12), v2_loc=24, v2_d=(9, 10, 5)),
            callouts=[],
        ),
    ]

    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="white")

    # Left rail: x = 0 .. 21.4 mm (domain names centered at x = 10.6 mm -> 2.1+ mm margin both sides)
    # 5 tiles * 31.04 mm + 4 * 1.60 mm = 161.60 mm -> x = 21.40 .. 183.00 mm
    grid_x0_mm = 21.40
    lbl_xc_mm = 10.60
    tile_mm = 31.04
    col_gap_mm = 1.60
    row_gap_mm = 2.60
    top_y_mm = 7.40

    col_headers = [
        "Pre-event",
        "Post-event",
        "Ground Truth",
        "MambaBDA (+Replay)",
        "PRISM-BDA",
    ]

    audit_rows = []

    for r_idx, c in enumerate(cases):
        zq = np.load(Q_DIR / c["q_npz"])
        zp = np.load(G_DIR / "fig8_p0_01" / f"{c['tile_id']}_p0_01.npz")
        zv = np.load(G_DIR / "tiles" / f"{c['tile_id']}.npz")

        y0, x0, sz = c["y0"], c["x0"], c["sz"]
        vm = zq["valid_mask"]
        vm_crop = vm[y0:y0 + sz, x0:x0 + sz]
        inv_px = int((vm_crop == 0).sum())

        g2p_p0, p2g_p0, gt_f, p0_f = match_full_tile(zq["gt_inst_map"], zp["p0_01_inst_map"], vm)
        g2p_v2, p2g_v2, _, v2_f = match_full_tile(zq["gt_inst_map"], zv["v2_04_inst_map"], vm)
        st_p0 = compute_inherited_counts(gt_f, zq["gt_inst_classes"], p0_f, zp["p0_01_inst_classes"], g2p_p0, p2g_p0, y0, x0, sz)
        st_v2 = compute_inherited_counts(gt_f, zq["gt_inst_classes"], v2_f, zv["v2_04_inst_classes"], g2p_v2, p2g_v2, y0, x0, sz)

        exp = c["expected"]
        assert inv_px == exp["inv_px"]
        assert st_v2["gt_n"] == exp["gt_n"] and st_v2["gt_dmg"] == exp["gt_dmg"]
        assert st_p0["tp_loc"] == exp["p0_loc"] and (st_p0["tp_d"], st_p0["fp_d"], st_p0["fn_d"]) == exp["p0_d"]
        assert st_v2["tp_loc"] == exp["v2_loc"] and (st_v2["tp_d"], st_v2["fp_d"], st_v2["fn_d"]) == exp["v2_d"]
        if r_idx == 0:
            assert int((p0_f == 41).sum()) == 7155
            assert p0_f[629, 492] == 41 and p0_f[630, 492] == 41
            assert g2p_v2[45][0] == 44 and int(zv["v2_04_inst_classes"][44 - 1]) == 1
            assert g2p_v2[46][0] == 45 and int(zv["v2_04_inst_classes"][45 - 1]) == 2
        elif r_idx == 1:
            assert g2p_p0[19][0] == 17 and int(zp["p0_01_inst_classes"][17 - 1]) == 1
            assert g2p_v2[19][0] == 18 and int(zv["v2_04_inst_classes"][18 - 1]) == 2

        print(f"[Fig7 {c['row_id']}] {c['tile_id']} ({y0},{x0},{sz}) inv={inv_px} | GT={st_v2['gt_n']}({st_v2['gt_dmg']} dmg) | "
              f"p0_01: Loc {st_p0['tp_loc']}/{st_p0['gt_n']} Dmg {st_p0['tp_d']}/{st_p0['fp_d']}/{st_p0['fn_d']} | "
              f"V2-4: Loc {st_v2['tp_loc']}/{st_v2['gt_n']} Dmg {st_v2['tp_d']}/{st_v2['fp_d']}/{st_v2['fn_d']} [ASSERT OK]")

        pre_raw = zq["pre_rgb"][y0:y0 + sz, x0:x0 + sz]
        post_raw = zq["post_rgb"][y0:y0 + sz, x0:x0 + sz]
        if c["stretch"] == "pct_2_98":
            pre_s, post_s = percentile_stretch_pair(pre_raw, post_raw, vm_crop, 2.0, 98.0)
        elif c["stretch"] == "gamma085":
            pre_s = pre_raw.copy()
            post_s = apply_gamma(post_raw, c["gamma"])
        else:
            pre_s, post_s = pre_raw.copy(), post_raw.copy()

        gt_m = gt_f[y0:y0 + sz, x0:x0 + sz]
        p0_m = p0_f[y0:y0 + sz, x0:x0 + sz]
        v2_m = v2_f[y0:y0 + sz, x0:x0 + sz]

        preserve_ids = {41} if r_idx == 0 else set()
        imgs = [
            apply_invalid_hatch(pre_s, vm_crop),
            apply_invalid_hatch(post_s, vm_crop),
            render_instances(post_s, gt_m, zq["gt_inst_classes"], vm_crop),
            render_instances(post_s, p0_m, zp["p0_01_inst_classes"], vm_crop, preserve_bridge_ids=preserve_ids),
            render_instances(post_s, v2_m, zv["v2_04_inst_classes"], vm_crop),
        ]

        callout_pts = []
        for co in c["callouts"]:
            ys, xs = np.where(gt_m == co["id"])
            if len(ys):
                callout_pts.append((co, float(xs.mean()), float(ys.mean())))

        row_top_mm = top_y_mm + r_idx * (tile_mm + row_gap_mm)
        row_bot_fig = 1.0 - (row_top_mm + tile_mm) / H_MM
        row_h_fig = tile_mm / H_MM
        row_yc_mm = row_top_mm + 0.5 * tile_mm

        for c_idx in range(5):
            ax_x0_mm = grid_x0_mm + c_idx * (tile_mm + col_gap_mm)
            ax = fig.add_axes([ax_x0_mm / W_MM, row_bot_fig, tile_mm / W_MM, row_h_fig])
            ax.imshow(imgs[c_idx], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor(C_GRAY_DK)
                sp.set_linewidth(0.55)

            if r_idx == 0:
                xc_fig = (ax_x0_mm + 0.5 * tile_mm) / W_MM
                hdr_y_fig = 1.0 - (top_y_mm - 2.0) / H_MM
                fig.text(
                    xc_fig, hdr_y_fig, col_headers[c_idx],
                    ha="center", va="bottom",
                    fontsize=8.15, fontweight="bold",
                    color=C_BLUE if c_idx == 4 else C_INK,
                )

            if c_idx == 0 and c["bar_px"] is not None:
                pass  # Local crop scale bars omitted uniformly across Figs. 7, 8, and 10b (GSDs in Table 1 / Table S2)

            for co, cx, cy in callout_pts:
                if c_idx in co["cols"]:
                    dx, dy = co["offset"]
                    tx = float(np.clip(cx + dx, 20, sz - 26))
                    ty = float(np.clip(cy + dy, 18, sz - 18))
                    lbl_here = co["lbl"] if c_idx in co["label_cols"] else ""
                    draw_outlined_yellow_arrow(ax, xy=(cx, cy), xytext=(tx, ty), label=lbl_here)

            if r_idx == 0 and c_idx == 3:
                ax.annotate(
                    "Merged\nprediction",
                    xy=(19.5, 121.5), xytext=(168.0, 96.0),
                    fontsize=7.15, fontweight="bold", color=C_INK, ha="center", va="center", linespacing=1.24,
                    bbox=dict(boxstyle="square,pad=0.20", facecolor="white", edgecolor="#0F172A", lw=0.65, alpha=0.95),
                    arrowprops=dict(arrowstyle="-|>", color="#0F172A", lw=0.95, mutation_scale=7.5, shrinkA=1.5, shrinkB=2.0),
                    zorder=16,
                )

        # Ultra-clean centered domain name only (zero (a)/(b)/(c) and zero gray subtitle)
        fig.text(
            lbl_xc_mm / W_MM, 1.0 - row_yc_mm / H_MM, c["row_domain"],
            ha="center", va="center", fontsize=8.15, fontweight="bold", color=C_INK,
        )

        audit_rows.append(dict(
            row_id=c["row_id"], tile_id=c["tile_id"], y0=y0, x0=x0, size=sz,
            scale_bar=None, stretch=c["stretch"], invalid_px=inv_px,
            gt_n=st_v2["gt_n"], gt_dmg=st_v2["gt_dmg"],
            p0_01_s42=dict(loc=f"{st_p0['tp_loc']}/{st_p0['gt_n']}", dmg_tp_fp_fn=[st_p0["tp_d"], st_p0["fp_d"], st_p0["fn_d"]]),
            prism_v2_04_s42=dict(loc=f"{st_v2['tp_loc']}/{st_v2['gt_n']}", dmg_tp_fp_fn=[st_v2["tp_d"], st_v2["fp_d"], st_v2["fn_d"]]),
        ))

    # Clean 3-item bottom legend centered under the 5-column image grid
    grid_xc_fig = (grid_x0_mm + 0.5 * (5 * tile_mm + 4 * col_gap_mm)) / W_MM
    leg_top_mm = top_y_mm + 3 * tile_mm + 2 * row_gap_mm + 2.4
    dmg_proxy = Patch(fc=C_ORANGE, ec="#000000", label="Damaged building")
    handles = [
        Patch(fc=C_TEAL, ec="none", label="Intact building"),
        dmg_proxy,
        Patch(fc=C_INVALID_BG, ec=C_INVALID_FG, hatch="///", lw=0.6, label="Invalid / masked"),
    ]
    fig.legend(
        handles=handles, handler_map={dmg_proxy: DamagedSwatchHandler()},
        loc="upper center", bbox_to_anchor=(grid_xc_fig, 1.0 - leg_top_mm / H_MM),
        ncol=3, frameon=False, borderaxespad=0.0, fontsize=7.15, handlelength=1.25, handletextpad=0.45, columnspacing=1.55,
    )

    pdf_out = OUT_DIR / "Fig7_matched_regime_qualitative.pdf"
    png_stem = OUT_DIR / "Fig7_matched_regime_qualitative"
    fig.savefig(pdf_out, dpi=300, facecolor="white")
    plt.close(fig)
    subprocess.run(["pdftoppm", "-png", "-r", "300", "-singlefile", str(pdf_out), str(png_stem)], check=True)
    print(f"[SAVED] {pdf_out} & {png_stem}.png (designed {W_MM}x{H_MM} mm)")
    return audit_rows


if __name__ == "__main__":
    make_fig7()

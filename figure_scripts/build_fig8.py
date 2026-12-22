"""Final Fig 8 (fig:visual_ablation): Visual Ablation of Pre-Disaster Replay & Exterior-Ring Context (v2 final).

Final manuscript output:
  paper/figures/Fig8_visual_ablation_replay_and_ring.{pdf,png}

Strict print & scientific standards:
- Exact 185.0 x 114.0 mm physical canvas; NO bbox_inches="tight"; pure whitespace separation.
- Arial/Helvetica; strict 4-tier typography [7.15, 7.60, 8.15, 9.15] pt; pdf.fonttype = 42; PNG rendered at 300 dpi via pdftoppm.
- Two stacked sections with dedicated local legends:
  (a) Pre-disaster replay in Suzu, Japan (Noto) (noto_00000588):
      5 columns: Pre-event | Post-event | Ground Truth | PRISM-BDA (no replay) | PRISM-BDA (#236396).
      Strict assertions: GT 93 (14 dmg), V2-3 14/93, V2-4 47/93 (+34 gained, -1 lost, net +33).
  (b) Exterior-ring classification on shared masks (interior only -> active ring):
      Left: Damaged roof (BRIGHT-Opt): p = 0.13 -> 0.89 (exact probability & ring overlap assertions).
      Right: Intact roof (Nurdagi): p = 0.38 -> 0.71 (exact probability & ring overlap assertions).
- Local crop scale bars omitted uniformly across Figs. 7, 8, and 10b (GSDs and crop sizes in Table 1 / Table S2).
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
from matplotlib.patches import Patch, Rectangle
from matplotlib.legend_handler import HandlerBase
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.optimize import linear_sum_assignment

PROJECT = Path(__file__).resolve().parents[2]
G_DIR = PROJECT / "paper/assets/stage_b/gpu_outputs"
SPLITS_CSV = PROJECT / "docs/background/raw_results/splits/bright_turkey_spatial_splits.csv"
OUT_DIR = PROJECT / "paper/figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Exact 185.0 x 115.5 mm canvas (+1.5 mm height for >=2.5 mm top margin; tile sizes 100% preserved)
W_MM, H_MM = 185.0, 115.5
FIG_W, FIG_H = W_MM / 25.4, H_MM / 25.4

C_TEAL = "#1E847F"
C_ORANGE = "#D55E00"
C_BLUE = "#236396"       # Unified A2 steel blue (aligned with Figs. 1-7)
C_PURPLE = "#5E3C99"
C_RING = "#EAB308"
C_EXCL = "#C51B7D"
C_NEIGH = "#6BAED6"
C_INK = "#1E293B"
C_SUB = "#334155"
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


def joint_rgb_stretch(rgb: np.ndarray, p_lo: float = 2.0, p_hi: float = 98.0) -> tuple[np.ndarray, tuple[float, float]]:
    lo, hi = np.percentile(rgb, [p_lo, p_hi])
    out = np.clip((rgb.astype(np.float32) - lo) / max(1.0, hi - lo) * 255.0, 0, 255).astype(np.uint8)
    return out, (float(lo), float(hi))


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
    edge = inv & (~binary_erosion(inv, iterations=1))
    out[edge] = np.array([71, 85, 105], dtype=np.uint8)
    return out


class DamagedSwatchHandler(HandlerBase):
    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        bg = Rectangle((xdescent, ydescent), width, height, fc=C_ORANGE, ec="none", transform=trans)
        ht = Rectangle((xdescent, ydescent), width, height, fc="none", ec="#FFF8E0", hatch="\\\\\\\\", lw=0.0, transform=trans)
        bd = Rectangle((xdescent, ydescent), width, height, fc="none", ec="#000000", lw=1.35, transform=trans)
        return [bg, ht, bd]


def render_instances(base_rgb: np.ndarray, inst_map: np.ndarray, inst_cls: np.ndarray) -> np.ndarray:
    vis = base_rgb.astype(np.float32) * 0.86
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
            vis[m] = 0.42 * vis[m] + 0.58 * fill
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
            edge = np.array([224, 247, 245], dtype=np.float32)
            vis[m] = 0.66 * vis[m] + 0.34 * fill
            b = m & (~binary_erosion(m, iterations=1))
            vis[b] = edge
    return np.clip(vis, 0, 255).astype(np.uint8)


def render_ring_geometry(
    post_rgb: np.ndarray,
    valid_crop: np.ndarray,
    tgt_c: np.ndarray,
    kept_c: np.ndarray,
    excl_c: np.ndarray,
    neigh_c: np.ndarray,
) -> np.ndarray:
    vis = post_rgb.astype(np.float32) * 0.72
    h, w = tgt_c.shape
    yy, xx = np.mgrid[0:h, 0:w]

    neigh_only = neigh_c & (~excl_c) & (~tgt_c)
    if neigh_only.any():
        vis[neigh_only] = 0.68 * vis[neigh_only] + 0.32 * np.array([107, 174, 214], dtype=np.float32)
        nb = neigh_only & (~binary_erosion(neigh_only, iterations=1))
        vis[nb] = np.array([186, 230, 253], dtype=np.float32)

    if kept_c.any():
        vis[kept_c] = 0.38 * vis[kept_c] + 0.62 * np.array([234, 179, 8], dtype=np.float32)
        kb = kept_c & (~binary_erosion(kept_c, iterations=1))
        vis[kb] = np.array([254, 240, 138], dtype=np.float32)

    if excl_c.any():
        vis[excl_c] = 0.25 * vis[excl_c] + 0.75 * np.array([197, 27, 125], dtype=np.float32)
        stripe = ((xx + yy) % 6) < 2
        vis[excl_c & stripe] = np.array([255, 255, 255], dtype=np.float32)
        eb = excl_c & (~binary_erosion(excl_c, iterations=1))
        vis[eb] = np.array([255, 228, 240], dtype=np.float32)

    if tgt_c.any():
        vis[tgt_c] = 0.30 * vis[tgt_c] + 0.70 * np.array([94, 60, 153], dtype=np.float32)
        tb = tgt_c & (~binary_erosion(tgt_c, iterations=1))
        vis[tb] = np.array([255, 255, 255], dtype=np.float32)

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
        tp_loc_ids=tp_loc,
        tp_d=tp_d, fp_d=fp_d, fn_d=fn_d,
    )


def add_scale_bar(ax: plt.Axes, sz: int, bar_px: float, label_txt: str) -> None:
    pad = max(7, int(round(sz * 0.045)))
    x1 = sz - pad
    x0 = x1 - bar_px
    y = sz - pad - 2
    ax.plot([x0, x1], [y, y], color="white", lw=2.5, solid_capstyle="butt", zorder=14)
    ax.plot([x0, x1], [y, y], color="#0F172A", lw=1.15, solid_capstyle="butt", zorder=15)
    ax.text(
        0.5 * (x0 + x1), y - max(4, sz * 0.026), label_txt, ha="center", va="bottom",
        fontsize=7.15, fontweight="bold", color="white",
        path_effects=STROKE_DARK, zorder=16,
    )


def make_fig8() -> dict:
    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="white")

    margin_x = 2.60
    content_w = W_MM - 2 * margin_x  # 179.80 mm

    # =========================================================================
    # SECTION (a): Pre-Disaster Replay Ablation (Suzu, Japan)
    # =========================================================================
    z_a = np.load(G_DIR / "fig9_replay/noto_00000588_v2_03.npz")
    ya, xa, sza = 464, 32, 256
    vm_a = z_a["valid_mask"]
    g2p_03, p2g_03, gt_f_a, f03 = match_full_tile(z_a["gt_inst_map"], z_a["v2_03_inst_map"], vm_a)
    g2p_04, p2g_04, _, f04 = match_full_tile(z_a["gt_inst_map"], z_a["v2_04_inst_map"], vm_a)
    st03 = compute_inherited_counts(gt_f_a, z_a["gt_inst_classes"], f03, z_a["v2_03_inst_classes"], g2p_03, p2g_03, ya, xa, sza)
    st04 = compute_inherited_counts(gt_f_a, z_a["gt_inst_classes"], f04, z_a["v2_04_inst_classes"], g2p_04, p2g_04, ya, xa, sza)

    gained = len(set(st04["tp_loc_ids"]) - set(st03["tp_loc_ids"]))
    lost = len(set(st03["tp_loc_ids"]) - set(st04["tp_loc_ids"]))
    assert st03["gt_n"] == 93 and st03["gt_dmg"] == 14
    assert st03["tp_loc"] == 14 and (st03["tp_d"], st03["fp_d"], st03["fn_d"]) == (0, 0, 14)
    assert st04["tp_loc"] == 47 and (st04["tp_d"], st04["fp_d"], st04["fn_d"]) == (0, 0, 14)
    assert gained == 34 and lost == 1 and (gained - lost) == 33

    print(f"[Fig8a] noto_00000588: GT 93(14) | V2-3 14/93 (0/0/14) | V2-4 47/93 (0/0/14), +{gained}/-{lost} [ASSERT OK]")

    pre_a, rng_pre = joint_rgb_stretch(z_a["pre_rgb"][ya:ya + sza, xa:xa + sza], 2.0, 98.0)
    post_a, rng_post = joint_rgb_stretch(z_a["post_rgb"][ya:ya + sza, xa:xa + sza], 2.0, 98.0)

    imgs_a = [
        pre_a,
        post_a,
        render_instances(post_a, gt_f_a[ya:ya + sza, xa:xa + sza], z_a["gt_inst_classes"]),
        render_instances(post_a, f03[ya:ya + sza, xa:xa + sza], z_a["v2_03_inst_classes"]),
        render_instances(post_a, f04[ya:ya + sza, xa:xa + sza], z_a["v2_04_inst_classes"]),
    ]
    hdrs_a = ["Pre-event", "Post-event", "Ground Truth", "PRISM-BDA (no replay)", "PRISM-BDA"]

    # Exact mm geometry for Panel (a) (+1.1 mm top offset -> safe T >= 2.5 mm)
    a_title_y_mm = 3.1
    a_tile_top_mm = 13.7
    a_gap_mm = 1.60
    a_tile_mm = (content_w - 4 * a_gap_mm) / 5.0  # 34.68 mm square

    fig.text(
        margin_x / W_MM, 1.0 - a_title_y_mm / H_MM,
        "(a) Pre-disaster replay in Suzu, Japan (Noto)",
        fontsize=9.15, fontweight="bold", color=C_INK, ha="left", va="top",
    )

    a_bot_fig = 1.0 - (a_tile_top_mm + a_tile_mm) / H_MM
    a_h_fig = a_tile_mm / H_MM
    a_hdr_y_fig = 1.0 - (a_tile_top_mm - 1.7) / H_MM

    for ci in range(5):
        ax_x0_mm = margin_x + ci * (a_tile_mm + a_gap_mm)
        ax = fig.add_axes([ax_x0_mm / W_MM, a_bot_fig, a_tile_mm / W_MM, a_h_fig])
        ax.imshow(imgs_a[ci], interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(C_GRAY_DK)
            sp.set_linewidth(0.55)
        fig.text(
            (ax_x0_mm + 0.5 * a_tile_mm) / W_MM, a_hdr_y_fig, hdrs_a[ci],
            ha="center", va="bottom",
            fontsize=8.15, fontweight="bold",
            color=C_BLUE if ci == 4 else C_INK,
        )

    # Local 2-item legend tightly bonded (2.2 mm) under Panel (a)
    a_leg_top_mm = a_tile_top_mm + a_tile_mm + 2.2  # 49.48 mm
    dmg_proxy_a = Patch(fc=C_ORANGE, ec="#000000", label="Damaged building")
    handles_a = [
        Patch(fc=C_TEAL, ec="none", label="Intact building"),
        dmg_proxy_a,
    ]
    fig.legend(
        handles=handles_a, handler_map={dmg_proxy_a: DamagedSwatchHandler()},
        loc="upper center", bbox_to_anchor=(0.50, 1.0 - a_leg_top_mm / H_MM),
        ncol=2, frameon=False, borderaxespad=0.0, fontsize=7.15, handlelength=1.20, handletextpad=0.42, columnspacing=1.50,
    )

    # =========================================================================
    # SECTION (b): Exterior-Ring Classification on Shared Masks
    # =========================================================================
    b_title_y_mm = 60.5  # Generous ~6.8 mm whitespace gutter below Panel (a) legend
    fig.text(
        margin_x / W_MM, 1.0 - b_title_y_mm / H_MM,
        "(b) Exterior-ring classification on shared masks (interior only \u2192 active ring)",
        fontsize=9.15, fontweight="bold", color=C_INK, ha="left", va="top",
    )

    split_rows = {r["sample_id"]: r for r in csv.DictReader(open(SPLITS_CSV, encoding="utf-8"))}
    gsd_490 = float(split_rows["bright_turkey_00000490"]["pixel_size_m"])
    gsd_nurdagi = 0.30517578125

    ring_json = json.loads((G_DIR / "fig9_ring_candidates.json").read_text())
    all_probs = ring_json["all_instance_probabilities"]

    b_cases = [
        dict(
            key="positive_flip",
            sid="bright_turkey_00000490",
            npz="bright_turkey_00000490_cf2.npz",
            y0=300, x0=372, sz=256,
            pred_id=32, gt_id=19,
            gt_is_dmg=True,
            bar_px=20.0 / gsd_490, bar_lbl="20 m",
            exp_iou=0.880, exp_p02=0.1336, exp_p04=0.8921,
            exp_excl=293, exp_raw=4437, exp_pct=6.60,
            group_title="Damaged roof (BRIGHT-Opt): p = 0.13 \u2192 0.89",
        ),
        dict(
            key="fp_counterexample",
            sid="nurdagi_00000077",
            npz="nurdagi_00000077_cf2.npz",
            y0=409, x0=768, sz=256,
            pred_id=74, gt_id=41,
            gt_is_dmg=False,
            bar_px=20.0 / gsd_nurdagi, bar_lbl="20 m",
            exp_iou=0.534, exp_p02=0.3813, exp_p04=0.7106,
            exp_excl=2776, exp_raw=3883, exp_pct=71.49,
            group_title="Intact roof (Nurdagi): p = 0.38 \u2192 0.71",
        ),
    ]

    # Exact mm geometry for Panel (b): 2 groups of 3 square tiles
    b_center_gutter_mm = 6.00
    b_inner_gap_mm = 1.40
    b_grp_w_mm = (content_w - b_center_gutter_mm) / 2.0      # 86.90 mm
    b_tile_mm = (b_grp_w_mm - 2 * b_inner_gap_mm) / 3.0       # 28.033 mm square

    b_grp_hdr_y_mm = 70.5     # Group header baseline (bottom): ~3.1 mm below (b) title
    b_sub_hdr_y_mm = 75.2     # Sub-column header baseline (bottom): ~1.7 mm below group header
    b_tile_top_mm = 76.9      # 1.7 mm below sub-column header
    b_bot_fig = 1.0 - (b_tile_top_mm + b_tile_mm) / H_MM
    b_h_fig = b_tile_mm / H_MM

    b_audit = []

    for g_idx, bc in enumerate(b_cases):
        zb = np.load(G_DIR / "fig9_ring" / bc["npz"])
        yb, xb, szb = bc["y0"], bc["x0"], bc["sz"]
        vm_b = zb["valid_mask"].astype(bool)
        pm_f = (zb["v2_04_inst_map"] * vm_b).astype(np.int32)
        gm_f = (zb["gt_inst_map"] * vm_b).astype(np.int32)

        tgt = pm_f == bc["pred_id"]
        others = (pm_f > 0) & (~tgt)
        dist = distance_transform_edt(~tgt)
        raw_ring = (dist > 0) & (dist <= 12.0)
        excl = raw_ring & others
        kept = raw_ring & (~others)

        gt_t = gm_f == bc["gt_id"]
        iou_val = float((tgt & gt_t).sum() / (tgt | gt_t).sum())
        raw_n = int(raw_ring.sum())
        excl_n = int(excl.sum())
        excl_pct = 100.0 * excl_n / raw_n

        p02 = float(all_probs[bc["sid"]]["p0_02"][bc["pred_id"] - 1])
        p04 = float(all_probs[bc["sid"]]["p0_04"][bc["pred_id"] - 1])

        assert abs(iou_val - bc["exp_iou"]) < 0.001
        assert abs(p02 - bc["exp_p02"]) < 0.0005
        assert abs(p04 - bc["exp_p04"]) < 0.0005
        assert raw_n == bc["exp_raw"] and excl_n == bc["exp_excl"]
        assert abs(excl_pct - bc["exp_pct"]) < 0.01

        print(f"[Fig8b {bc['key']}] {bc['sid']} P{bc['pred_id']}->GT#{bc['gt_id']} IoU={iou_val:.3f} | "
              f"p_dmg {p02:.4f}->{p04:.4f} | excl={excl_n}/{raw_n} ({excl_pct:.2f}%) [ASSERT OK]")

        vm_crop = vm_b[yb:yb + szb, xb:xb + szb]
        pre_c = apply_invalid_hatch(zb["pre_rgb"][yb:yb + szb, xb:xb + szb], vm_crop)
        post_c = apply_invalid_hatch(zb["post_rgb"][yb:yb + szb, xb:xb + szb], vm_crop)
        tgt_c = tgt[yb:yb + szb, xb:xb + szb]
        kept_c = kept[yb:yb + szb, xb:xb + szb]
        excl_c = excl[yb:yb + szb, xb:xb + szb]
        neigh_c = others[yb:yb + szb, xb:xb + szb]
        ring_img = render_ring_geometry(
            zb["post_rgb"][yb:yb + szb, xb:xb + szb], vm_crop, tgt_c, kept_c, excl_c, neigh_c
        )

        col_imgs = [pre_c, post_c, ring_img]
        col_lbls = ["Pre-event", "Post-event", "Exclusive ring"]
        grp_x0_mm = margin_x + g_idx * (b_grp_w_mm + b_center_gutter_mm)

        # Centered group title over the 3-tile group (neutral ink, zero teal/red clash)
        fig.text(
            (grp_x0_mm + 0.5 * b_grp_w_mm) / W_MM, 1.0 - b_grp_hdr_y_mm / H_MM,
            bc["group_title"],
            fontsize=8.15, fontweight="bold", color=C_INK, ha="center", va="bottom",
        )

        for ci in range(3):
            ax_x0_mm = grp_x0_mm + ci * (b_tile_mm + b_inner_gap_mm)
            ax = fig.add_axes([ax_x0_mm / W_MM, b_bot_fig, b_tile_mm / W_MM, b_h_fig])
            ax.imshow(col_imgs[ci], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor(C_GRAY_DK)
                sp.set_linewidth(0.55)
            fig.text(
                (ax_x0_mm + 0.5 * b_tile_mm) / W_MM, 1.0 - b_sub_hdr_y_mm / H_MM,
                col_lbls[ci], ha="center", va="bottom",
                fontsize=7.60, fontweight="normal", color=C_SUB,
            )
            if ci == 0:
                pass  # Local crop scale bars omitted uniformly across Figs. 7, 8, and 10b (GSDs in Table 1 / Table S2)
            if ci == 1:
                ax.contour(tgt_c.astype(float), levels=[0.5], colors=["#0F172A"], linewidths=1.8, linestyles="-", zorder=8)
                ax.contour(tgt_c.astype(float), levels=[0.5], colors=["#FFFFFF"], linewidths=1.0, linestyles="--", zorder=9)

        b_audit.append(dict(
            case=bc["key"], tile_id=bc["sid"], y0=yb, x0=xb, size=szb, scale_bar=None,
            pred_id=bc["pred_id"], gt_id=bc["gt_id"], gt_damaged=bc["gt_is_dmg"],
            iou=round(iou_val, 4), p_dmg_v2_4a=round(p02, 6), p_dmg_v2_4d=round(p04, 6),
            native_12px_raw_ring_px=raw_n, native_12px_excl_px=excl_n, native_12px_excl_pct=round(excl_pct, 2),
        ))

    # Local 5-item legend directly under Panel (b) (includes Invalid / masked where it actually appears)
    b_leg_top_mm = b_tile_top_mm + b_tile_mm + 2.3  # 106.13 mm
    handles_b = [
        Patch(fc=C_PURPLE, ec="#0F172A", lw=0.5, label="Target interior"),
        Patch(fc=C_RING, ec="#0F172A", lw=0.5, label="Retained ring"),
        Patch(fc=C_EXCL, ec="white", hatch="///", lw=0.6, label="Excluded neighbor overlap"),
        Patch(fc=C_NEIGH, ec="#0F172A", lw=0.5, label="Neighboring prediction"),
        Patch(fc=C_INVALID_BG, ec=C_INVALID_FG, hatch="///", lw=0.6, label="Invalid / masked"),
    ]
    fig.legend(
        handles=handles_b, loc="upper center", bbox_to_anchor=(0.50, 1.0 - b_leg_top_mm / H_MM),
        ncol=5, frameon=False, borderaxespad=0.0, fontsize=7.15, handlelength=1.15, handletextpad=0.38, columnspacing=0.95,
    )

    pdf_out = OUT_DIR / "Fig8_visual_ablation_replay_and_ring.pdf"
    png_stem = OUT_DIR / "Fig8_visual_ablation_replay_and_ring"
    fig.savefig(pdf_out, dpi=300, facecolor="white")
    plt.close(fig)
    subprocess.run(["pdftoppm", "-png", "-r", "300", "-singlefile", str(pdf_out), str(png_stem)], check=True)
    print(f"[SAVED] {pdf_out} & {png_stem}.png (designed {W_MM}x{H_MM} mm)")

    return dict(
        panel_a=dict(
            tile_id="noto_00000588", y0=ya, x0=xa, size=sza, scale_bar=None,
            stretch_joint_rgb_2_98=dict(pre=list(rng_pre), post=list(rng_post)),
            gt_n=93, gt_dmg=14,
            v2_03=dict(loc="14/93", dmg_tp_fp_fn=[0, 0, 14]),
            v2_04=dict(loc="47/93", dmg_tp_fp_fn=[0, 0, 14], gained=34, lost=1, net=33),
        ),
        panel_b=b_audit,
    )


if __name__ == "__main__":
    make_fig8()

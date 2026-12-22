"""Candidate Fig 2 (fig:illusion): non-destructive preview fixing P0 naming, 3 overlaps, A2 palette,
4-tier fonts, relative PROJECT path, and omitting local 25 m crop scale bar per rs-academic-figure §5.1.

"""

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patheffects as pe
from matplotlib.patches import Rectangle, FancyArrowPatch
from scipy.ndimage import label, binary_erosion

PROJECT = Path(__file__).resolve().parents[2]
RAW_ROOT = PROJECT / "docs/background/raw_results"
RAW_DIR = RAW_ROOT / "full_archive"
EXP06_EXP = RAW_ROOT / "exp06_p0_revision_experiments"
SPLITS_DIR = RAW_ROOT / "splits"
ASSETS_DIR = PROJECT / "paper/assets"
OUT_DIR = PROJECT / "paper/figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Exact 185.0 x 144.0 mm physical canvas
W_MM, H_MM = 185.0, 144.0
FIG_W, FIG_H = W_MM / 25.4, H_MM / 25.4

# Unified A2 palette (harmonized across Figs. 1-11; zero old #0072B2)
C_PRISM = "#236396"
C_NAVY = "#164266"
C_SKY = "#5B8DB8"
C_TEAL = "#1E847F"
C_TERRA = "#D55E00"
C_BRICK = "#C0392B"
C_GRAY_DK = "#334155"
C_GRAY_MD = "#64748B"
C_GRAY_LT = "#CBD5E1"
C_INK = "#1E293B"
C_GRID = "#E5E7EB"

STROKE_DARK = [pe.withStroke(linewidth=1.35, foreground="#000000")]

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
    "axes.linewidth": 0.72,
    "axes.edgecolor": "#334155",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": True,
})


def load_loc(path: Path, dk: str) -> tuple[float, float]:
    d = json.loads(path.read_text(encoding="utf-8"))[dk]["Layer1_Localization"]
    return float(d["pixel_fg_f1"]), float(d["inst_f1_rq"])


def draw_corner_brackets(ax: plt.Axes, x: float, y: float, w: float, h: float,
                         arm: float = 18.0, color: str = "#FEF08A", lw: float = 1.15) -> None:
    x2, y2 = x + w, y + h
    segs = [
        ([x, x + arm], [y, y]), ([x, x], [y, y + arm]),
        ([x2 - arm, x2], [y, y]), ([x2, x2], [y, y + arm]),
        ([x, x + arm], [y2, y2]), ([x, x], [y2 - arm, y2]),
        ([x2 - arm, x2], [y2, y2]), ([x2, x2], [y2 - arm, y2]),
    ]
    for xs, ys in segs:
        ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="butt", zorder=13)


def outline_mask(img: np.ndarray, mask: np.ndarray, fill_rgb, edge_rgb, alpha: float, ew: int = 1) -> None:
    img[mask] = (1.0 - alpha) * img[mask] + alpha * np.array(fill_rgb, dtype=np.float32)
    border = mask & (~binary_erosion(mask, iterations=ew))
    img[border] = np.array(edge_rgb, dtype=np.float32)


def make_fig2() -> None:
    stage_c = json.loads((RAW_DIR / "exp05_stage_c_final_baselines_and_seeds/stage_c_summary.json").read_text())
    s3 = stage_c["three_seed_mean_std"]

    p_co = RAW_DIR / "exp05_stage_c_final_baselines_and_seeds/changeos_r50/final_three_datasets_eval.json"
    p_df = RAW_DIR / "exp05_stage_c_final_baselines_and_seeds/damformer_pvtv2_b2/final_three_datasets_eval.json"
    p_mb_in = RAW_DIR / "exp01_vmamba_flagship_vs_mambabda/mambabda_tiny/final_three_datasets_eval.json"
    p_mb_x = EXP06_EXP / "p0_01_mambabda_xbdpre_replay/final_three_datasets_eval.json"

    dk_br = "BRIGHT_Turkey_Test_All_193"
    dk_nu = "Turkey_Nurdagi_ZeroShot_114"

    br_co_p, br_co_i = load_loc(p_co, dk_br)
    br_df_p, br_df_i = load_loc(p_df, dk_br)
    br_mbin_p, br_mbin_i = load_loc(p_mb_in, dk_br)
    br_mbx_p, br_mbx_i = load_loc(p_mb_x, dk_br)
    br_v2in = s3["v2_02_imagenet_la05_3seeds"][dk_br]
    br_v2full = s3["v2_04_xbdpre_la05_replay035_3seeds"][dk_br]

    nu_co_p, nu_co_i = load_loc(p_co, dk_nu)
    nu_df_p, nu_df_i = load_loc(p_df, dk_nu)
    nu_mbin_p, nu_mbin_i = load_loc(p_mb_in, dk_nu)
    nu_mbx_p, nu_mbx_i = load_loc(p_mb_x, dk_nu)
    nu_v2in = s3["v2_02_imagenet_la05_3seeds"][dk_nu]
    nu_v2full = s3["v2_04_xbdpre_la05_replay035_3seeds"][dk_nu]

    step1_bench = json.loads((SPLITS_DIR / "step1_verification_and_benchmark.json").read_text(encoding="utf-8"))
    cc_ceiling = float(
        step1_bench["pipeline_verification"]["oracle_foreground_decoupling_benchmark_on_BRIGHT_test_193_tiles"]
        ["ChangeOS_ConnectedComponents_Ceiling"]["inst_f1"]
    )
    assert abs(cc_ceiling - 70.86) < 1e-6, f"Unexpected CC ceiling: {cc_ceiling}"

    z = np.load(ASSETS_DIR / "qualitative_cases/BRIGHT_Turkey_case2_bright_turkey_00000538.npz")
    fg_full = z["v2_04_fg_prob"] > 0.50
    cc_full, _ = label(fg_full, structure=np.ones((3, 3), dtype=int))

    y0, x0, sz = 160, 380, 384
    pre_crop = z["pre_rgb"][y0:y0 + sz, x0:x0 + sz]
    gt_crop = z["gt_inst_map"][y0:y0 + sz, x0:x0 + sz]
    cc_crop = cc_full[y0:y0 + sz, x0:x0 + sz]
    ws_crop = z["v2_04_inst_map"][y0:y0 + sz, x0:x0 + sz]
    bnd_crop = z["v2_04_bnd_prob"][y0:y0 + sz, x0:x0 + sz]

    m104, m106 = (gt_crop == 104), (gt_crop == 106)
    m44, m40 = (ws_crop == 44), (ws_crop == 40)
    iou_44 = float((m104 & m44).sum() / (m104 | m44).sum())
    iou_40 = float((m106 & m40).sum() / (m106 | m40).sum())
    print(f"Verified crop IoUs: #104->#44={iou_44:.4f}, #106->#40={iou_40:.4f}")

    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="white")

    gs_top = gridspec.GridSpec(1, 2, left=0.072, right=0.985, top=0.952, bottom=0.676, wspace=0.145)
    gs_mid = gridspec.GridSpec(1, 4, left=0.018, right=0.982, top=0.556, bottom=0.264, wspace=0.05)
    gs_bot = gridspec.GridSpec(1, 1, left=0.018, right=0.982, top=0.200, bottom=0.014)

    # =========================================================================
    # TOP ROW: (a1) BRIGHT-Opt & (a2) Nurdagi (Unified Manuscript Model Names)
    # =========================================================================
    ax1, ax2 = [fig.add_subplot(panel) for panel in gs_top]
    for axis in (ax1, ax2):
        axis.set_axisbelow(True)
        axis.grid(axis="y", color=C_GRID, ls=":", lw=0.65)
        axis.set_xlim(-0.12, 2.52)
        axis.set_xticks([0, 1], ["Pixel Loc F1", "Inst Loc F1"], fontsize=8.15, fontweight="bold")
        axis.tick_params(length=2.6, pad=2.5)
    ax1.set_ylim(36, 102)
    ax1.set_yticks([40, 50, 60, 70, 80, 90, 100])
    ax1.set_ylabel("Localization F1 (%)", fontsize=8.15, labelpad=2)
    ax1.set_title("(a1) BRIGHT-Opt", loc="left", pad=5, color=C_INK)
    ax2.set_ylim(16, 80)
    ax2.set_yticks([20, 30, 40, 50, 60, 70])
    ax2.set_title("(a2) Nurdagi", loc="left", pad=5, color=C_INK)

    def slope(axis, pixel, instance, color, marker="o", emphasis=False, error=0.0, open_diamond=False):
        layer = 7 if open_diamond else (5 if emphasis else 2)
        if open_diamond:
            axis.plot([0, 1], [pixel, instance], color=color, lw=1.05, ls="-",
                      marker="D", ms=5.8, mfc="none", mec=C_NAVY, mew=1.15, zorder=layer)
        else:
            axis.plot([0, 1], [pixel, instance], color=color, lw=2.0 if emphasis else 1.0,
                      ls="--" if marker == "^" else "-", marker=marker, ms=4.5 if emphasis else 4.0,
                      mfc=color, mec="white", mew=0.55, zorder=layer)
        if error:
            axis.errorbar(1, instance, yerr=error, fmt="none", ecolor=color, elinewidth=0.8,
                          capsize=3.2, capthick=0.7, zorder=layer + 1)

    def endpoint(axis, score, level, text, color=C_GRAY_DK, bold=False):
        axis.plot([1.03, 1.12], [score, level], color=color, lw=0.55)
        axis.text(1.14, level, text, va="center", fontsize=7.15, color=color,
                  weight="bold" if bold else "normal")

    for axis, in_run in [(ax1, br_v2in), (ax2, nu_v2in)]:
        slope(axis, in_run["pixel_loc_f1"]["mean"], in_run["loc_f1"]["mean"], C_SKY,
              error=in_run["loc_f1"]["std"], open_diamond=True)
    slope(ax1, br_df_p, br_df_i, "#BAC6D4")
    slope(ax1, br_co_p, br_co_i, "#A1B2C4")
    slope(ax1, br_mbin_p, br_mbin_i, "#8296AB")
    slope(ax1, br_mbx_p, br_mbx_i, C_GRAY_DK, "s", True)
    vp_full, vi_full, ei_full = br_v2full["pixel_loc_f1"]["mean"], br_v2full["loc_f1"]["mean"], br_v2full["loc_f1"]["std"]
    slope(ax1, vp_full, vi_full, C_PRISM, emphasis=True, error=ei_full)
    ax1.text(-0.055, 96.4, f"MambaBDA (+Replay) {br_mbx_p:.2f} / PRISM-BDA {vp_full:.2f}",
             va="center", fontsize=7.15, weight="bold", color=C_INK)
    endpoint(ax1, vi_full, 84, f"PRISM-BDA  {vi_full:.2f}\u00b1{ei_full:.2f}", C_PRISM, True)
    endpoint(ax1, br_v2in["loc_f1"]["mean"], 76, f"PRISM-BDA (ImageNet)  {br_v2in['loc_f1']['mean']:.2f}", C_NAVY)
    endpoint(ax1, br_mbin_i, 55, f"MambaBDA (ImageNet)  {br_mbin_i:.2f}")
    endpoint(ax1, br_mbx_i, 49, f"MambaBDA (+Replay)  {br_mbx_i:.2f}", C_GRAY_DK, True)
    endpoint(ax1, br_co_i, 43.8, f"ChangeOS  {br_co_i:.2f}")
    endpoint(ax1, br_df_i, 38.7, f"DamFormer  {br_df_i:.2f}")
    gap = vi_full - br_mbx_i
    ax1.annotate("", xy=(1, vi_full - 1), xytext=(1, br_mbx_i + 1),
                 arrowprops=dict(arrowstyle="<->", color=C_TEAL, lw=1.1, shrinkA=1, shrinkB=1))
    ax1.text(1.14, 64.2, f"+{gap:.2f} pp", color=C_TEAL, fontsize=8.15, weight="bold", va="center")
    ax1.plot([-0.045, 0.87], [cc_ceiling, cc_ceiling], color=C_BRICK, ls="--", lw=0.9)
    ax1.annotate(
        f"Binary ground-truth\nCC ceiling: {cc_ceiling:.2f}%",
        xy=(0.22, cc_ceiling - 0.6), xytext=(-0.055, 55.5),
        va="top", ha="left", fontsize=7.15, linespacing=1.30, color=C_BRICK,
        arrowprops=dict(arrowstyle="-|>", color=C_BRICK, lw=0.80, mutation_scale=7.5, shrinkA=2.0, shrinkB=1.5),
        zorder=6,
    )

    slope(ax2, nu_co_p, nu_co_i, "#BAC6D4")
    slope(ax2, nu_mbin_p, nu_mbin_i, "#8296AB")
    slope(ax2, nu_mbx_p, nu_mbx_i, "#94A3B8", "s")
    slope(ax2, nu_df_p, nu_df_i, C_TERRA, "^", True)
    nup_f, nui_f, nue_f = nu_v2full["pixel_loc_f1"]["mean"], nu_v2full["loc_f1"]["mean"], nu_v2full["loc_f1"]["std"]
    slope(ax2, nup_f, nui_f, C_PRISM, emphasis=True, error=nue_f)
    ax2.text(-0.055, 75.5, f"DamFormer  {nu_df_p:.2f}", va="center", fontsize=7.15, weight="bold", color=C_TERRA)
    ax2.annotate(f"PRISM-BDA\n{nup_f:.2f}", xy=(0, nup_f - 1.5), xytext=(-0.055, 46.5),
                 va="top", fontsize=7.15, weight="bold", color=C_PRISM, linespacing=1.30,
                 arrowprops=dict(arrowstyle="-", color=C_PRISM, lw=0.7, relpos=(0.12, 1)))
    endpoint(ax2, nui_f, 47.5, f"PRISM-BDA  {nui_f:.2f}\u00b1{nue_f:.2f}", C_PRISM, True)
    endpoint(ax2, nu_v2in["loc_f1"]["mean"], 41, f"PRISM-BDA (ImageNet)  {nu_v2in['loc_f1']['mean']:.2f}", C_NAVY)
    endpoint(ax2, nu_df_i, 35, f"DamFormer  {nu_df_i:.2f}", C_TERRA, True)
    endpoint(ax2, nu_mbin_i, 29.5, f"MambaBDA (ImageNet)  {nu_mbin_i:.2f}")
    endpoint(ax2, nu_mbx_i, 24, f"MambaBDA (+Replay)  {nu_mbx_i:.2f}")
    endpoint(ax2, nu_co_i, 18.8, f"ChangeOS  {nu_co_i:.2f}")
    crossing = (nu_df_p - nup_f) / (nu_df_p - nup_f + nui_f - nu_df_i)
    level = nup_f + crossing * (nui_f - nup_f)
    ax2.annotate("Rank reversal", xy=(crossing, level), xytext=(1.04, 63),
                 va="center", color=C_INK, weight="bold", fontsize=7.60,
                 arrowprops=dict(arrowstyle="->", color=C_GRAY_DK, lw=0.9, shrinkB=2))

    # =========================================================================
    # MIDDLE ROW: (b1-b4) 1x4 Same-Foreground Watershed Decoupling (No local scale bar)
    # =========================================================================
    vis_b1 = pre_crop.astype(np.float32) * 0.78
    for gid in np.unique(gt_crop):
        if gid <= 0:
            continue
        m = gt_crop == gid
        if gid == 104:
            outline_mask(vis_b1, m, [35, 99, 150], [255, 255, 255], 0.45, ew=2)
        elif gid == 106:
            outline_mask(vis_b1, m, [30, 132, 127], [255, 255, 255], 0.45, ew=2)
        elif gid in (107, 108):
            outline_mask(vis_b1, m, [213, 94, 0], [255, 232, 160], 0.48, ew=2)
        else:
            outline_mask(vis_b1, m, [148, 163, 184], [226, 232, 240], 0.22, ew=1)

    vis_b2 = pre_crop.astype(np.float32) * 0.72
    for cid in np.unique(cc_crop):
        if cid <= 0:
            continue
        m = cc_crop == cid
        if cid == 15:
            outline_mask(vis_b2, m, [213, 94, 0], [255, 240, 180], 0.56, ew=2)
        elif cid == 39:
            outline_mask(vis_b2, m, [192, 57, 43], [255, 220, 220], 0.45, ew=2)
        else:
            outline_mask(vis_b2, m, [100, 116, 139], [203, 213, 225], 0.40, ew=1)

    vis_b3 = pre_crop.astype(np.float32) * 0.62
    cmap_inf = plt.get_cmap("inferno")
    seam_rgb = (cmap_inf(np.clip(bnd_crop, 0, 1))[:, :, :3] * 255.0).astype(np.float32)
    seam_alpha = np.clip((bnd_crop - 0.12) / 0.65, 0.0, 0.92)[:, :, None]
    vis_b3 = (1.0 - seam_alpha) * vis_b3 + seam_alpha * seam_rgb

    vis_b4 = pre_crop.astype(np.float32) * 0.74
    palette_ws = [
        [107, 174, 214], [116, 196, 118], [158, 154, 200], [148, 163, 184], [128, 177, 211]
    ]
    for wid in np.unique(ws_crop):
        if wid <= 0:
            continue
        m = ws_crop == wid
        if wid == 44:
            outline_mask(vis_b4, m, [35, 99, 150], [255, 255, 255], 0.56, ew=2)
        elif wid == 40:
            outline_mask(vis_b4, m, [30, 132, 127], [255, 255, 255], 0.56, ew=2)
        elif wid == 65:
            outline_mask(vis_b4, m, [213, 94, 0], [255, 232, 160], 0.54, ew=2)
        else:
            col = palette_ws[int(wid) % len(palette_ws)]
            outline_mask(vis_b4, m, col, [241, 245, 249], 0.34, ew=1)

    b_specs = [
        (0, vis_b1, "(b1) Ground truth"),
        (1, vis_b2, "(b2) Connected components"),
        (2, vis_b3, "(b3) Contact seams"),
        (3, vis_b4, "(b4) Seam watershed"),
    ]
    roi_x, roi_y, roi_w, roi_h = 162, 4, 132, 94

    def clean_tag(ax: plt.Axes, txt: str, xy: tuple[float, float], xytext: tuple[float, float],
                  ha: str = "center", col: str = "white", lcol: str = "white") -> None:
        ann = ax.annotate(
            txt, xy=xy, xytext=xytext, ha=ha, va="center",
            fontsize=7.15, fontweight="bold", color=col,
            arrowprops=dict(arrowstyle="->", color=lcol, lw=0.85, shrinkA=1.8, shrinkB=1.5),
            zorder=16,
        )
        ann.set_path_effects(STROKE_DARK)

    b_axes = []
    for ci, img, ttl in b_specs:
        ax = fig.add_subplot(gs_mid[0, ci])
        b_axes.append(ax)
        ax.imshow(np.clip(img, 0, 255).astype(np.uint8))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(C_GRAY_DK)
            sp.set_linewidth(0.55)
        ax.set_title(ttl, loc="left", pad=4.0, fontsize=8.15, fontweight="bold", color=C_INK)
        draw_corner_brackets(ax, roi_x, roi_y, roi_w, roi_h)

        if ci == 0:
            # Verified 0-px clear road pockets (text + stroke & arrows stopping outside contours)
            clean_tag(ax, "A", xy=(204, 31), xytext=(176, 16))
            clean_tag(ax, "B", xy=(284, 56), xytext=(348, 56))
        elif ci == 1:
            pass  # External label placed in pure-white strip below (b2) for strict 0-px occlusion
        elif ci == 2:
            # Open plaza right of Roof B (min_dt >= 5 px); arrow passes strictly below Roof B to seam bottom (0 px across all 9 +/-0.5 px shifts)
            clean_tag(ax, "seam", xy=(239, 77), xytext=(334, 68), col="#FEF08A", lcol="#FEF08A")
        elif ci == 3:
            clean_tag(ax, "A", xy=(204, 31), xytext=(176, 16))
            clean_tag(ax, "B", xy=(284, 56), xytext=(348, 56))
            clean_tag(ax, "unsplit (2 roofs)", xy=(274, 296), xytext=(180, 366))

    p_b0 = b_axes[0].get_position()
    p_b1 = b_axes[1].get_position()
    p_b2 = b_axes[2].get_position()
    fig.text(p_b0.x0, p_b0.y1 + 0.036,
             "(b) Separating touching roofs",
             fontsize=9.15, fontweight="bold", color=C_INK, ha="left", va="bottom")

    # External note beneath (b2) aligned with (b3)'s P_bnd colorbar (0-px occlusion on tile)
    sw_w, sw_h = 2.4 / W_MM, 2.1 / H_MM
    sw_x = p_b1.x0 + 0.012
    sw_y = p_b1.y0 - 0.0235
    fig.add_artist(Rectangle((sw_x, sw_y), sw_w, sw_h, transform=fig.transFigure,
                             facecolor="#D55E00", edgecolor="#7C2D12", linewidth=0.55))
    fig.text(sw_x + sw_w + 0.006, sw_y + 0.5 * sw_h, "Merged cluster (7 roofs)",
             fontsize=7.15, fontweight="bold", color=C_INK, ha="left", va="center")

    cax = fig.add_axes([p_b2.x0 + 0.045, p_b2.y0 - 0.021, p_b2.width - 0.059, 0.011])
    norm = mpl.colors.Normalize(vmin=0.0, vmax=1.0)
    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap_inf)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[0.0, 0.5, 1.0])
    cb.ax.tick_params(labelsize=7.15, length=2.0, pad=1.2)
    cb.outline.set_linewidth(0.5)
    cb.ax.text(-0.18, 0.52, "P", transform=cb.ax.transAxes,
               ha="right", va="center", fontsize=7.15, fontweight="bold", style="italic", color=C_INK)
    cb.ax.text(-0.17, 0.25, "bnd", transform=cb.ax.transAxes,
               ha="left", va="center", fontsize=6.65, fontweight="bold", color=C_INK)

    # =========================================================================
    # BOTTOM ROW: (c) Orthogonal Pure-Black Four-Tier Evaluation Protocol
    # =========================================================================
    ax_c = fig.add_subplot(gs_bot[0, 0])
    ax_c.set_xlim(0, 100)
    ax_c.set_ylim(0, 32)
    ax_c.axis("off")

    ax_c.text(0.0, 30.2, "(c) Four-tier evaluation protocol",
              fontsize=9.15, fontweight="bold", color=C_INK, va="top", ha="left")

    C_LINE = "#000000"

    def draw_node(x: float, y: float, w: float, h: float, title: str, sub: str,
                  dashed: bool = False) -> None:
        rect = Rectangle(
            (x, y), w, h,
            facecolor="none", edgecolor=C_LINE, linewidth=0.80,
            linestyle="--" if dashed else "-", zorder=3,
        )
        ax_c.add_patch(rect)
        cx = x + w / 2.0
        ax_c.text(cx, y + h * 0.66, title, fontsize=7.60, fontweight="bold",
                  color=C_LINE, ha="center", va="center", zorder=4)
        ax_c.text(cx, y + h * 0.28, sub, fontsize=7.15,
                  color=C_GRAY_DK, ha="center", va="center", zorder=4)

    def arrow(x1: float, y1: float, x2: float, y2: float, dashed: bool = False) -> None:
        ax_c.add_patch(FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=3.6,head_width=2.0",
            color=C_LINE, linewidth=0.80,
            linestyle="--" if dashed else "-", zorder=5,
        ))

    h_box = 10.6
    y_lo = 1.4
    y_hi = 15.2
    yc_lo = y_lo + h_box / 2.0
    yc_hi = y_hi + h_box / 2.0

    # Increased linespacing=1.34 to eliminate bbox overlaps
    ax_c.text(11.6, yc_hi, "Ground-truth\nfootprints",
              fontsize=7.15, color=C_INK, ha="right", va="center", linespacing=1.34)
    ax_c.text(11.6, yc_lo, "Predicted\nfootprints",
              fontsize=7.15, color=C_INK, ha="right", va="center", linespacing=1.34)

    x_l1, w_l1 = 16.2, 26.8
    x_l3, w_l3 = 46.2, 25.4
    x_l4, w_l4 = 74.8, 24.8

    draw_node(x_l1, y_lo, w_l1, h_box,
              "L1: Instance localization",
              "Hungarian (IoU \u2265 0.50) \u2192 Inst Loc F1")
    draw_node(x_l3, y_lo, w_l3, h_box,
              "L3: Matched classification",
              "Damaged F1 on L1 matched pairs")
    draw_node(x_l4, y_lo, w_l4, h_box,
              "L4: End-to-end Inst xView2",
              "0.30 Inst Loc F1 + 0.70 Harmonic F1")

    draw_node(x_l3, y_hi, w_l3, h_box,
              "L2: Oracle classification",
              "Damaged F1 on ground-truth roofs",
              dashed=True)

    arrow(12.4, yc_lo, x_l1 - 0.25, yc_lo)
    arrow(x_l1 + w_l1 + 0.25, yc_lo, x_l3 - 0.25, yc_lo)
    arrow(x_l3 + w_l3 + 0.25, yc_lo, x_l4 - 0.25, yc_lo)

    arrow(12.4, yc_hi, x_l3 - 0.25, yc_hi, dashed=True)
    x_tap = x_l1 + w_l1 / 2.0
    ax_c.plot([x_tap], [yc_hi], marker="o", ms=2.4, color=C_LINE, zorder=6)
    arrow(x_tap, yc_hi, x_tap, y_lo + h_box + 0.2, dashed=True)

    pdf_out = OUT_DIR / "Fig2_pixel_illusion_and_motivation.pdf"
    png_stem = OUT_DIR / "Fig2_pixel_illusion_and_motivation"
    fig.savefig(pdf_out, dpi=320, facecolor="white", metadata={"CreationDate": None})
    plt.close(fig)
    subprocess.run(["pdftoppm", "-png", "-r", "300", "-singlefile", str(pdf_out), str(png_stem)], check=True)
    print(f"[SAVED] {pdf_out}")


if __name__ == "__main__":
    make_fig2()

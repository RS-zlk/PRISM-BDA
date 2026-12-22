"""Final Fig 6 (fig:cf_replay): Controlled Diagnostics & Anti-Forgetting Retention (Exact 185.0 x 118.0 mm).

Final publication output:
  paper/figures/Fig6_counterfactuals_and_replay.{pdf,png}

Design & audit compliance (v4 final):
- Exact 185.0 x 118.0 mm physical canvas; NO bbox_inches="tight"; pure white backgrounds with subtle dotted grids.
- Locked A2 palette harmonized with Figs. 1-5 (#236396 steel blue, #D88E28 exterior-ring amber, #D55E00 orange, #C0392B red, #D2D8E0 base gray).
- Zero internal CF1a/CF1b/CF2/V2-x or 8-CC codes on figure surface.
- Exact 4-tier typography hierarchy: [7.15, 7.60, 8.15, 9.15] pt, Arial/Helvetica, pdf.fonttype = 42.
- (a) Roof Separation on Fixed Foreground: Instance Loc. F1 & Damaged Recall dumbbells, 2x2 frameless legend,
      truncated bottom spine over Score (%) 0-80, and borderless Delta Inst xView2 (pp) summary column.
- (b) Noto Localization Retention: bottom-aligned with (a), xBD pretraining dashed reference (49.41%),
      No Replay (32.77%) vs. +Replay (47.83 +/- 0.44%) with white-halo error bar.
- (c) Classifier & Exterior-Ring Gains on Shared Masks: Delta Matched-Building Damaged F1 (pp),
      merged dual-symbol lollipop legend (>0 solid blue circle / <0 dashed red hollow circle) and amber diamond.
"""

from __future__ import annotations

import json
import statistics
import subprocess
from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerBase, HandlerTuple

PROJECT = Path(__file__).resolve().parents[2]
RAW_ROOT = PROJECT / "docs/background/raw_results"
RAW_DIR = RAW_ROOT / "full_archive"
EXP06_EXP = RAW_ROOT / "exp06_p0_revision_experiments"
OUT_DIR = PROJECT / "paper/figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

W_MM, H_MM = 185.0, 118.0
FIG_W, FIG_H = W_MM / 25.4, H_MM / 25.4

# Locked A2 Palette (zero light-blue, pure white backgrounds)
C_PRISM = "#236396"
C_PRISM_DK = "#164266"
C_PRISM_TXT = "#1B4F7A"
C_RING = "#D88E28"
C_RING_TXT = "#9A6112"
C_ORANGE = "#D55E00"
C_RED = "#C0392B"
C_BASE = "#D2D8E0"
C_SLATE = "#475569"
C_GRAY_MD = "#94A3B8"
C_INK = "#1E293B"
C_GRID = "#E5E7EB"

# Exact 4-tier typography hierarchy
FS_TITLE = 9.15
FS_AXIS = 8.15
FS_GROUP = 7.60
FS_SMALL = 7.15

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica"],
    "mathtext.fontset": "stixsans",
    "font.size": FS_SMALL,
    "axes.titlesize": FS_TITLE,
    "axes.titleweight": "bold",
    "axes.labelsize": FS_AXIS,
    "xtick.labelsize": FS_SMALL,
    "ytick.labelsize": FS_SMALL,
    "legend.fontsize": FS_SMALL,
    "axes.linewidth": 0.72,
    "axes.edgecolor": "#334155",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": True,
})


class DualLollipopMarker:
    """Sentinel legend handle for positive (solid blue ●) + negative (dashed red ○)."""


class DualLollipopHandler(HandlerBase):
    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        ym = ydescent + 0.5 * height
        x0 = xdescent
        # Left half: solid steel-blue stem + filled blue circle
        l_pos = Line2D([x0, x0 + width * 0.34], [ym, ym], color=C_PRISM, lw=2.0, solid_capstyle="butt", transform=trans)
        m_pos = Line2D([x0 + width * 0.36], [ym], ls="none", marker="o", ms=4.5, mfc=C_PRISM, mec="white", mew=0.6, transform=trans)
        # Right half: short dashed brick-red stem + hollow thick-edged red circle
        l_neg = Line2D([x0 + width * 0.55, x0 + width * 0.88], [ym, ym], color=C_RED, lw=1.8,
                       linestyle=(0, (2.2, 1.3)), solid_capstyle="butt", transform=trans)
        m_neg = Line2D([x0 + width * 0.90], [ym], ls="none", marker="o", ms=4.3, mfc="white", mec=C_RED, mew=1.35, transform=trans)
        return [l_pos, m_pos, l_neg, m_neg]


class SingleLollipopHandler(HandlerBase):
    def __init__(self, color: str, marker: str, ms: float = 4.5):
        super().__init__()
        self.color = color
        self.marker = marker
        self.ms = ms

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        ym = ydescent + 0.5 * height
        x0 = xdescent
        xm = x0 + 0.50 * width
        line = Line2D([x0, x0 + width], [ym, ym], color=self.color, lw=2.0, solid_capstyle="butt", transform=trans)
        mk = Line2D([xm], [ym], ls="none", marker=self.marker, ms=self.ms, mfc=self.color, mec="white", mew=0.6, transform=trans)
        return [line, mk]


class _RingMarker:
    pass


class _LocMarker:
    pass


class _RecMarker:
    pass


def fmt_signed(val: float, decimals: int = 2) -> str:
    s = f"{val:+.{decimals}f}"
    return s.replace("-", "\u2212")


def make_fig6() -> None:
    p0 = json.loads((EXP06_EXP / "p0_revision_summary.json").read_text(encoding="utf-8"))
    stage0 = json.loads(
        (RAW_DIR / "exp03_xbd_pretraining/stage0_xbd_loc_vmamba_tiny/stage0_zeroshot_loc_eval.json").read_text(encoding="utf-8")
    )

    domains = ["BRIGHT_Turkey_193", "Turkey_Nurdagi_114", "Japan_Noto_100"]
    dom_labels = ["BRIGHT-Opt", "Nurdagi", "Noto"]

    cf1a = p0["cf1b_v2_watershed_vs_cc_official"]
    loc_cc = [float(cf1a[d]["cc_same_fg"]["loc_f1"]) for d in domains]
    loc_ws = [float(cf1a[d]["watershed"]["loc_f1"]) for d in domains]
    rec_cc = [float(cf1a[d]["cc_same_fg"]["e2e_dmg_rec"]) for d in domains]
    rec_ws = [float(cf1a[d]["watershed"]["e2e_dmg_rec"]) for d in domains]
    xv_cc = [float(cf1a[d]["cc_same_fg"]["inst_xview2"]) for d in domains]
    xv_ws = [float(cf1a[d]["watershed"]["inst_xview2"]) for d in domains]
    dxv = [w - c for w, c in zip(xv_ws, xv_cc)]

    stage0_ref = float(stage0["Japan_Noto_Clean_ZeroShot_Loc"]["inst_f1_rq"])
    v203_no = float(json.loads(
        (RAW_DIR / "exp04_prism_v2_orthogonal/v2_03_xbdpre_la05_noreplay/final_three_datasets_eval.json").read_text()
    )["Japan_Noto_Clean_ZeroShot_100"]["Layer1_Localization"]["inst_f1_rq"])
    v204_s42 = float(json.loads(
        (RAW_DIR / "exp04_prism_v2_orthogonal/v2_04_xbdpre_la05_replay035/final_three_datasets_eval.json").read_text()
    )["Japan_Noto_Clean_ZeroShot_100"]["Layer1_Localization"]["inst_f1_rq"])
    v204_s123 = float(json.loads(
        (RAW_DIR / "exp05_stage_c_final_baselines_and_seeds/v2_04_xbdpre_la05_replay035_seed123/final_three_datasets_eval.json").read_text()
    )["Japan_Noto_Clean_ZeroShot_100"]["Layer1_Localization"]["inst_f1_rq"])
    v204_s2024 = float(json.loads(
        (RAW_DIR / "exp05_stage_c_final_baselines_and_seeds/v2_04_xbdpre_la05_replay035_seed2024/final_three_datasets_eval.json").read_text()
    )["Japan_Noto_Clean_ZeroShot_100"]["Layer1_Localization"]["inst_f1_rq"])
    v204_seeds = [v204_s42, v204_s123, v204_s2024]
    v204_mu = statistics.mean(v204_seeds)
    v204_sd = statistics.stdev(v204_seeds)
    retained_pct = 100.0 * v204_mu / stage0_ref
    s42_gain = v204_s42 - v203_no

    cf1b_mb = p0["cf1_v2_mambabda_on_v2_masks_official"]["mambabda_xbdpre_replay_45ep"]
    cf2_gf = p0["cf2_v2_pillar2_same_mask_official"]["p0_04_v2_gated_fixed"]
    cf2_wo = p0["cf2_v2_pillar2_same_mask_official"]["p0_02_v2_wo_extring"]

    l3_mb = [float(cf1b_mb[d]["l3_dmg_f1"]) for d in domains]
    l3_4d = [float(cf2_gf[d]["l3_dmg_f1"]) for d in domains]
    l3_4a = [float(cf2_wo[d]["l3_dmg_f1"]) for d in domains]
    d_cf1b = [t - b for t, b in zip(l3_4d, l3_mb)]
    d_cf2 = [t - b for t, b in zip(l3_4d, l3_4a)]

    print("=== Fig6 Verified JSON Audit ===")
    for lbl, lc, lw, rc, rw, dx in zip(dom_labels, loc_cc, loc_ws, rec_cc, rec_ws, dxv):
        print(f"  CF1a {lbl:12s}: Loc {lc:.2f}->{lw:.2f} ({lw-lc:+.2f}), Rec {rc:.2f}->{rw:.2f} ({rw-rc:+.2f}), dInstxView2={dx:+.2f}")
    print(f"  Noto Raw-100: Stage0={stage0_ref:.2f}, NoReplay={v203_no:.2f}, Paired={v204_s42:.2f} ({s42_gain:+.2f} pp), "
          f"3-seed={v204_mu:.2f}+/-{v204_sd:.2f}, retained={retained_pct:.1f}%")
    for lbl, d1, d2 in zip(dom_labels, d_cf1b, d_cf2):
        print(f"  L3 Dmg F1 {lbl:12s}: CF1b={d1:+.2f} pp, CF2={d2:+.2f} pp")

    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="white")

    # Separate GridSpecs: bottom-aligned (a) & (b); (b) rises cleanly to match (a)'s legend top; generous right margin
    gs_a = gridspec.GridSpec(1, 1, left=0.125, right=0.625, top=0.822, bottom=0.556)
    gs_b = gridspec.GridSpec(1, 1, left=0.718, right=0.972, top=0.892, bottom=0.556)
    gs_c = gridspec.GridSpec(1, 1, left=0.125, right=0.972, top=0.332, bottom=0.090)

    # =========================================================================
    # PANEL (a): Roof Separation on Fixed Foreground
    # =========================================================================
    ax_a = fig.add_subplot(gs_a[0, 0])
    y_centers = np.array([0.0, 1.0, 2.0])
    dy = 0.185

    ax_a.grid(axis="x", color=C_GRID, ls=":", lw=0.65, zorder=0)

    xlim_a = (-3.2, 132.0)
    x_div_a = 100.5
    x_sum_a = 116.5

    for yi, lc, lw, rc, rw, dx in zip(y_centers, loc_cc, loc_ws, rec_cc, rec_ws, dxv):
        y_loc = yi - dy
        ax_a.plot([lc, lw], [y_loc, y_loc], color=C_PRISM, lw=2.2, solid_capstyle="butt", zorder=3)
        ax_a.scatter([lc], [y_loc], s=30, facecolors="white", edgecolors=C_PRISM, linewidths=1.35, zorder=4)
        ax_a.scatter([lw], [y_loc], s=36, color=C_PRISM, edgecolors="white", linewidths=0.7, zorder=5)
        ax_a.text(lw + 2.0, y_loc, f"+{lw - lc:.2f} pp", ha="left", va="center",
                  fontsize=FS_SMALL, fontweight="bold", color=C_PRISM_TXT)

        y_rec = yi + dy
        ax_a.plot([rc, rw], [y_rec, y_rec], color=C_ORANGE, lw=2.2, solid_capstyle="butt", zorder=3)
        ax_a.scatter([rc], [y_rec], s=28, marker="s", facecolors="white", edgecolors=C_ORANGE, linewidths=1.30, zorder=4)
        ax_a.scatter([rw], [y_rec], s=32, marker="s", color=C_ORANGE, edgecolors="white", linewidths=0.7, zorder=5)
        ax_a.text(rw + 2.0, y_rec, f"+{rw - rc:.2f} pp", ha="left", va="center",
                  fontsize=FS_SMALL, fontweight="bold", color=C_ORANGE)

        # Clean summary column without redundant "pp" (unit moved to column header)
        ax_a.text(x_sum_a, yi, f"+{dx:.2f}", ha="center", va="center",
                  fontsize=FS_GROUP, fontweight="bold", color=C_PRISM_DK, zorder=6)

    ax_a.axvline(x_div_a, color=C_GRAY_MD, ls=":", lw=0.80, zorder=1.5)
    ax_a.text(x_sum_a, -0.50, "\u0394Inst xView2\n(pp)", ha="center", va="bottom",
              fontsize=FS_GROUP, fontweight="bold", color=C_INK, linespacing=1.28)

    ax_a.set_yticks(y_centers)
    ax_a.set_yticklabels(dom_labels, fontsize=FS_GROUP, fontweight="bold", color=C_INK)
    ax_a.tick_params(axis="y", length=0, pad=5)
    ax_a.invert_yaxis()
    ax_a.set_xlim(*xlim_a)
    ax_a.set_xticks([0, 20, 40, 60, 80])
    ax_a.set_ylim(2.50, -0.60)
    # Truncate bottom spine to Score (%) axis region so ΔInst xView2 is a clean borderless column
    ax_a.spines["bottom"].set_bounds(xlim_a[0], 85.0)
    # Strictly center "Score (%)" beneath the 0-80 tick region
    ax_a.set_xlabel("Score (%)", fontsize=FS_AXIS, labelpad=3.0)
    ax_a.xaxis.set_label_coords((40.0 - xlim_a[0]) / (xlim_a[1] - xlim_a[0]), -0.185)

    pos_a = ax_a.get_position()
    fig.text(pos_a.x0, 0.972, "(a) Roof Separation on Fixed Foreground",
             fontsize=FS_TITLE, fontweight="bold", color=C_INK, ha="left", va="top")

    cc_circ = Line2D([0], [0], ls="none", marker="o", ms=4.5, mfc="white", mec=C_PRISM, mew=1.25)
    cc_sq = Line2D([0], [0], ls="none", marker="s", ms=4.2, mfc="white", mec=C_ORANGE, mew=1.20)
    ws_circ = Line2D([0], [0], ls="none", marker="o", ms=4.5, mfc=C_PRISM, mec=C_PRISM, mew=0.8)
    ws_sq = Line2D([0], [0], ls="none", marker="s", ms=4.2, mfc=C_ORANGE, mec=C_ORANGE, mew=0.8)

    fig.legend(
        handles=[_LocMarker(), _RecMarker(), (cc_circ, cc_sq), (ws_circ, ws_sq)],
        labels=["Instance Loc. F1", "Damaged Recall", "Connected components", "Contact-seam watershed"],
        handler_map={
            _LocMarker: SingleLollipopHandler(C_PRISM, "o", ms=4.5),
            _RecMarker: SingleLollipopHandler(C_ORANGE, "s", ms=4.2),
            tuple: HandlerTuple(ndivide=None, pad=0.65),
        },
        loc="upper left", bbox_to_anchor=(pos_a.x0, 0.928),
        borderaxespad=0.0, ncol=2, frameon=False, fontsize=FS_SMALL,
        handlelength=2.1, handletextpad=0.50, columnspacing=1.50, labelspacing=0.45,
    )

    # =========================================================================
    # PANEL (b): Noto Localization Retention (taller, bottom-aligned with a, crisp white-halo error bar)
    # =========================================================================
    ax_b = fig.add_subplot(gs_b[0, 0])
    ax_b.grid(axis="y", color=C_GRID, ls=":", lw=0.65, zorder=0)

    ax_b.axhline(stage0_ref, color=C_ORANGE, ls="--", lw=1.25, zorder=2)

    xb = np.array([0.0, 1.15])
    ax_b.bar(xb[0], v203_no, width=0.52, color=C_BASE, edgecolor=C_SLATE, lw=0.80, zorder=3)
    ax_b.bar(xb[1], v204_mu, width=0.52, color=C_PRISM, edgecolor=C_PRISM_DK, lw=0.80, zorder=3)

    # White-halo error bar so +/-0.44% is unmistakably sharp against dark steel blue (color & grayscale)
    eb = ax_b.errorbar([xb[1]], [v204_mu], yerr=[v204_sd], fmt="none", ecolor="#0F172A",
                       elinewidth=1.0, capsize=3.0, capthick=1.0, zorder=6)
    halo = [pe.Stroke(linewidth=1.85, foreground="white"), pe.Normal()]
    for artist in eb[1]:
        artist.set_path_effects(halo)
    for artist in eb[2]:
        artist.set_path_effects(halo)

    # Clean non-overlapping labels with generous vertical line spacing & white mask breaking 60 grid line
    ax_b.text(xb[0], stage0_ref + 2.5, f"xBD pretraining\n({stage0_ref:.2f}%)",
              fontsize=FS_SMALL, fontweight="bold", color=C_ORANGE, ha="center", va="bottom",
              linespacing=1.26, bbox=dict(facecolor="white", edgecolor="none", pad=0.6), zorder=7)
    ax_b.text(xb[0], v203_no + 2.0, f"{v203_no:.2f}%", ha="center", va="bottom",
              fontsize=FS_SMALL, fontweight="bold", color=C_SLATE, zorder=7)
    ax_b.text(xb[1], stage0_ref + 2.5, f"{v204_mu:.2f} \u00b1 {v204_sd:.2f}%",
              ha="center", va="bottom", fontsize=FS_SMALL, fontweight="bold", color=C_PRISM_TXT, zorder=7)

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(["No Replay", "+Replay"], fontsize=FS_GROUP)
    ax_b.set_xlim(-0.58, 1.73)
    ax_b.set_ylim(0, 68)
    ax_b.set_yticks([0, 20, 40, 60])
    ax_b.set_ylabel("Instance Loc. F1 (%)", fontsize=FS_AXIS, labelpad=3.0)

    pos_b = ax_b.get_position()
    fig.text(pos_b.x0, 0.972, "(b) Noto Localization Retention",
             fontsize=FS_TITLE, fontweight="bold", color=C_INK, ha="left", va="top")

    # =========================================================================
    # PANEL (c): Classifier & Exterior-Ring Gains on Shared Masks
    # =========================================================================
    ax_c = fig.add_subplot(gs_c[0, 0])
    y_c = np.array([0.0, 1.0, 2.0])
    dy_c = 0.195

    ax_c.grid(axis="x", color=C_GRID, ls=":", lw=0.65, zorder=0)
    ax_c.axvline(0.0, color=C_INK, lw=1.05, zorder=2.5)

    for yi, d1, d2 in zip(y_c, d_cf1b, d_cf2):
        y1 = yi - dy_c
        if d1 >= 0:
            ax_c.plot([0.0, d1], [y1, y1], color=C_PRISM, lw=2.3, solid_capstyle="butt", zorder=3)
            ax_c.scatter([d1], [y1], s=42, marker="o", facecolors=C_PRISM, edgecolors="white", linewidths=0.75, zorder=5)
            ax_c.text(d1 + 0.065, y1, fmt_signed(d1),
                      ha="left", va="center", fontsize=FS_SMALL, fontweight="bold", color=C_PRISM_TXT)
        else:
            ax_c.plot([0.0, d1], [y1, y1], color=C_RED, lw=2.1, linestyle=(0, (2.4, 1.3)), solid_capstyle="butt", zorder=3)
            ax_c.scatter([d1], [y1], s=42, marker="o", facecolors="white", edgecolors=C_RED, linewidths=1.55, zorder=5)
            ax_c.text(d1 - 0.065, y1, fmt_signed(d1),
                      ha="right", va="center", fontsize=FS_SMALL, fontweight="bold", color=C_RED)

        y2 = yi + dy_c
        ax_c.plot([0.0, d2], [y2, y2], color=C_RING, lw=2.3, solid_capstyle="butt", zorder=3)
        ax_c.scatter([d2], [y2], s=38, marker="D", facecolors=C_RING, edgecolors="white", linewidths=0.75, zorder=5)
        ax_c.text(d2 + 0.065, y2, fmt_signed(d2),
                  ha="left", va="center", fontsize=FS_SMALL, fontweight="bold", color=C_RING_TXT)

    ax_c.set_yticks(y_c)
    ax_c.set_yticklabels(dom_labels, fontsize=FS_GROUP, fontweight="bold", color=C_INK)
    ax_c.tick_params(axis="y", length=0, pad=5)
    ax_c.invert_yaxis()
    ax_c.set_xlim(-1.60, 3.0)
    ax_c.set_xticks([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    ax_c.set_ylim(2.54, -0.54)
    ax_c.set_xlabel("\u0394Matched-Building Damaged F1 (pp)", fontsize=FS_AXIS, labelpad=3.0)

    pos_c = ax_c.get_position()
    fig.text(pos_c.x0, 0.440, "(c) Classifier & Exterior-Ring Gains on Shared Masks",
             fontsize=FS_TITLE, fontweight="bold", color=C_INK, ha="left", va="top")

    fig.legend(
        handles=[DualLollipopMarker(), _RingMarker()],
        labels=["Active ring \u2212 MambaBDA (+Replay) (>0 / <0)", "Active ring \u2212 Interior only"],
        handler_map={
            DualLollipopMarker: DualLollipopHandler(),
            _RingMarker: SingleLollipopHandler(C_RING, "D", ms=4.5),
        },
        loc="upper left", bbox_to_anchor=(pos_c.x0, 0.392),
        borderaxespad=0.0, ncol=2, frameon=False, fontsize=FS_SMALL,
        handlelength=4.2, handletextpad=0.55, columnspacing=2.2,
    )

    pdf_out = OUT_DIR / "Fig6_counterfactuals_and_replay.pdf"
    png_stem = OUT_DIR / "Fig6_counterfactuals_and_replay"
    fig.savefig(pdf_out, dpi=300, facecolor="white", metadata={"CreationDate": None})
    plt.close(fig)
    subprocess.run(["pdftoppm", "-png", "-r", "300", "-singlefile", str(pdf_out), str(png_stem)], check=True)
    print(f"[SAVED] {pdf_out} & {png_stem}.png (designed {W_MM}x{H_MM} mm)")


if __name__ == "__main__":
    make_fig6()

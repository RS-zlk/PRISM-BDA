"""Fig 5 (fig:main_ablation): Matched-Regime Comparison, Component Ablation & Backbone Generality (Scheme A2).

Final publication output:
  paper/figures/Fig5_main_comparison_and_ablation.{pdf,png}

Design & audit compliance:
- Exact 185.0 x 166.0 mm physical canvas; NO bbox_inches="tight"; pure whitespace hierarchy.
- Locked A2 Palette inherited from Figs. 1-4 (zero light-blue):
  * External baseline: slate gray #D2D8E0 (edge #475569)
  * PRISM-BDA / BRIGHT-Opt: steel blue #236396 (edge #164266; Panel c top w/o Parallax #16446B)
  * PRISM-BDA (active ring): exterior-ring amber gold #D88E28 (edge #9A6112)
  * Nurdagi / Panel c Swin-T & ConvNeXt-V2: teal #1E847F (Panel c fill #4F9A95)
  * Noto: warm orange #D55E00
  * Negative drop / w/o Watershed: brick red #C0392B (fill #E9A099)
- (a) 3 full-width vertical grouped bar charts (Instance Localization F1, End-to-End Damaged Recall,
      End-to-End Damaged Precision) with white-center individual seed dots (n = 3) and Nurdagi
      precision drop reference arrow (-14.1 / -13.7 pp).
- (b) Training progression (solid lines) vs. parallel exterior-ring variants (horizontal dotted
      reference lines + vertical stems; zero misleading connecting lines across parallel forks);
      clean natural-semantic X-axis labels without internal V2-x codes.
- (c) Backbone and watershed comparison on BRIGHT-Opt Inst xView2, with single-factor watershed
      drop strictly originating from PRISM (VMamba-T) w/ Parallax (58.68%) -> w/o Watershed (37.24%).
- Typography: Arial/Helvetica, panel titles 9.15 pt Bold, axis/column titles 8.15 pt, all ticks,
  data labels, legends, and annotations >= 7.15 pt; pdf.fonttype = 42; 300 dpi PNG via pdftoppm.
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
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

PROJECT = Path(__file__).resolve().parents[2]
RAW_ROOT = PROJECT / "docs/background/raw_results"
RAW_DIR = RAW_ROOT / "full_archive"
EXP06_EXP = RAW_ROOT / "exp06_p0_revision_experiments"
OUT_DIR = PROJECT / "paper/figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

W_MM, H_MM = 185.0, 166.0
FIG_W, FIG_H = W_MM / 25.4, H_MM / 25.4

# Locked A2 Palette (strictly harmonized with Figs. 1-4; zero light-blue)
C_INK = "#1E293B"
C_SLATE = "#475569"
C_GRAY_MD = "#94A3B8"
C_GRID = "#E5E7EB"
C_RED = "#C0392B"
C_RED_FILL = "#E9A099"

PAL_A2 = {
    "base_fill": "#D2D8E0",
    "base_edge": "#475569",
    "prism_fill": "#236396",
    "prism_edge": "#164266",
    "prism_txt": "#1B4F7A",
    "ring_fill": "#D88E28",
    "ring_edge": "#9A6112",
    "ring_txt": "#9A6112",
    "dom0": "#236396",
    "dom1": "#1E847F",
    "dom2": "#D55E00",
    "c_mid_fill": "#5B8DB8",
    "c_mid_edge": "#236396",
    "c_ref_fill": "#236396",
    "c_ref_edge": "#164266",
    "c_hi_fill": "#16446B",
    "c_hi_edge": "#0D2B45",
}

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica"],
    "mathtext.fontset": "stixsans",
    "font.size": 7.5,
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


def fmt1(v: float) -> str:
    """Standard half-up 1-decimal formatting."""
    return f"{int(v * 10 + 0.5) / 10:.1f}"


def load_a_metrics(path: Path) -> dict[str, tuple[float, float, float]]:
    d = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for dk in ["BRIGHT_Turkey_Test_All_193", "Turkey_Nurdagi_ZeroShot_114", "Japan_Noto_Clean_ZeroShot_100"]:
        l1 = d[dk]["Layer1_Localization"]
        dmg = d[dk]["Layer4_EndToEnd_Scene_BDA"]["per_class_instance"]["damaged"]
        out[dk] = (float(l1["inst_f1_rq"]), float(dmg["recall"]), float(dmg["precision"]))
    return out


def load_xview2_3dom(path: Path) -> list[float]:
    d = json.loads(path.read_text(encoding="utf-8"))
    return [
        float(d[dk]["Layer4_EndToEnd_Scene_BDA"]["inst_xview2_overall"])
        for dk in ["BRIGHT_Turkey_Test_All_193", "Turkey_Nurdagi_ZeroShot_114", "Japan_Noto_Clean_ZeroShot_100"]
    ]


def load_bright_xview2(path: Path) -> float:
    d = json.loads(path.read_text(encoding="utf-8"))
    return float(d["BRIGHT_Turkey_Test_All_193"]["Layer4_EndToEnd_Scene_BDA"]["inst_xview2_overall"])


def make_fig5() -> None:
    # ---- Panel (a) data ----
    m_mb = load_a_metrics(EXP06_EXP / "p0_01_mambabda_xbdpre_replay/final_three_datasets_eval.json")
    m_s42 = load_a_metrics(RAW_DIR / "exp04_prism_v2_orthogonal/v2_04_xbdpre_la05_replay035/final_three_datasets_eval.json")
    m_s123 = load_a_metrics(RAW_DIR / "exp05_stage_c_final_baselines_and_seeds/v2_04_xbdpre_la05_replay035_seed123/final_three_datasets_eval.json")
    m_s2024 = load_a_metrics(RAW_DIR / "exp05_stage_c_final_baselines_and_seeds/v2_04_xbdpre_la05_replay035_seed2024/final_three_datasets_eval.json")
    m_4d = load_a_metrics(EXP06_EXP / "p0_04_v2_gated_fixed/final_three_datasets_eval.json")

    # ---- Panel (b) data ----
    traj_specs = [
        ("Base", RAW_DIR / "exp04_prism_v2_orthogonal/v2_01_imagenet_base/final_three_datasets_eval.json"),
        ("+Logit", RAW_DIR / "exp04_prism_v2_orthogonal/v2_02_imagenet_la05/final_three_datasets_eval.json"),
        ("+xBD-Pre", RAW_DIR / "exp04_prism_v2_orthogonal/v2_03_xbdpre_la05_noreplay/final_three_datasets_eval.json"),
        ("+Replay", RAW_DIR / "exp04_prism_v2_orthogonal/v2_04_xbdpre_la05_replay035/final_three_datasets_eval.json"),
    ]
    v2_traj = np.array([load_xview2_3dom(p) for _, p in traj_specs])
    v2_4a = load_xview2_3dom(EXP06_EXP / "p0_02_v2_wo_extring/final_three_datasets_eval.json")
    v2_4d = load_xview2_3dom(EXP06_EXP / "p0_04_v2_gated_fixed/final_three_datasets_eval.json")

    # ---- Panel (c) data ----
    v1_bars = [
        ("ChangeOS-R50", load_bright_xview2(RAW_DIR / "exp05_stage_c_final_baselines_and_seeds/changeos_r50/final_three_datasets_eval.json"), "base"),
        ("DamFormer-PVTv2", load_bright_xview2(RAW_DIR / "exp05_stage_c_final_baselines_and_seeds/damformer_pvtv2_b2/final_three_datasets_eval.json"), "base"),
        ("MambaBDA-Tiny", load_bright_xview2(RAW_DIR / "exp01_vmamba_flagship_vs_mambabda/mambabda_tiny/final_three_datasets_eval.json"), "base"),
        ("PRISM-BDA (Swin-T)", load_bright_xview2(RAW_DIR / "exp02_cross_backbone_and_ablations/prism_swin_tiny/final_three_datasets_eval.json"), "mid"),
        ("PRISM-BDA (ConvNeXt-V2)", load_bright_xview2(RAW_DIR / "exp02_cross_backbone_and_ablations/prism_convnextv2_tiny/final_three_datasets_eval.json"), "mid"),
        ("PRISM-BDA (VMamba-T)\nw/o Parallax", load_bright_xview2(RAW_DIR / "exp02_cross_backbone_and_ablations/ablation_wo_parallax/final_three_datasets_eval.json"), "hi"),
        ("PRISM-BDA (VMamba-T)\nw/ Parallax", load_bright_xview2(RAW_DIR / "exp01_vmamba_flagship_vs_mambabda/prism_vmamba_tiny/final_three_datasets_eval.json"), "ref"),
        ("PRISM-BDA (VMamba-T)\nw/o Watershed", load_bright_xview2(RAW_DIR / "exp02_cross_backbone_and_ablations/ablation_wo_watershed/final_three_datasets_eval.json"), "drop"),
    ]
    ws_drop = v1_bars[7][1] - v1_bars[6][1]
    assert abs(v1_bars[6][1] - 58.68) < 0.01 and abs(v1_bars[7][1] - 37.24) < 0.01
    assert abs(ws_drop - (-21.44)) < 0.01

    print("=== Fig5 A2 Audit ===")
    for (lbl, _), row in zip(traj_specs, v2_traj):
        print(f"  Panel(b) {lbl:10s}: BR={row[0]:.2f}, NU={row[1]:.2f}, NO={row[2]:.2f}")
    print(f"  Panel(b) Interior  : BR={v2_4a[0]:.2f}, NU={v2_4a[1]:.2f}, NO={v2_4a[2]:.2f}")
    print(f"  Panel(b) ActiveRing: BR={v2_4d[0]:.2f}, NU={v2_4d[1]:.2f}, NO={v2_4d[2]:.2f}")
    print(f"  Panel(c) Single-factor watershed drop (58.68 -> 37.24): {ws_drop:+.2f} pp")

    pal = PAL_A2
    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="white")
    gs_a = gridspec.GridSpec(
        1, 3, left=0.068, right=0.985, top=0.848, bottom=0.495, wspace=0.18,
    )
    gs_bot = gridspec.GridSpec(
        1, 2, left=0.068, right=0.985, top=0.404, bottom=0.068,
        width_ratios=[1.12, 0.96], wspace=0.49,
    )

    # =========================================================================
    # PANEL (a): 3 Full-Width Vertical Grouped Bar Charts
    # =========================================================================
    domains = [
        ("BRIGHT_Turkey_Test_All_193", "BRIGHT-Opt\nIn-domain"),
        ("Turkey_Nurdagi_ZeroShot_114", "Nurdagi\nCross-source"),
        ("Japan_Noto_Clean_ZeroShot_100", "Noto\nCross-country"),
    ]
    col_specs = [
        (0, "Instance Localization F1 (%)", (0, 93), [0, 20, 40, 60, 80]),
        (1, "End-to-End Damaged Recall (%)", (0, 54), [0, 10, 20, 30, 40, 50]),
        (2, "End-to-End Damaged Precision (%)", (0, 62), [0, 10, 20, 30, 40, 50, 60]),
    ]

    x = np.array([0.0, 1.18, 2.36])
    bw = 0.305
    seed_dx = [-0.045, 0.0, 0.045]

    for ci, (m_idx, col_title, ylim, yticks) in enumerate(col_specs):
        ax = fig.add_subplot(gs_a[0, ci])
        ax.grid(axis="y", color=C_GRID, ls=":", lw=0.65, zorder=0)

        mb_vals, mu_vals, sd_vals, rd_vals, all_seeds = [], [], [], [], []
        for dk, _ in domains:
            v_mb = m_mb[dk][m_idx]
            seeds = [m_s42[dk][m_idx], m_s123[dk][m_idx], m_s2024[dk][m_idx]]
            mb_vals.append(v_mb)
            mu_vals.append(statistics.mean(seeds))
            sd_vals.append(statistics.stdev(seeds))
            rd_vals.append(m_4d[dk][m_idx])
            all_seeds.append(seeds)

        ax.bar(x - bw, mb_vals, width=bw * 0.86, color=pal["base_fill"], edgecolor=pal["base_edge"], linewidth=0.72, zorder=3)
        ax.bar(x, mu_vals, width=bw * 0.86, color=pal["prism_fill"], edgecolor=pal["prism_edge"], linewidth=0.72, zorder=3)
        ax.bar(x + bw, rd_vals, width=bw * 0.86, color=pal["ring_fill"], edgecolor=pal["ring_edge"], linewidth=0.72, zorder=3)

        ax.errorbar(x, mu_vals, yerr=sd_vals, fmt="none", ecolor="#0F172A", elinewidth=0.95, capsize=2.0, zorder=5)
        for xi, seeds in enumerate(all_seeds):
            ax.scatter([x[xi] + dx for dx in seed_dx], seeds, s=8.5, facecolors="white",
                       edgecolors="#0F172A", linewidths=0.55, zorder=6)

        span = ylim[1] - ylim[0]
        pad = span * 0.020
        for xi in range(3):
            xc = x[xi]
            top_mu = max(mu_vals[xi] + sd_vals[xi], max(all_seeds[xi]))
            top_rd = rd_vals[xi]
            ax.text(xc - bw - 0.03, mb_vals[xi] + pad, fmt1(mb_vals[xi]), ha="center", va="bottom",
                    fontsize=7.15, color=C_SLATE)
            if abs(top_mu - top_rd) < span * 0.085:
                y_mu_lbl = max(top_mu, top_rd) + pad + span * 0.055
                ax.text(xc - 0.02, y_mu_lbl, fmt1(mu_vals[xi]), ha="center", va="bottom",
                        fontsize=7.15, fontweight="bold", color=pal["prism_txt"])
                ax.text(xc + bw + 0.03, top_rd + pad, fmt1(rd_vals[xi]), ha="center", va="bottom",
                        fontsize=7.15, fontweight="bold", color=pal["ring_txt"])
            else:
                ax.text(xc, top_mu + pad, fmt1(mu_vals[xi]), ha="center", va="bottom",
                        fontsize=7.15, fontweight="bold", color=pal["prism_txt"])
                ax.text(xc + bw + 0.02, top_rd + pad, fmt1(rd_vals[xi]), ha="center", va="bottom",
                        fontsize=7.15, fontweight="bold", color=pal["ring_txt"])

        if ci == 2:
            xc = x[1]
            y_base = mb_vals[1]
            ax.plot([xc - bw + 0.12, xc + bw + 0.13], [y_base, y_base], color=C_RED, ls="--", lw=0.85, zorder=4)
            ax.annotate("", xy=(xc + bw, rd_vals[1] + 5.8), xytext=(xc + bw, y_base - 0.5),
                        arrowprops=dict(arrowstyle="-|>", mutation_scale=8.5, color=C_RED, lw=1.05), zorder=6)
            ax.text(xc + bw * 0.48, y_base + 5.6, "\u221214.1 / \u221213.7 pp", ha="center", va="bottom",
                    fontsize=7.15, fontweight="bold", color=C_RED)

        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in domains], fontsize=7.15, linespacing=1.32)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.set_ylabel("Score (%)" if ci == 0 else "", fontsize=8.15)
        ax.set_title(col_title, fontsize=8.15, fontweight="bold", color=C_INK, pad=7)
        ax.set_xlim(-0.56, 2.94)

    fig.text(0.014, 0.982, "(a) Localization and Damage Detection with Pretraining and Replay",
             fontsize=9.15, fontweight="bold", color=C_INK, ha="left", va="top")

    leg_handles = [
        Patch(facecolor=pal["base_fill"], edgecolor=pal["base_edge"], lw=0.75, label="MambaBDA (+Replay)"),
        Patch(facecolor=pal["prism_fill"], edgecolor=pal["prism_edge"], lw=0.75, label="PRISM-BDA (3-seed mean ± SD)"),
        Patch(facecolor=pal["ring_fill"], edgecolor=pal["ring_edge"], lw=0.75, label="PRISM-BDA (active ring)"),
        Line2D([0], [0], marker="o", ms=3.5, mfc="white", mec="#0F172A", mew=0.65, ls="none", label="Individual seeds (n = 3)"),
    ]
    fig.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.52, 0.950),
               ncol=4, frameon=False, fontsize=7.15, handlelength=1.3, handletextpad=0.45, columnspacing=1.0)

    # =========================================================================
    # PANEL (b): Component Ablation & Parallel Ring Variants
    # =========================================================================
    ax_b = fig.add_subplot(gs_bot[0, 0])
    ax_b.grid(axis="y", color=C_GRID, ls=":", lw=0.65, zorder=0)

    # Pure white canvas (no gray axvspan fill); vertical dashed divider only
    ax_b.axvline(3.46, color=C_GRAY_MD, ls="--", lw=0.88, zorder=2)

    xs_main = np.array([0.0, 1.0, 2.0, 3.0])
    x_4a, x_4d = 4.05, 5.15

    dom_styles = [
        (0, "BRIGHT-Opt", pal["dom0"], "o"),
        (1, "Nurdagi", pal["dom1"], "s"),
        (2, "Noto", pal["dom2"], "^"),
    ]

    for di, dname, col, mk in dom_styles:
        ys_m = v2_traj[:, di]
        y_ref = ys_m[3]
        ax_b.plot(xs_main, ys_m, color=col, lw=2.0, marker=mk, ms=5.0, mfc=col, mec="white", mew=0.65, zorder=5, label=dname)
        ax_b.plot([3.0, 5.48], [y_ref, y_ref], color=col, lw=0.90, ls=":", alpha=0.65, zorder=3)
        ax_b.plot([x_4a, x_4a], [y_ref, v2_4a[di]], color=col, lw=1.25, alpha=0.80, zorder=4)
        ax_b.plot([x_4d, x_4d], [y_ref, v2_4d[di]], color=col, lw=1.25, alpha=0.80, zorder=4)
        ax_b.scatter([x_4a], [v2_4a[di]], s=30, marker=mk, facecolors="white", edgecolors=col, linewidths=1.3, zorder=6)
        ax_b.scatter([x_4d], [v2_4d[di]], s=36, marker="D", facecolors=col, edgecolors="white", linewidths=0.7, zorder=7)

    # Labels BRIGHT-Opt
    for idx, dy, va, fw in [(0, 2.2, "bottom", "normal"), (1, 2.2, "bottom", "normal"),
                            (2, 2.2, "bottom", "normal"), (3, 2.2, "bottom", "bold")]:
        ax_b.text(float(idx), v2_traj[idx, 0] + dy, f"{v2_traj[idx, 0]:.2f}", ha="center", va=va,
                  fontsize=7.15, fontweight=fw, color=pal["dom0"])
    ax_b.text(x_4a, v2_4a[0] - 2.6, f"{v2_4a[0]:.2f}", ha="center", va="top", fontsize=7.15, color=pal["dom0"])
    ax_b.text(x_4d, v2_4d[0] + 2.4, f"{v2_4d[0]:.2f}", ha="center", va="bottom", fontsize=7.15, fontweight="bold", color=pal["dom0"])

    # Labels Nurdagi
    ax_b.text(0.0, v2_traj[0, 1] - 2.6, f"{v2_traj[0, 1]:.2f}", ha="center", va="top", fontsize=7.15, color=pal["dom1"])
    ax_b.text(1.0, v2_traj[1, 1] - 2.6, f"{v2_traj[1, 1]:.2f}", ha="center", va="top", fontsize=7.15, color=pal["dom1"])
    ax_b.text(2.0, v2_traj[2, 1] + 2.2, f"{v2_traj[2, 1]:.2f}", ha="center", va="bottom", fontsize=7.15, color=pal["dom1"])
    ax_b.text(3.0, v2_traj[3, 1] + 2.3, f"{v2_traj[3, 1]:.2f}", ha="center", va="bottom", fontsize=7.15, fontweight="bold", color=pal["dom1"])
    ax_b.text(x_4a, v2_4a[1] - 2.6, f"{v2_4a[1]:.2f}", ha="center", va="top", fontsize=7.15, color=pal["dom1"])
    ax_b.text(x_4d, v2_4d[1] + 2.4, f"{v2_4d[1]:.2f}", ha="center", va="bottom", fontsize=7.15, fontweight="bold", color=pal["dom1"])

    # Labels Noto
    for idx in range(3):
        ax_b.text(float(idx), v2_traj[idx, 2] + 2.2, f"{v2_traj[idx, 2]:.2f}", ha="center", va="bottom",
                  fontsize=7.15, color=pal["dom2"])
    ax_b.text(3.0, v2_traj[3, 2] - 3.0, f"{v2_traj[3, 2]:.2f}", ha="center", va="top", fontsize=7.15, fontweight="bold", color=pal["dom2"])
    ax_b.text(x_4a, v2_4a[2] - 3.0, f"{v2_4a[2]:.2f}", ha="center", va="top", fontsize=7.15, color=pal["dom2"])
    ax_b.text(x_4d, v2_4d[2] - 3.0, f"{v2_4d[2]:.2f}", ha="center", va="top", fontsize=7.15, fontweight="bold", color=pal["dom2"])

    noto_replay_gain = v2_traj[3, 2] - v2_traj[2, 2]
    ax_b.text(2.52, 12.2, f"+{noto_replay_gain:.2f} pp\n(replay)", ha="center", va="top",
              fontsize=7.15, fontweight="bold", color=pal["dom2"], linespacing=1.32)

    ax_b.text(1.50, 74.2, "Training progression", ha="center", va="top", fontsize=7.15, style="italic", color=C_SLATE)
    ax_b.text(4.60, 74.2, "Parallel ring variants", ha="center", va="top", fontsize=7.15, style="italic", color=C_SLATE)

    ax_b.set_xlim(-0.45, 5.75)
    ax_b.set_ylim(2, 76.5)
    ax_b.set_xticks([0.0, 1.0, 2.0, 3.0, x_4a, x_4d])
    ax_b.set_xticklabels(
        ["Base", "+Logit", "+xBD-Pre", "+Replay", "Interior", "Active\nRing"],
        fontsize=7.15, linespacing=1.32,
    )
    ax_b.set_yticks([10, 20, 30, 40, 50, 60, 70])
    ax_b.set_ylabel("Inst xView2 Score (%)", fontsize=8.15)
    ax_b.set_title("(b) Component Ablation & Ring Variants", loc="left", pad=6, fontsize=9.15)
    ax_b.legend(loc="center left", bbox_to_anchor=(0.01, 0.59), frameon=False,
                fontsize=7.15, handlelength=1.4, handletextpad=0.4, labelspacing=0.22)

    # =========================================================================
    # PANEL (c): Backbone & Watershed Comparison
    # =========================================================================
    ax_c = fig.add_subplot(gs_bot[0, 1])
    ax_c.grid(axis="x", color=C_GRID, ls=":", lw=0.65, zorder=0)

    ys_c = np.arange(len(v1_bars), dtype=float)
    bar_colors, bar_edges = [], []
    for _, _, cat in v1_bars:
        if cat == "base":
            bar_colors.append(pal["base_fill"]); bar_edges.append(pal["base_edge"])
        elif cat == "mid":
            bar_colors.append(pal["c_mid_fill"]); bar_edges.append(pal["c_mid_edge"])
        elif cat == "hi":
            bar_colors.append(pal["c_hi_fill"]); bar_edges.append(pal["c_hi_edge"])
        elif cat == "ref":
            bar_colors.append(pal["c_ref_fill"]); bar_edges.append(pal["c_ref_edge"])
        else:
            bar_colors.append(C_RED_FILL); bar_edges.append(C_RED)

    vals_c = [v for _, v, _ in v1_bars]
    lbls_c = [nm for nm, _, _ in v1_bars]

    ax_c.barh(ys_c, vals_c, height=0.62, color=bar_colors, edgecolor=bar_edges, linewidth=0.75, zorder=3)
    ax_c.axhline(2.5, color=C_GRAY_MD, ls=":", lw=0.85, zorder=2)

    for yi, (_, val, cat) in enumerate(v1_bars):
        col_txt = C_RED if cat == "drop" else (pal["c_hi_fill"] if cat == "hi" else (pal["c_ref_fill"] if cat == "ref" else C_INK))
        fw = "bold" if cat in ("ref", "hi", "drop") else "normal"
        ax_c.text(val + 1.0, yi, f"{val:.2f}", ha="left", va="center", fontsize=7.15, fontweight=fw, color=col_txt)

    x_ref = v1_bars[6][1]
    x_drop = v1_bars[7][1]
    ax_c.plot([x_ref, x_ref], [6.31, 7.12], color=C_RED, ls="--", lw=1.0, zorder=5)
    ax_c.annotate(
        "", xy=(x_drop + 10.6, 7.0), xytext=(x_ref, 7.0),
        arrowprops=dict(arrowstyle="-|>", mutation_scale=10.0, color=C_RED, lw=1.3),
        zorder=6,
    )
    ax_c.text(0.5 * (x_drop + 10.6 + x_ref), 7.38, f"\u2212{abs(ws_drop):.2f} pp",
              ha="center", va="top", fontsize=7.15, fontweight="bold", color=C_RED)

    ax_c.text(71.5, 1.0, "External baselines\n(80 epochs, ImageNet)", ha="right", va="center",
              fontsize=7.15, style="italic", color=C_SLATE, linespacing=1.32)

    ax_c.set_yticks(ys_c)
    ax_c.set_yticklabels(lbls_c, fontsize=7.15, linespacing=1.18)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0, 72)
    ax_c.set_xticks([0, 20, 40, 60])
    ax_c.set_ylim(7.92, -0.55)
    ax_c.set_xlabel("BRIGHT-Opt Inst xView2 (%)", fontsize=8.15)
    ax_c.set_title("(c) Backbone & Watershed Comparison", loc="left", pad=6, fontsize=9.15)

    pdf_out = OUT_DIR / "Fig5_main_comparison_and_ablation.pdf"
    png_stem = OUT_DIR / "Fig5_main_comparison_and_ablation"
    fig.savefig(pdf_out, dpi=300, facecolor="white", metadata={"CreationDate": None})
    plt.close(fig)
    subprocess.run(["pdftoppm", "-png", "-r", "300", "-singlefile", str(pdf_out), str(png_stem)], check=True)
    print(f"[SAVED] {pdf_out} & {png_stem}.png (designed {W_MM}x{H_MM} mm)")


if __name__ == "__main__":
    make_fig5()

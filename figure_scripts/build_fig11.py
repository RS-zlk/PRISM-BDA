"""Final Fig 11 (fig:diagnostics): Two Methodological Diagnostics (Balanced 2x2 Swiss-Grid Layout).

Final manuscript output:
  paper/figures/Fig11_diagnostics_parallax_and_gate.{pdf,png}

Strict print & scientific standards:
- Exact 185.0 x 124.0 mm physical canvas; NO bbox_inches="tight"; pure white backgrounds.
- Balanced 2x2 Swiss-grid alignment:
  * Top row — Unsupervised Parallax Alignment:
    (a) Damage-cue wash-out (Nurdagi): Pre-event & Post-event 192x192 px pair (320 dpi)
        with gentle 20% magenta tint on Post-event true footprint, yellow dashed shifted sample,
        and shift arrow (5.85 px; damage probability: 0.601 -> 0.450; local crop scale bar omitted
        uniformly with Figs. 7, 8, and 10b).
    (b) Estimated shift distribution: widened 74.0 mm boxplot bottom-aligned with (a),
        hatched Damaged boxes for grayscale clarity, significance brackets with exact ratios and
        two-sided Mann-Whitney p-values (BRIGHT-Opt 1.59x, n=15,867/829; Nurdagi 1.62x, n=3,463/686).
  * Bottom row — Exterior-Ring Residual Gate:
    Shared centered single-line 2-item legend ('Active ring (alpha_0 = 0.1)' vs. 'Zero-init (3 seeds)').
    (c1) Exterior-ring gate trajectories (45 epochs, 4 metrics_history.jsonl runs, matching markers).
    (c2) Best-epoch channel CDF (256 channels, pure white background with vertical dashed boundaries
         highlighting zero-overlap gap 0.044-0.094, aligned baseline X-axis label).
- Arial/Helvetica; clean 5-tier typography [6.65, 7.15, 7.60, 8.15, 9.15] pt (embedded normal
  >= 7.095 pt, explicit sub/superscripts >= 6.598 pt); pdf.fonttype = 42; 300 dpi PNG via pdftoppm.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from scipy.ndimage import shift as ndi_shift
from scipy.stats import mannwhitneyu

PROJECT = Path(__file__).resolve().parents[2]
ASSETS_DIR = PROJECT / "paper/assets"
STAGE_B_DIR = ASSETS_DIR / "stage_b"
RAW_ROOT = PROJECT / "docs/background/raw_results"
OUT_DIR = PROJECT / "paper/figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Exact 185.0 x 124.0 mm canvas (NO bbox_inches="tight")
W_MM, H_MM = 185.0, 124.0
FIG_W, FIG_H = W_MM / 25.4, H_MM / 25.4

# Unified A2 Harmonized Palette
C_TEAL = "#1E847F"
C_ORANGE = "#D55E00"
C_MAGENTA = "#C51B7D"
C_RING = "#D88E28"
C_RING_DK = "#9A6112"
C_PRISM = "#236396"
C_PRISM_TXT = "#1B4F7A"
C_INK = "#1E293B"
C_SUB = "#334155"
C_GRAY_DK = "#475569"
C_GRAY_MD = "#94A3B8"
C_GRID = "#E5E7EB"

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


def read_gate_history(rel_path: str) -> tuple[list[int], list[float], int, float]:
    recs = [json.loads(line) for line in (RAW_ROOT / rel_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    eps, vals = [], []
    best_ep, best_val, best_alpha = -1, -1.0, 0.0
    for r in recs:
        if "ctx_alpha_abs_mean" in r and r["ctx_alpha_abs_mean"] is not None:
            ep = int(r["epoch"])
            a = float(r["ctx_alpha_abs_mean"])
            eps.append(ep)
            vals.append(a)
            v = r.get("val_inst_xview2_overall")
            if v is not None and float(v) > best_val:
                best_val = float(v)
                best_ep = ep
                best_alpha = a
    return eps, vals, best_ep, best_alpha


def draw_ratio_p_bracket(
    ax: plt.Axes, x1: float, x2: float, y_brk: float, ratio: float, p_val: float
) -> None:
    """Draw a clean significance bracket with bold ratio + tightly kerned 6.65 pt superscript p-value."""
    h_tick = 0.14
    ax.plot([x1, x1, x2, x2], [y_brk - h_tick, y_brk, y_brk, y_brk - h_tick],
            color=C_GRAY_DK, lw=0.75, zorder=5)
    xm = 0.5 * (x1 + x2)
    exp = int(np.floor(np.log10(p_val)))
    mant = p_val / (10.0 ** exp)
    exp_str = f"\u2212{abs(exp)}"
    y_txt = y_brk + 0.12
    # Precisely centered total width (~72.5 pt) around bracket midpoint xm
    ax.annotate(
        f"{ratio:.2f}\u00d7", xy=(xm, y_txt), xycoords="data",
        xytext=(-36.2, 0.0), textcoords="offset points",
        ha="left", va="baseline", fontsize=7.15, fontweight="bold", color=C_ORANGE, zorder=6,
    )
    ax.annotate(
        f"(p = {mant:.1f}\u00d710", xy=(xm, y_txt), xycoords="data",
        xytext=(-15.4, 0.0), textcoords="offset points",
        ha="left", va="baseline", fontsize=7.15, color=C_GRAY_DK, zorder=6,
    )
    ax.annotate(
        exp_str, xy=(xm, y_txt), xycoords="data",
        xytext=(21.7, 2.7), textcoords="offset points",
        ha="left", va="baseline", fontsize=6.65, color=C_GRAY_DK, zorder=6,
    )
    ax.annotate(
        ")", xy=(xm, y_txt), xycoords="data",
        xytext=(33.4, 0.0), textcoords="offset points",
        ha="left", va="baseline", fontsize=7.15, color=C_GRAY_DK, zorder=6,
    )


def make_fig11() -> None:
    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="white")

    # =========================================================================
    # GLOBAL 2x2 SWISS-GRID RULERS (exact mm, >=2.2 mm safe margins all around)
    # =========================================================================
    X_L_TITLE = 2.60
    X_L_END = 85.80         # Right edge of Panel (a) tiles AND Panel (c1) plot
    X_R_TITLE = 95.00       # Left edge of Panel (b) & (c2) titles
    X_R_START = 107.60      # Left spine of Panel (b) AND Panel (c2)
    X_R_END = 181.60        # Right edge of Panel (b) AND Panel (c2) -> exact 74.0 mm plot width
    X_C1_START = 14.20      # Left spine of Panel (c1) -> 71.6 mm plot width (clean >=2.5 mm left margin)

    # =========================================================================
    # ROW 1: UNSUPERVISED PARALLAX ALIGNMENT — (a) & (b)
    # =========================================================================
    # --- PANEL (a): Pre-event & Post-event Damage-Cue Wash-Out (Nurdagi) ---
    z = np.load(ASSETS_DIR / "parallax_washout_case.npz")
    gt_full = z["gt_inst_map"]
    pre_full = z["pre_rgb"]
    post_full = z["post_rgb"]
    shifts = z["shifts_px"]
    b_id = 76
    ys, xs = np.where(gt_full == b_id)
    cy, cx = int(round(ys.mean())), int(round(xs.mean()))
    sz = 192
    y0 = max(0, min(1024 - sz, cy - sz // 2))
    x0 = max(0, min(1024 - sz, cx - sz // 2))

    gt = gt_full[y0:y0 + sz, x0:x0 + sz]
    tgt = gt == b_id
    dx, dy = float(shifts[b_id - 1, 0]), float(shifts[b_id - 1, 1])
    mag = float(np.hypot(dx, dy))
    p_off = float(z["p_off"][b_id - 1])
    p_on = float(z["p_on"][b_id - 1])
    assert abs(mag - 5.85) < 0.02
    assert abs(p_off - 0.601) < 0.002 and abs(p_on - 0.450) < 0.002

    shifted_mask = ndi_shift(tgt.astype(np.float32), shift=(dy, dx), order=0) > 0.5

    pre_vis = pre_full[y0:y0 + sz, x0:x0 + sz].astype(np.float32) * 0.94
    post_vis = post_full[y0:y0 + sz, x0:x0 + sz].astype(np.float32) * 0.90
    # Gentle 20% magenta tint on Post-event true footprint so actual rubble remains clearly visible
    post_vis[tgt] = 0.80 * post_vis[tgt] + 0.20 * np.array([197, 27, 125], dtype=np.float32)

    fig.text(X_L_TITLE / W_MM, 1.0 - 2.8 / H_MM, "(a) Damage-cue wash-out (Nurdagi)",
             fontsize=9.15, fontweight="bold", color=C_INK, ha="left", va="top")
    fig.text(X_L_TITLE / W_MM, 1.0 - 7.8 / H_MM,
             f"Shift = {mag:.2f} px; damage probability: {p_off:.3f} \u2192 {p_on:.3f}",
             fontsize=7.15, color=C_GRAY_DK, ha="left", va="top")

    tile_gap_mm = 2.00
    tile_mm = (X_L_END - X_L_TITLE - tile_gap_mm) / 2.0  # 40.60 mm square each
    tile_top_mm = 15.60
    tile_bot_mm = tile_top_mm + tile_mm                   # 56.20 mm
    tile_bot_fig = 1.0 - tile_bot_mm / H_MM

    ly, lx = float(np.where(tgt)[0].mean()), float(np.where(tgt)[1].mean())

    for t_idx, (t_lbl, t_img) in enumerate([("Pre-event", pre_vis), ("Post-event", post_vis)]):
        tx0_mm = X_L_TITLE + t_idx * (tile_mm + tile_gap_mm)
        ax_t = fig.add_axes([tx0_mm / W_MM, tile_bot_fig, tile_mm / W_MM, tile_mm / H_MM])
        ax_t.imshow(np.clip(t_img, 0, 255).astype(np.uint8), interpolation="nearest")
        # Crisp true footprint outline on both Pre-event and Post-event
        ax_t.contour(tgt.astype(float), levels=[0.5], colors=["#FFFFFF"], linewidths=2.1, linestyles="-", zorder=6)
        ax_t.contour(tgt.astype(float), levels=[0.5], colors=[C_MAGENTA], linewidths=1.25, linestyles="-", zorder=7)
        if t_idx == 1:
            ax_t.contour(shifted_mask.astype(float), levels=[0.5], colors=["#0F172A"], linewidths=2.2, linestyles="-", zorder=8)
            ax_t.contour(shifted_mask.astype(float), levels=[0.5], colors=["#FDE047"], linewidths=1.30, linestyles=["--"], zorder=9)
            ax_t.annotate("", xy=(lx + dx * 3.6, ly + dy * 3.6), xytext=(lx, ly),
                          arrowprops=dict(arrowstyle="-|>", color="#0F172A", lw=2.5, mutation_scale=10.0), zorder=10)
            ax_t.annotate("", xy=(lx + dx * 3.6, ly + dy * 3.6), xytext=(lx, ly),
                          arrowprops=dict(arrowstyle="-|>", color="#FDE047", lw=1.4, mutation_scale=9.5), zorder=11)
        ax_t.set_xticks([])
        ax_t.set_yticks([])
        for sp in ax_t.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(C_GRAY_DK)
            sp.set_linewidth(0.58)
        fig.text((tx0_mm + 0.5 * tile_mm) / W_MM, 1.0 - (tile_top_mm - 1.3) / H_MM, t_lbl,
                 ha="center", va="bottom", fontsize=7.60, color=C_SUB)

    # Clean horizontal 2-item legend centered directly beneath Panel (a) tiles
    h1 = [
        Patch(fc="none", ec=C_MAGENTA, lw=1.40, label="True footprint"),
        Patch(fc="none", ec="#CA8A04", lw=1.40, ls=(0, (3.2, 1.8)), label="Shifted sample"),
    ]
    fig.legend(
        handles=h1, loc="upper center",
        bbox_to_anchor=((X_L_TITLE + X_L_END) / (2.0 * W_MM), 1.0 - (tile_bot_mm + 1.8) / H_MM),
        ncol=2, frameon=False, borderaxespad=0.0, fontsize=7.15,
        handlelength=1.55, handletextpad=0.45, columnspacing=1.60,
    )

    # --- PANEL (b): Estimated Shift Distribution (Widened to 74.0 mm, Aligned Bottom) ---
    fig.text(X_R_TITLE / W_MM, 1.0 - 2.8 / H_MM, "(b) Estimated shift distribution",
             fontsize=9.15, fontweight="bold", color=C_INK, ha="left", va="top")

    b_top_mm = 14.60
    b_bot_mm = tile_bot_mm  # Exact bottom alignment with Panel (a) tiles at 56.20 mm
    b_h_mm = b_bot_mm - b_top_mm  # 41.60 mm
    ax2 = fig.add_axes([X_R_START / W_MM, 1.0 - b_bot_mm / H_MM, (X_R_END - X_R_START) / W_MM, b_h_mm / H_MM])

    emp = json.loads((ASSETS_DIR / "parallax_17_0_empirical.json").read_text(encoding="utf-8"))
    br_int = np.asarray(emp["BRIGHT_Turkey"]["intact_norms"], dtype=float)
    br_dmg = np.asarray(emp["BRIGHT_Turkey"]["dmg_norms"], dtype=float)
    nu_int = np.asarray(emp["Turkey_Nurdagi"]["intact_norms"], dtype=float)
    nu_dmg = np.asarray(emp["Turkey_Nurdagi"]["dmg_norms"], dtype=float)
    assert len(br_int) == 15867 and len(br_dmg) == 829
    assert len(nu_int) == 3463 and len(nu_dmg) == 686

    p_br = float(mannwhitneyu(br_int, br_dmg, alternative="two-sided").pvalue)
    p_nu = float(mannwhitneyu(nu_int, nu_dmg, alternative="two-sided").pvalue)
    r_br = br_dmg.mean() / br_int.mean()
    r_nu = nu_dmg.mean() / nu_int.mean()
    assert abs(r_br - 1.59) < 0.01 and abs(r_nu - 1.62) < 0.01

    positions = [0.85, 1.65, 3.25, 4.05]
    data_box = [br_int, br_dmg, nu_int, nu_dmg]
    colors_box = [C_TEAL, C_ORANGE, C_TEAL, C_ORANGE]
    bp = ax2.boxplot(
        data_box, positions=positions, widths=0.46, patch_artist=True, showfliers=False,
        medianprops=dict(color=C_INK, lw=1.25),
        whiskerprops=dict(color=C_GRAY_DK, lw=0.82),
        capprops=dict(color=C_GRAY_DK, lw=0.82),
    )
    for idx_b, (patch, col) in enumerate(zip(bp["boxes"], colors_box)):
        patch.set_facecolor(col)
        patch.set_alpha(0.78)
        patch.set_edgecolor(C_INK)
        patch.set_linewidth(0.72)
        if idx_b % 2 == 1:
            patch.set_hatch("///")

    means = [arr.mean() for arr in data_box]
    ax2.scatter(positions, means, marker="D", s=24, color="white", edgecolor=C_INK, lw=0.90, zorder=5)

    for idx_b, (pos, m_val) in enumerate(zip(positions, means)):
        if idx_b % 2 == 0:
            ax2.text(pos - 0.30, m_val, f"{m_val:.2f}", ha="right", va="center",
                     fontsize=7.15, fontweight="bold", color=C_INK)
        else:
            ax2.text(pos + 0.30, m_val, f"{m_val:.2f}", ha="left", va="center",
                     fontsize=7.15, fontweight="bold", color=C_INK)

    draw_ratio_p_bracket(ax2, positions[0], positions[1], 4.22, r_br, p_br)
    draw_ratio_p_bracket(ax2, positions[2], positions[3], 4.58, r_nu, p_nu)

    ax2.grid(axis="y", color=C_GRID, ls=":", lw=0.65, zorder=0)
    ax2.set_xticks([1.25, 3.65])
    ax2.set_xticklabels(["BRIGHT-Opt", "Nurdagi"], fontsize=7.60, fontweight="bold", color=C_INK)
    ax2.tick_params(axis="x", pad=3.0)
    ax2.set_xlim(-0.05, 5.00)
    ax2.set_ylim(0, 5.45)
    ax2.set_yticks([0, 1, 2, 3, 4, 5])
    ax2.set_ylabel("Estimated Shift |\u0394p| (px)", fontsize=8.15, labelpad=3.0)

    h2 = [
        Patch(fc=C_TEAL, ec=C_INK, lw=0.60, alpha=0.78, label="Intact"),
        Patch(fc=C_ORANGE, ec=C_INK, lw=0.60, alpha=0.78, hatch="///", label="Damaged"),
        Line2D([0], [0], marker="D", color="none", mfc="white", mec=C_INK, mew=0.85, ms=4.3, label="Mean"),
    ]
    ax2.legend(
        handles=h2, loc="lower center", bbox_to_anchor=(0.49, 1.03), frameon=False, ncol=3,
        borderaxespad=0.0, fontsize=7.15, handlelength=1.10, handletextpad=0.35, columnspacing=1.10,
    )

    # =========================================================================
    # ROW 2: EXTERIOR-RING RESIDUAL GATE — (c1) & (c2)
    # =========================================================================
    row2_title_mm = 67.20
    fig.text(X_L_TITLE / W_MM, 1.0 - row2_title_mm / H_MM, "(c1) Exterior-ring gate trajectories",
             fontsize=9.15, fontweight="bold", color=C_INK, ha="left", va="top")
    fig.text(X_R_TITLE / W_MM, 1.0 - row2_title_mm / H_MM, "(c2) Best-epoch channel CDF",
             fontsize=9.15, fontweight="bold", color=C_INK, ha="left", va="top")

    # Cohesive single-line 2-item shared legend centered cleanly across the bottom row
    y_leg_mm = 73.50
    y_leg_fig = 1.0 - y_leg_mm / H_MM
    x_e1 = 60.1 / W_MM
    fig.add_artist(Line2D([x_e1, x_e1 + 7.5 / W_MM], [y_leg_fig, y_leg_fig], transform=fig.transFigure,
                          color=C_RING, ls="-", lw=2.0))
    fig.add_artist(Line2D([x_e1 + 3.75 / W_MM], [y_leg_fig], transform=fig.transFigure,
                          marker="D", ms=4.5, mfc=C_RING, mec=C_RING_DK, mew=0.7, ls="none"))
    fig.text(x_e1 + 9.0 / W_MM, y_leg_fig, "Active ring (\u03b1", fontsize=7.15, color=C_INK, va="center", ha="left")
    fig.text(x_e1 + 23.85 / W_MM, y_leg_fig - 0.008, "0", fontsize=6.65, color=C_INK, va="center", ha="left")
    fig.text(x_e1 + 25.25 / W_MM, y_leg_fig, " = 0.1)", fontsize=7.15, color=C_INK, va="center", ha="left")

    x_e2 = 101.5 / W_MM
    fig.add_artist(Line2D([x_e2, x_e2 + 7.5 / W_MM], [y_leg_fig, y_leg_fig], transform=fig.transFigure,
                          color=C_PRISM, ls="-", lw=1.6))
    fig.add_artist(Line2D([x_e2 + 3.75 / W_MM], [y_leg_fig], transform=fig.transFigure,
                          marker="o", ms=4.5, mfc="white", mec=C_PRISM, mew=1.05, ls="none"))
    fig.text(x_e2 + 9.0 / W_MM, y_leg_fig, "Zero-init (3 seeds)", fontsize=7.15, color=C_INK, va="center", ha="left")

    runs = [
        ("V2-4d", "exp06_p0_revision_experiments/p0_04_v2_gated_fixed/metrics_history.jsonl",
         C_RING, "-", 2.00, 1.00, "D", 4.6, 30, 0.1073, False),
        ("V2-4_s42", "full_archive/exp04_prism_v2_orthogonal/v2_04_xbdpre_la05_replay035/metrics_history.jsonl",
         C_PRISM, "-", 1.55, 1.00, "o", 4.0, 40, 0.0146, True),
        ("V2-4_s123", "full_archive/exp05_stage_c_final_baselines_and_seeds/v2_04_xbdpre_la05_replay035_seed123/metrics_history.jsonl",
         C_PRISM, "--", 1.25, 0.85, "o", 4.0, 30, 0.0132, True),
        ("V2-4_s2024", "full_archive/exp05_stage_c_final_baselines_and_seeds/v2_04_xbdpre_la05_replay035_seed2024/metrics_history.jsonl",
         C_PRISM, ":", 1.25, 0.75, "o", 4.0, 40, 0.0131, True),
    ]

    c_top_mm = 77.60
    c_bot_mm = 111.40
    c_h_mm = c_bot_mm - c_top_mm  # 33.80 mm

    # --- PANEL (c1): Gate Trajectories ---
    ax3 = fig.add_axes([X_C1_START / W_MM, 1.0 - c_bot_mm / H_MM, (X_L_END - X_C1_START) / W_MM, c_h_mm / H_MM])
    ax3.grid(color=C_GRID, ls=":", lw=0.65, zorder=0)

    for key, rel, col, ls, lw, alp, mk, ms, exp_ep, exp_a, hollow in runs:
        eps, vals, b_ep, b_a = read_gate_history(rel)
        assert len(eps) == 45
        assert b_ep == exp_ep and abs(b_a - exp_a) < 0.00015
        ax3.plot(eps, vals, color=col, ls=ls, lw=lw, alpha=alp, zorder=4)
        ax3.scatter(
            [b_ep], [b_a], s=ms**2 + 10, marker=mk,
            facecolor=("white" if hollow else col),
            edgecolor=(col if hollow else (C_RING_DK if key == "V2-4d" else "white")),
            linewidth=(1.0 if hollow else 0.8), zorder=6,
        )

    ax3.axvline(26, color=C_GRAY_MD, ls=":", lw=0.95, zorder=2)
    ax3.text(
        27.0, 0.062, "Online\nproposals",
        fontsize=7.15, color=C_GRAY_DK, ha="left", va="center", linespacing=1.30,
        bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.90), zorder=5,
    )
    ax3.annotate(
        "Active ring: 0.107",
        xy=(30, 0.1073), xytext=(12.8, 0.072),
        fontsize=7.15, fontweight="bold", color=C_RING_DK, ha="center", va="center",
        bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.90),
        arrowprops=dict(arrowstyle="-|>", color=C_RING_DK, lw=0.90, mutation_scale=8.0, shrinkA=1.8, shrinkB=3.8),
        zorder=8,
    )
    ax3.text(
        2.5, 0.032, "Zero-init: 0.013\u20130.015",
        ha="left", va="bottom", fontsize=7.15, fontweight="bold", color=C_PRISM_TXT,
        bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.90), zorder=7,
    )

    ax3.set_xlim(1, 46)
    ax3.set_ylim(0.0, 0.132)
    ax3.set_xticks([1, 10, 20, 26, 30, 40, 45])
    ax3.set_yticks([0.00, 0.04, 0.08, 0.12])
    ax3.set_xlabel("Training Epoch", fontsize=8.15, labelpad=3.0)
    ax3.set_ylabel("Mean Gate |\u03b1|", fontsize=8.15, labelpad=3.0)

    # --- PANEL (c2): Best-Epoch 256-Channel CDF (Pure White Background) ---
    ax4 = fig.add_axes([X_R_START / W_MM, 1.0 - c_bot_mm / H_MM, (X_R_END - X_R_START) / W_MM, c_h_mm / H_MM])
    ax4.grid(color=C_GRID, ls=":", lw=0.65, zorder=0)

    ca_json = json.loads((STAGE_B_DIR / "ctx_alpha_256d.json").read_text(encoding="utf-8"))
    ranges = {}
    for key, _, col, ls, lw, alp, _, _, exp_ep, exp_a, _ in runs:
        md = ca_json["models"][key]
        vals_signed = np.asarray(md["values"], dtype=np.float64)
        assert len(vals_signed) == 256 and int(md["best_epoch"]) == exp_ep
        abs_v = np.sort(np.abs(vals_signed))
        assert abs(abs_v.mean() - exp_a) < 0.00015
        ecdf_y = np.arange(1, 257, dtype=np.float64) / 256.0
        ax4.step(np.concatenate([[abs_v[0]], abs_v]), np.concatenate([[0.0], ecdf_y]),
                 where="post", color=col, ls=ls, lw=lw, alpha=alp, zorder=4)
        ranges[key] = (abs_v[0], abs_v[-1])

    dormant_max = max(bounds[1] for key, bounds in ranges.items() if key.startswith("V2-4_s"))
    activated_min = ranges["V2-4d"][0]
    assert dormant_max < activated_min
    center = 0.5 * (dormant_max + activated_min)
    for boundary in (dormant_max, activated_min):
        ax4.axvline(boundary, color=C_GRAY_MD, lw=0.80, ls="--", zorder=2)
    ax4.annotate(
        "", xy=(activated_min, 0.50), xytext=(dormant_max, 0.50),
        arrowprops=dict(arrowstyle="<->", color=C_GRAY_DK, lw=0.95, mutation_scale=8.0),
        zorder=6,
    )
    ax4.text(
        center, 0.70, "Zero overlap",
        ha="center", va="center", fontsize=7.15, fontweight="bold", color=C_INK,
        bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.92), zorder=7,
    )
    ax4.text(
        center, 0.30, f"{dormant_max:.3f}\u2013{activated_min:.3f}",
        ha="center", va="center", fontsize=7.15, color=C_GRAY_DK,
        bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.92), zorder=7,
    )

    ax4.set_xlim(0.0, 0.135)
    ax4.set_ylim(0.0, 1.04)
    ax4.set_xticks([0.00, 0.03, 0.06, 0.09, 0.12])
    ax4.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax4.set_ylabel("Cumulative Fraction", fontsize=8.15, labelpad=3.0)

    # Accurately centered X-axis label "Channel Magnitude |alpha_d|" (aligned baseline with ax3)
    xc4_fig = (X_R_START + X_R_END) / (2.0 * W_MM)
    y_xlbl_fig = 1.0 - 119.39 / H_MM
    fig.text(xc4_fig + 12.75 / W_MM, y_xlbl_fig, "Channel Magnitude |\u03b1",
             ha="right", va="baseline", fontsize=8.15, color=C_INK)
    fig.text(xc4_fig + 12.95 / W_MM, y_xlbl_fig - 0.0065, "d",
             ha="left", va="baseline", fontsize=6.65, style="italic", color=C_INK)
    fig.text(xc4_fig + 14.55 / W_MM, y_xlbl_fig, "|",
             ha="left", va="baseline", fontsize=8.15, color=C_INK)

    pdf_out = OUT_DIR / "Fig11_diagnostics_parallax_and_gate.pdf"
    png_stem = OUT_DIR / "Fig11_diagnostics_parallax_and_gate"
    png_out = OUT_DIR / "Fig11_diagnostics_parallax_and_gate.png"

    fig.savefig(pdf_out, dpi=320, facecolor="white", metadata={"CreationDate": None})
    plt.close(fig)
    subprocess.run(["pdftoppm", "-png", "-r", "300", "-singlefile", str(pdf_out), str(png_stem)], check=True)
    print(f"[SAVED] {pdf_out} & {png_out}")
    print(f"[ASSERTED] shift={mag:.2f} px ({p_off:.3f}->{p_on:.3f}); "
          f"BRIGHT {r_br:.2f}x (p={p_br:.2e}); Nurdagi {r_nu:.2f}x (p={p_nu:.2e}); "
          f"ECDF gap {dormant_max:.4f}-{activated_min:.4f}")


if __name__ == "__main__":
    make_fig11()

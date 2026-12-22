"""Supplementary Figures S1-S2 (Arial, NO bbox_inches='tight', A2 harmonized palette).

Final publication outputs:
- Fig S1 (FigS1_logit_adjustment_scores.{pdf,png}, exact 185.0 x 74.0 mm):
    Single-factor logit adjustment trade-off (Base vs. +Logit adjustment):
    Oracle damaged-building recall vs. false positives per 1,000 intact buildings across
    probability thresholds (circles mark p = 0.50) on Nurdagi & Noto.
- Fig S2 (FigS2_validation_convergence.{pdf,png}, exact 124.0 x 74.0 mm matching 0.68\\textwidth):
    Validation convergence on BRIGHT-Opt across 45-80 fine-tuning epochs comparing
    MambaBDA-Tiny (ImageNet / +Replay) against PRISM-BDA and PRISM-BDA (active ring).

Typography: Arial/Helvetica, panel titles 9.15 pt Bold, axis labels 8.15 pt, normal/tick/legend
text 7.15 pt, explicit subscripts 6.65 pt; pdf.fonttype = 42; 300 dpi PNG via pdftoppm.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

PROJECT = Path(__file__).resolve().parents[2]
RAW_ROOT = PROJECT / "docs/background/raw_results"
RAW_DIR = RAW_ROOT / "full_archive"
EXP06_AUD = RAW_ROOT / "exp06_p0_revision_audits"
EXP06_EXP = RAW_ROOT / "exp06_p0_revision_experiments"
FIG_DIR = PROJECT / "paper/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# A2 Harmonized Palette (strictly aligned with Figs. 1-11)
C_PRISM = "#236396"
C_PRISM_TXT = "#1B4F7A"
C_RING = "#D88E28"
C_RING_DK = "#9A6112"
C_GRAY_DK = "#475569"
C_GRAY_MD = "#94A3B8"
C_INK = "#1E293B"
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


def save_exact(fig: plt.Figure, stem: str, w_mm: float, h_mm: float) -> None:
    pdf_out = FIG_DIR / f"{stem}.pdf"
    png_stem = FIG_DIR / stem
    fig.savefig(pdf_out, dpi=300, facecolor="white", metadata={"CreationDate": None})
    plt.close(fig)
    subprocess.run(["pdftoppm", "-png", "-r", "300", "-singlefile", str(pdf_out), str(png_stem)], check=True)
    print(f"[SAVED] {pdf_out} & {png_stem}.png (exact {w_mm}x{h_mm} mm)")


def make_fig_s1() -> None:
    """Single-factor logit adjustment trade-off: Recall vs. FP/1,000 intact across thresholds."""
    w_mm, h_mm = 185.0, 74.0
    la = json.loads((EXP06_AUD / "v2_single_factor_la_calibration.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(w_mm / 25.4, h_mm / 25.4), facecolor="white")
    gs = gridspec.GridSpec(1, 2, left=0.082, right=0.972, top=0.805, bottom=0.175, wspace=0.165)

    panels = [
        ("Turkey_Nurdagi_114", "(a) Nurdagi", 250.0),
        ("Japan_Noto_100", "(b) Noto", 120.0),
    ]
    models = [
        ("v2_01_imagenet_base_seed42", C_GRAY_DK, "--", True),
        ("v2_02_imagenet_la05_seed42", C_PRISM, "-", False),
    ]

    for idx, (ds_key, title, xmax) in enumerate(panels):
        ax = fig.add_subplot(gs[0, idx])
        ax.grid(color=C_GRID, ls=":", lw=0.65, zorder=0)
        for m_key, col, ls, hollow in models:
            probs = np.asarray(la[m_key][ds_key]["probs"], dtype=float)
            y = np.asarray(la[m_key][ds_key]["y"], dtype=int)
            n_pos = int((y == 1).sum())
            n_neg = int((y == 0).sum())
            thrs = np.unique(np.concatenate([np.linspace(0.005, 0.995, 220), [0.50]]))
            recs, fp1k = [], []
            for t in thrs:
                pred = probs >= t
                tp = int((pred & (y == 1)).sum())
                fp = int((pred & (y == 0)).sum())
                recs.append(tp / n_pos * 100.0)
                fp1k.append(fp / n_neg * 1000.0)
            ax.plot(fp1k, recs, color=col, ls=ls, lw=1.75, zorder=3)

            pred50 = probs >= 0.50
            r50 = int((pred50 & (y == 1)).sum()) / n_pos * 100.0
            f50 = int((pred50 & (y == 0)).sum()) / n_neg * 1000.0
            ax.scatter(
                [f50], [r50], s=44,
                facecolors=("white" if hollow else col),
                edgecolors=(col if hollow else "white"),
                linewidths=(1.45 if hollow else 0.85),
                zorder=5,
            )
            # Single-line coordinate tags (zero curve crossing, zero multi-line overlap)
            if idx == 0:
                if not hollow:
                    tx, ty = 24.0, 62.0
                else:
                    tx, ty = 48.0, 22.0
            else:
                if not hollow:
                    tx, ty = 22.0, 9.2
                else:
                    tx, ty = 22.0, 2.2
            txt_col = C_PRISM_TXT if not hollow else C_GRAY_DK
            ax.annotate(
                f"({f50:.1f}, {r50:.1f}%)",
                xy=(f50, r50), xytext=(tx, ty),
                fontsize=7.15, fontweight="bold", color=txt_col,
                va="center", ha="left",
                arrowprops=dict(arrowstyle="-|>", color=col, lw=0.85, mutation_scale=7.5, shrinkA=2.0, shrinkB=3.8),
                zorder=6,
            )

        ax.set_xlim(-xmax * 0.02, xmax)
        ax.set_ylim(0, 82 if idx == 0 else 48)
        ax.set_xlabel("Oracle False Positives per 1,000 Intact Buildings", fontsize=8.15)
        if idx == 0:
            ax.set_ylabel("Oracle Damaged-Building Recall (%)", fontsize=8.15)
        ax.set_title(title, loc="left", pad=7, fontsize=9.15)

    # Strictly centered top legend above the two-panel body (center x = 0.527)
    # Uniform 7.15 pt normal text + 6.65 pt explicit 'LA' subscript
    y_leg = 0.942
    # Entry 1: Base (tau_LA = 0)
    x1 = 0.215
    fig.add_artist(mpl.lines.Line2D([x1, x1 + 0.042], [y_leg, y_leg], transform=fig.transFigure,
                                    color=C_GRAY_DK, ls="--", lw=1.75))
    fig.add_artist(mpl.lines.Line2D([x1 + 0.021], [y_leg], transform=fig.transFigure,
                                    marker="o", ms=5.0, mfc="white", mec=C_GRAY_DK, mew=1.35, ls="none"))
    fig.text(x1 + 0.050, y_leg, "Base (", fontsize=7.15, color=C_INK, va="center", ha="left")
    fig.text(x1 + 0.090, y_leg, "\u03c4", fontsize=7.15, style="italic", color=C_INK, va="center", ha="left")
    fig.text(x1 + 0.097, y_leg - 0.015, "LA", fontsize=6.65, color=C_INK, va="center", ha="left")
    fig.text(x1 + 0.115, y_leg, " = 0)", fontsize=7.15, color=C_INK, va="center", ha="left")

    # Entry 2: +Logit adjustment (tau_LA = 0.5)
    x2 = 0.415
    fig.add_artist(mpl.lines.Line2D([x2, x2 + 0.042], [y_leg, y_leg], transform=fig.transFigure,
                                    color=C_PRISM, ls="-", lw=1.75))
    fig.add_artist(mpl.lines.Line2D([x2 + 0.021], [y_leg], transform=fig.transFigure,
                                    marker="o", ms=5.2, mfc=C_PRISM, mec="white", mew=0.75, ls="none"))
    fig.text(x2 + 0.050, y_leg, "+Logit adjustment (", fontsize=7.15, color=C_INK, va="center", ha="left")
    fig.text(x2 + 0.1675, y_leg, "\u03c4", fontsize=7.15, style="italic", color=C_INK, va="center", ha="left")
    fig.text(x2 + 0.1745, y_leg - 0.015, "LA", fontsize=6.65, color=C_INK, va="center", ha="left")
    fig.text(x2 + 0.1925, y_leg, " = 0.5)", fontsize=7.15, color=C_INK, va="center", ha="left")

    # Entry 3: Circles: p = 0.50 (replaces 4 repeated p=0.50 annotations)
    x3 = 0.700
    fig.add_artist(mpl.lines.Line2D([x3], [y_leg], transform=fig.transFigure,
                                    marker="o", ms=4.8, mfc="white", mec=C_GRAY_DK, mew=1.3, ls="none"))
    fig.add_artist(mpl.lines.Line2D([x3 + 0.018], [y_leg], transform=fig.transFigure,
                                    marker="o", ms=5.0, mfc=C_PRISM, mec="white", mew=0.75, ls="none"))
    fig.text(x3 + 0.032, y_leg, "p = 0.50 threshold", fontsize=7.15, color=C_GRAY_DK, va="center", ha="left")

    save_exact(fig, "FigS1_logit_adjustment_scores", w_mm, h_mm)


def make_fig_s2() -> None:
    """Validation convergence on BRIGHT-Opt across 45-80 fine-tuning epochs (124.0 x 74.0 mm)."""
    w_mm, h_mm = 124.0, 74.0
    fig = plt.figure(figsize=(w_mm / 25.4, h_mm / 25.4), facecolor="white")
    ax1 = fig.add_axes([0.135, 0.170, 0.835, 0.790])

    def read_hist(path: Path):
        eps, vals = [], []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if "val_inst_xview2_overall" in rec:
                eps.append(int(rec["epoch"]))
                vals.append(float(rec["val_inst_xview2_overall"]))
        return eps, vals

    ep_mb_in, v_mb_in = read_hist(RAW_DIR / "exp01_vmamba_flagship_vs_mambabda/mambabda_tiny/metrics_history.jsonl")
    ep_mb_xbd, v_mb_xbd = read_hist(EXP06_EXP / "p0_01_mambabda_xbdpre_replay/metrics_history.jsonl")
    ep_v24, v_v24 = read_hist(RAW_DIR / "exp04_prism_v2_orthogonal/v2_04_xbdpre_la05_replay035/metrics_history.jsonl")
    ep_p04, v_p04 = read_hist(EXP06_EXP / "p0_04_v2_gated_fixed/metrics_history.jsonl")

    ax1.grid(axis="y", color=C_GRID, ls=":", lw=0.65, zorder=0)
    ax1.axvline(25, color=C_GRAY_MD, ls=":", lw=1.0, zorder=1)
    ax1.plot(ep_mb_in, v_mb_in, color=C_GRAY_MD, lw=1.45, marker="o", ms=3.2,
             mfc="white", mec=C_GRAY_MD, mew=0.9, label="MambaBDA-Tiny (ImageNet)")
    ax1.plot(ep_mb_xbd, v_mb_xbd, color=C_GRAY_DK, lw=1.55, marker="^", ms=3.5,
             mfc=C_GRAY_DK, mec="white", mew=0.45, label="MambaBDA-Tiny (+Replay)")
    ax1.plot(ep_v24, v_v24, color=C_PRISM, lw=1.85, marker="s", ms=3.4,
             mfc=C_PRISM, mec="white", mew=0.45, label="PRISM-BDA")
    ax1.plot(ep_p04, v_p04, color=C_RING, lw=1.70, ls="--", marker="D", ms=3.2,
             mfc=C_RING, mec=C_RING_DK, mew=0.55, label="PRISM-BDA (active ring)")

    ax1.text(12.5, 65.0, "Ground-truth proposals", ha="center", va="center", fontsize=7.15, color=C_GRAY_DK)
    ax1.text(44.0, 65.0, "Online proposals", ha="center", va="center", fontsize=7.15, color=C_GRAY_DK)

    ax1.set_xlim(0, 82)
    ax1.set_ylim(22, 68)
    ax1.set_xlabel("Fine-Tuning Epoch", fontsize=8.15)
    ax1.set_ylabel("Validation Building-Level xView2 (%)", fontsize=8.15)
    ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.56), frameon=False, fontsize=7.15,
               handlelength=1.60, handletextpad=0.48, labelspacing=0.38)

    save_exact(fig, "FigS2_validation_convergence", w_mm, h_mm)


if __name__ == "__main__":
    make_fig_s1()
    make_fig_s2()

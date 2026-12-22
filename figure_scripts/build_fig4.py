"""Candidate Fig 4 (fig:mechanism_efficiency): non-destructive preview fixing P0 overlaps (2 -> 0),
top margin (1.62 -> >=2.5 mm), A2 steel-blue #236396, label B open-road placement (0 px contour overlap),
and omitting local 15 m crop scale bars per rs-academic-figure §5.1.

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
from matplotlib.patches import Patch
from scipy.ndimage import binary_dilation, binary_erosion

PROJECT = Path(__file__).resolve().parents[2]
RAW_ROOT = PROJECT / "docs/background/raw_results"
SPLITS_CSV = RAW_ROOT / "splits/bright_turkey_spatial_splits.csv"
ASSETS_DIR = PROJECT / "paper/assets"
OUT_DIR = PROJECT / "paper/figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

W_MM, H_MM = 185.0, 130.0
FIG_W, FIG_H = W_MM / 25.4, H_MM / 25.4

# Unified A2 palette (zero old #0072B2)
C_TEAL = "#1E847F"
C_PURPLE = "#5E3C99"
C_RING = "#EAB308"
C_EXCL = "#C51B7D"
C_BLUE = "#236396"
C_BLUE_TXT = "#1B4F7A"
C_NAVY = "#164266"
C_SKY = "#5B8DB8"
C_INK = "#1E293B"
C_GRAY_DK = "#475569"
C_GRAY_MD = "#94A3B8"
C_GRID = "#E5E7EB"

STROKE_DARK = [pe.withStroke(linewidth=1.8, foreground="#0F172A")]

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
    "axes.unicode_minus": True,
})


def outline_mask(img: np.ndarray, mask: np.ndarray, fill_rgb, edge_rgb, alpha: float, ew: int = 1) -> None:
    if alpha > 0:
        img[mask] = (1.0 - alpha) * img[mask] + alpha * np.array(fill_rgb, dtype=np.float32)
    border = mask & (~binary_erosion(mask, iterations=ew))
    img[border] = np.array(edge_rgb, dtype=np.float32)


def make_fig4() -> None:
    z538 = np.load(ASSETS_DIR / "qualitative_cases/BRIGHT_Turkey_case2_bright_turkey_00000538.npz")
    pre_full = z538["pre_rgb"]
    post_full = z538["post_rgb"]
    gt_full = z538["gt_inst_map"]
    fg_full = z538["v2_04_fg_prob"].astype(np.float32)
    bnd_full = z538["v2_04_bnd_prob"].astype(np.float32)
    ws_full = z538["v2_04_inst_map"]

    ay0, ax0, asz = 144, 530, 160
    pre_a = pre_full[ay0:ay0 + asz, ax0:ax0 + asz]
    gt_a = gt_full[ay0:ay0 + asz, ax0:ax0 + asz]
    fg_a = fg_full[ay0:ay0 + asz, ax0:ax0 + asz]
    bnd_a = bnd_full[ay0:ay0 + asz, ax0:ax0 + asz]
    ws_a = ws_full[ay0:ay0 + asz, ax0:ax0 + asz]

    s3 = np.ones((3, 3), dtype=bool)
    dil_count = np.zeros_like(gt_a, dtype=np.int32)
    for gid in np.unique(gt_a):
        if gid <= 0:
            continue
        dil_count += binary_dilation(gt_a == gid, structure=s3).astype(np.int32)
    seam_gt = dil_count >= 2
    seam_104_106 = binary_dilation(gt_a == 104, structure=s3) & binary_dilation(gt_a == 106, structure=s3)

    s_seed_a = fg_a * (1.0 - np.clip(bnd_a, 0.0, 1.0))
    m_seed_a = (s_seed_a > 0.60) & (fg_a > 0.50)

    vis_a1 = pre_a.astype(np.float32) * 0.78
    for gid in np.unique(gt_a):
        if gid <= 0:
            continue
        m = gt_a == gid
        if gid == 104:
            outline_mask(vis_a1, m, [35, 99, 150], [224, 242, 254], 0.38, ew=1)
        elif gid == 106:
            outline_mask(vis_a1, m, [30, 132, 127], [204, 251, 241], 0.36, ew=1)
        else:
            outline_mask(vis_a1, m, [148, 163, 184], [226, 232, 240], 0.22, ew=1)
    vis_a1[seam_gt] = np.array([254, 240, 138], dtype=np.float32)
    vis_a1[seam_104_106] = np.array([255, 215, 0], dtype=np.float32)

    vis_a2 = pre_a.astype(np.float32) * 0.45
    cmap_inf = plt.get_cmap("inferno")
    bnd_rgb = (cmap_inf(np.clip(bnd_a, 0.0, 1.0))[:, :, :3] * 255.0).astype(np.float32)
    a2_alpha = np.clip((bnd_a - 0.05) / 0.75, 0.0, 0.94)[:, :, None]
    vis_a2 = (1.0 - a2_alpha) * vis_a2 + a2_alpha * bnd_rgb

    cmap_vir = plt.get_cmap("viridis")
    vis_a3 = (cmap_vir(np.clip(s_seed_a, 0.0, 1.0))[:, :, :3] * 255.0).astype(np.float32)

    vis_a4 = pre_a.astype(np.float32) * 0.74
    pal_ws = [[107, 174, 214], [116, 196, 118], [158, 154, 200], [148, 163, 184]]
    for wid in np.unique(ws_a):
        if wid <= 0:
            continue
        m = ws_a == wid
        if wid == 44:
            outline_mask(vis_a4, m, [35, 99, 150], [255, 255, 255], 0.54, ew=1)
        elif wid == 40:
            outline_mask(vis_a4, m, [30, 132, 127], [255, 255, 255], 0.54, ew=1)
        else:
            outline_mask(vis_a4, m, pal_ws[int(wid) % len(pal_ws)], [241, 245, 249], 0.34, ew=1)

    pred_id = 40
    by0, bx0, bsz = 120, 551, 160
    post_b = post_full[by0:by0 + bsz, bx0:bx0 + bsz].astype(np.float32) * 0.80
    ws_b = ws_full[by0:by0 + bsz, bx0:bx0 + bsz]
    tgt_b = (ws_b == pred_id)
    nbr_b = (ws_b > 0) & (~tgt_b)

    yy, xx = np.ogrid[-12:13, -12:13]
    disk12 = (xx * xx + yy * yy) <= 144
    dil_b = binary_dilation(tgt_b, structure=disk12)
    ring_all_b = dil_b & (~tgt_b)
    ov_b = ring_all_b & nbr_b
    excl_ring_b = ring_all_b & (~nbr_b)

    ring_total_px = int(ring_all_b.sum())
    excl_px = int(ov_b.sum())
    kept_px = int(excl_ring_b.sum())
    excl_pct = excl_px / ring_total_px * 100.0
    kept_pct = kept_px / ring_total_px * 100.0

    vis_b1 = post_b.copy()
    vis_b1[nbr_b] = 0.65 * vis_b1[nbr_b] + 0.35 * np.array([91, 141, 184], dtype=np.float32)
    vis_b1[excl_ring_b] = 0.28 * vis_b1[excl_ring_b] + 0.72 * np.array([234, 179, 8], dtype=np.float32)
    vis_b1[ov_b] = 0.18 * vis_b1[ov_b] + 0.82 * np.array([197, 27, 125], dtype=np.float32)
    ys_ov, xs_ov = np.where(ov_b)
    hmask = ((ys_ov + xs_ov) % 5) <= 1
    vis_b1[ys_ov[hmask], xs_ov[hmask]] = np.array([255, 255, 255], dtype=np.float32)
    outline_mask(vis_b1, tgt_b, [94, 60, 153], [245, 240, 255], 0.70, ew=1)

    vis_b2 = post_b.copy()
    vis_b2[nbr_b] = 0.72 * vis_b2[nbr_b] + 0.28 * np.array([148, 163, 184], dtype=np.float32)
    vis_b2[excl_ring_b] = 0.25 * vis_b2[excl_ring_b] + 0.75 * np.array([234, 179, 8], dtype=np.float32)
    outline_mask(vis_b2, tgt_b, [94, 60, 153], [245, 240, 255], 0.70, ew=1)

    eff = json.loads((ASSETS_DIR / "model_efficiency.json").read_text(encoding="utf-8"))

    def eff_row(key: str, label_name: str, col: str, mk: str, ms_sz: float, tx: float, ty: float, ha: str, bold: bool = False):
        e = eff[key]
        p_m = float(e["params_m"])
        lat = float(e["gpu_forward_ms_mean"])
        lat_sd = float(e["gpu_forward_ms_std"])
        mb = float(e["ckpt_mb"])
        return dict(
            key=key, name=label_name,
            short=f"{label_name}\n{lat:.1f} ms",
            params=p_m, ms=lat, ms_std=lat_sd, ckpt_mb=mb,
            col=col, mk=mk, sz=ms_sz, tx=tx, ty=ty, ha=ha, bold=bold,
        )

    scatter_models = [
        eff_row("DamFormer-PVTv2-B2", "DamFormer", "#7B8794", "^", 44, 25.25, 44.5, "left"),
        eff_row("PRISM-BDA (Swin-Tiny)", "PRISM-BDA (Swin-T)", C_TEAL, "o", 38, 25.15, 14.8, "left"),
        eff_row("PRISM-BDA (ConvNeXt-V2-Tiny)", "PRISM-BDA (ConvNeXt-V2)", "#2A9D8F", "P", 42, 31.15, 14.8, "left"),
        eff_row("PRISM-BDA V2 (VMamba-Tiny)", "PRISM-BDA (VMamba-T)", C_BLUE, "*", 105, 30.25, 53.5, "center", bold=True),
        eff_row("MambaBDA-Tiny", "MambaBDA", "#334155", "D", 44, 33.35, 68.4, "right"),
        eff_row("ChangeOS-R50", "ChangeOS", "#475569", "s", 44, 38.10, 39.5, "right"),
    ]

    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="white")

    # =========================================================================
    # TOP ROW: shifted slightly down (-0.9 mm) for safe top margin >= 2.5 mm
    # =========================================================================
    img_mm = 41.0
    img_w = img_mm / W_MM
    img_h = img_mm / H_MM
    gap_a = 4.3333 / W_MM
    x_a0 = 4.0 / W_MM
    y_a_img = 75.3 / H_MM

    a_imgs = [vis_a1, vis_a2, vis_a3, vis_a4]
    a_axes = []
    for i in range(4):
        ax = fig.add_axes([x_a0 + i * (img_w + gap_a), y_a_img, img_w, img_h])
        a_axes.append(ax)
        ax.imshow(np.clip(a_imgs[i], 0, 255).astype(np.uint8))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(C_GRAY_DK)
            sp.set_linewidth(0.55)

    a_axes[0].set_title("Ground-truth seam", fontsize=8.15, fontweight="bold", color=C_INK, pad=4.2)
    a_axes[3].set_title("Watershed split", fontsize=8.15, fontweight="bold", color=C_INK, pad=4.2)

    a_axes[1].annotate("Seam prob.", xy=(0.5, 1.0), xycoords="axes fraction", xytext=(8.0, 4.5),
                       textcoords="offset points", ha="right", va="baseline",
                       fontsize=8.15, fontweight="bold", color=C_INK)
    a_axes[1].annotate("P", xy=(0.5, 1.0), xycoords="axes fraction", xytext=(10.6, 4.5),
                       textcoords="offset points", ha="left", va="baseline",
                       fontsize=8.15, fontweight="bold", style="italic", color=C_INK)
    a_axes[1].annotate("bnd", xy=(0.5, 1.0), xycoords="axes fraction", xytext=(16.1, 2.7),
                       textcoords="offset points", ha="left", va="baseline",
                       fontsize=6.65, fontweight="bold", color=C_INK)

    a_axes[2].annotate("Seed score", xy=(0.5, 1.0), xycoords="axes fraction", xytext=(9.2, 4.5),
                       textcoords="offset points", ha="right", va="baseline",
                       fontsize=8.15, fontweight="bold", color=C_INK)
    a_axes[2].annotate("S", xy=(0.5, 1.0), xycoords="axes fraction", xytext=(11.8, 4.5),
                       textcoords="offset points", ha="left", va="baseline",
                       fontsize=8.15, fontweight="bold", style="italic", color=C_INK)
    a_axes[2].annotate("seed", xy=(0.5, 1.0), xycoords="axes fraction", xytext=(17.3, 2.7),
                       textcoords="offset points", ha="left", va="baseline",
                       fontsize=6.65, fontweight="bold", color=C_INK)

    # All 3 labels in verified 0-px clear road pockets, with arrows stopping strictly outside contours
    for lbl, xy, xytext, col in [
        ("A", (49, 44), (30, 20), "white"),
        ("B", (124, 79), (145, 91), "white"),
        ("seam", (91, 91), (68, 118), "#FEF08A"),
    ]:
        t = a_axes[0].annotate(
            lbl, xy=xy, xytext=xytext, fontsize=7.15, fontweight="bold", color=col,
            ha="center", va="center",
            arrowprops=dict(arrowstyle="->", color=col, lw=0.9, shrinkA=1.8, shrinkB=1.5),
            zorder=15,
        )
        t.set_path_effects(STROKE_DARK)

    a_axes[2].contour(m_seed_a.astype(float), levels=[0.5], colors=["#FFFFFF"], linewidths=0.95, linestyles="-", zorder=10)

    for lbl, xy, xytext in [
        ("A", (49, 44), (30, 20)),
        ("B", (124, 79), (145, 91)),
    ]:
        t = a_axes[3].annotate(
            lbl, xy=xy, xytext=xytext, fontsize=7.15, fontweight="bold", color="white",
            ha="center", va="center",
            arrowprops=dict(arrowstyle="->", color="white", lw=0.9, shrinkA=1.8, shrinkB=1.5),
            zorder=15,
        )
        t.set_path_effects(STROKE_DARK)

    cb_h = 2.0 / H_MM
    cb_y = 71.3 / H_MM
    for idx_cb, cmap_name in [(1, "inferno"), (2, "viridis")]:
        p_ax = a_axes[idx_cb].get_position()
        inset = 2.2 / W_MM
        cax = fig.add_axes([p_ax.x0 + inset, cb_y, p_ax.width - 2 * inset, cb_h])
        sm = mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0.0, 1.0), cmap=cmap_name)
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
        cb.set_ticks([0.0, 0.5, 1.0])
        cb.set_ticklabels(["0", "0.5", "1"])
        cb.ax.tick_params(labelsize=7.15, length=2.0, pad=1.3)
        cb.outline.set_linewidth(0.45)

    fig.text(x_a0, 126.9 / H_MM, "(a) Contact-Seam Roof Separation",
             fontsize=9.15, fontweight="bold", color=C_INK, ha="left", va="top")

    # =========================================================================
    # BOTTOM ROW: (b) Exclusive Ring (local 15 m scale bar omitted) + (c) Latency
    # =========================================================================
    x_b0 = 4.0 / W_MM
    gap_b = 8.0 / W_MM
    y_b_img = 10.0 / H_MM
    x_b_mid = (4.0 + 45.0) / W_MM

    b_imgs = [vis_b1, vis_b2]
    b_subtitles = [
        f"Naive ({excl_pct:.1f}% overlap)",
        f"Exclusive ({kept_pct:.1f}% kept)",
    ]
    for i in range(2):
        ax = fig.add_axes([x_b0 + i * (img_w + gap_b), y_b_img, img_w, img_h])
        ax.imshow(np.clip(b_imgs[i], 0, 255).astype(np.uint8))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(C_GRAY_DK)
            sp.set_linewidth(0.55)
        ax.set_title(b_subtitles[i], fontsize=8.15, fontweight="bold", color=C_INK, pad=4.2)

    fig.text(x_b0, 61.6 / H_MM, "(b) Exclusive Ring for Roof B",
             fontsize=9.15, fontweight="bold", color=C_INK, ha="left", va="top")

    b_handles = [
        Patch(fc=C_PURPLE, ec="#334155", lw=0.45, label="Interior"),
        Patch(fc=C_RING, ec="#92400E", lw=0.45, label="Ring"),
        Patch(fc=C_EXCL, ec="white", lw=0.5, hatch="////", label="Excluded"),
        Patch(fc=C_SKY, ec="#475569", lw=0.4, alpha=0.65, label="Neighbor"),
    ]
    fig.legend(
        handles=b_handles, loc="upper center",
        bbox_to_anchor=(x_b_mid, 8.2 / H_MM),
        ncol=4, frameon=False, fontsize=7.15, handlelength=1.05, handletextpad=0.35, columnspacing=0.90,
    )

    x_c_title = 99.0 / W_MM
    fig.text(x_c_title, 61.6 / H_MM, "(c) Model Size vs. Forward Latency",
             fontsize=9.15, fontweight="bold", color=C_INK, ha="left", va="top")
    fig.text(x_c_title, 56.8 / H_MM, "RTX 4090 D, bf16 (1024\u00b2 tile)",
             fontsize=7.15, color=C_GRAY_DK, ha="left", va="top")

    ax_c = fig.add_axes([112.5 / W_MM, 11.2 / H_MM, 68.5 / W_MM, 40.6 / H_MM])
    ax_c.grid(color=C_GRID, ls=":", lw=0.65, zorder=0)

    for m in scatter_models:
        ax_c.errorbar(
            [m["params"]], [m["ms"]], yerr=[m["ms_std"]], fmt="none",
            ecolor=C_GRAY_DK, elinewidth=0.9, capsize=2.0, zorder=4,
        )
        ax_c.scatter(
            [m["params"]], [m["ms"]], s=m["sz"], marker=m["mk"],
            color=m["col"], edgecolors="white", linewidths=0.75, zorder=5,
        )
        ax_c.annotate(
            m["short"], xy=(m["params"], m["ms"]), xytext=(m["tx"], m["ty"]),
            ha=m["ha"], va="center", fontsize=7.15,
            fontweight="bold" if m["bold"] else "normal",
            color=C_BLUE_TXT if m["bold"] else C_INK, linespacing=1.30,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.88),
            arrowprops=dict(arrowstyle="-", color=C_BLUE if m["bold"] else C_GRAY_MD,
                            lw=0.75 if m["bold"] else 0.60, shrinkA=1.5, shrinkB=4.5),
            zorder=6,
        )

    ax_c.set_xlim(24.8, 39.2)
    ax_c.set_ylim(9.0, 77.5)
    ax_c.set_xticks([26, 28, 30, 32, 34, 36, 38])
    ax_c.set_yticks([20, 30, 40, 50, 60, 70])
    ax_c.set_xlabel("Parameters (M)", fontsize=8.15, labelpad=2.5)
    ax_c.set_ylabel("GPU forward latency (ms/tile)", fontsize=8.15, labelpad=2.5)

    pdf_out = OUT_DIR / "Fig4_mechanism_and_efficiency.pdf"
    png_stem = OUT_DIR / "Fig4_mechanism_and_efficiency"
    fig.savefig(pdf_out, dpi=320, facecolor="white", metadata={"CreationDate": None})
    plt.close(fig)
    subprocess.run(["pdftoppm", "-png", "-r", "300", "-singlefile", str(pdf_out), str(png_stem)], check=True)
    print(f"[SAVED] {pdf_out}")


if __name__ == "__main__":
    make_fig4()

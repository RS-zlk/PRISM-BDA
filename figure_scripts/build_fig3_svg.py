"""Candidate Fig 3 (fig:arch): non-destructive preview unifying A2 steel-blue #236396,
adding grayscale-safe backslash hatch on Damaged roofs + matching vector legend swatch,
fixing relative PROJECT path, and widening left margin >= 2.3 mm.

"""

from __future__ import annotations

import base64
import subprocess
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from scipy.ndimage import binary_dilation, binary_erosion

PROJECT = Path(__file__).resolve().parents[2]
ASSETS_DIR = PROJECT / "paper/assets"
FIG_DIR = PROJECT / "paper/figures"
COMP_DIR = ASSETS_DIR / "fig3_components"
COMP_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
W_MM, H_MM = 185.0, 112.0


def outline_mask(img: np.ndarray, mask: np.ndarray, fill_rgb, edge_rgb, alpha: float, ew: int = 1) -> None:
    img[mask] = (1.0 - alpha) * img[mask] + alpha * np.array(fill_rgb, dtype=np.float32)
    border = mask & (~binary_erosion(mask, iterations=ew))
    img[border] = np.array(edge_rgb, dtype=np.float32)


def export_components() -> dict[str, str]:
    """Export lossless real imagery thumbnails and return base64 PNG strings."""
    z = np.load(ASSETS_DIR / "qualitative_cases/BRIGHT_Turkey_case2_bright_turkey_00000538.npz")
    y0, x0, sz = 150, 470, 300
    pre = z["pre_rgb"][y0:y0 + sz, x0:x0 + sz]
    post = z["post_rgb"][y0:y0 + sz, x0:x0 + sz]
    fg = z["v2_04_fg_prob"][y0:y0 + sz, x0:x0 + sz]
    bnd = z["v2_04_bnd_prob"][y0:y0 + sz, x0:x0 + sz]
    ws = z["v2_04_inst_map"][y0:y0 + sz, x0:x0 + sz]
    wc = z["v2_04_inst_classes"]

    Image.fromarray(pre).save(COMP_DIR / "pre_patch.png")
    Image.fromarray(post).save(COMP_DIR / "post_patch.png")

    vis_seam = pre.astype(np.float32) * 0.65
    fg_m = fg > 0.50
    vis_seam[fg_m] = 0.72 * vis_seam[fg_m] + 0.28 * np.array([30, 132, 127], dtype=np.float32)
    cmap_inf = plt.get_cmap("inferno")
    seam_rgb = (cmap_inf(np.clip(bnd, 0, 1))[:, :, :3] * 255.0).astype(np.float32)
    s_alpha = np.clip((bnd - 0.12) / 0.60, 0.0, 0.94)[:, :, None]
    vis_seam = np.clip((1.0 - s_alpha) * vis_seam + s_alpha * seam_rgb, 0, 255).astype(np.uint8)
    Image.fromarray(vis_seam).save(COMP_DIR / "pillar1_seam.png")

    vis_ws = pre.astype(np.float32) * 0.72
    ws_cols = [
        [35, 99, 150], [30, 132, 127], [107, 174, 214], [116, 196, 118],
        [158, 154, 200], [216, 142, 40], [91, 141, 184],
    ]
    for wid in np.unique(ws):
        if wid <= 0:
            continue
        m = ws == wid
        if m.sum() < 16:
            continue
        col = [35, 99, 150] if wid == 44 else ([30, 132, 127] if wid == 40 else ws_cols[int(wid) % len(ws_cols)])
        outline_mask(vis_ws, m, col, [255, 255, 255], 0.52, ew=1)
    Image.fromarray(np.clip(vis_ws, 0, 255).astype(np.uint8)).save(COMP_DIR / "pillar1_watershed.png")

    # Building Damage Map: 3-layer grayscale-safe damaged encoding synchronized with Figs. 7-10
    vis_out = post.astype(np.float32) * 0.74
    yy_o, xx_o = np.mgrid[0:sz, 0:sz]
    dmg_hatch = ((xx_o - yy_o) % 7) < 2  # `\` backslash stripes
    for wid in np.unique(ws):
        if wid <= 0:
            continue
        m = ws == wid
        if m.sum() < 16:
            continue
        is_dmg = int(wc[int(wid) - 1]) == 2
        if is_dmg:
            vis_out[m] = 0.42 * vis_out[m] + 0.58 * np.array([213, 94, 0], dtype=np.float32)
            er1 = binary_erosion(m, iterations=1)
            er4 = binary_erosion(m, iterations=4)
            hm = er4 & dmg_hatch
            vis_out[hm] = 0.22 * vis_out[hm] + 0.78 * np.array([255, 248, 224], dtype=np.float32)
            vis_out[m & (~er1)] = np.array([255, 250, 235], dtype=np.float32)
            vis_out[er1 & (~er4)] = np.array([0, 0, 0], dtype=np.float32)
        else:
            outline_mask(vis_out, m, [30, 132, 127], [220, 248, 245], 0.38, ew=1)
    Image.fromarray(np.clip(vis_out, 0, 255).astype(np.uint8)).save(COMP_DIR / "output_bda.png")

    # Standalone GT-mask geometric illustration: nurdagi_00000063 #129
    z63 = np.load(ASSETS_DIR / "qualitative_cases/Turkey_Nurdagi_case2_nurdagi_00000063.npz")
    ry0, rx0, rsz = 768, 374, 240
    rpost = z63["post_rgb"][ry0:ry0 + rsz, rx0:rx0 + rsz].astype(np.float32) * 0.84
    rgt = z63["gt_inst_map"][ry0:ry0 + rsz, rx0:rx0 + rsz]
    tgt = (rgt == 129)
    nbr = (rgt > 0) & (~tgt)
    yy, xx = np.ogrid[-12:13, -12:13]
    dil = binary_dilation(tgt, structure=(xx * xx + yy * yy) <= 144)
    ring_all = dil & (~tgt)
    excl_ring = ring_all & (~nbr)
    ov = ring_all & nbr

    rvis = rpost.copy()
    rvis[nbr] = 0.62 * rvis[nbr] + 0.38 * np.array([91, 141, 184], dtype=np.float32)
    rvis[excl_ring] = 0.30 * rvis[excl_ring] + 0.70 * np.array([234, 179, 8], dtype=np.float32)
    outline_mask(rvis, tgt, [94, 60, 153], [242, 236, 252], 0.68, ew=1)
    if ov.any():
        rvis[ov] = 0.20 * rvis[ov] + 0.80 * np.array([197, 27, 125], dtype=np.float32)
        ys_ov, xs_ov = np.where(ov)
        hmask = ((ys_ov + xs_ov) % 5) <= 1
        rvis[ys_ov[hmask], xs_ov[hmask]] = np.array([255, 255, 255], dtype=np.float32)
    im_ring = Image.fromarray(np.clip(rvis, 0, 255).astype(np.uint8))
    im_ring.save(COMP_DIR / "ring_geom_nurdagi129.png")

    b64 = {}
    for name in ("pre_patch", "post_patch", "pillar1_seam", "pillar1_watershed", "output_bda", "ring_geom_nurdagi129"):
        raw = (COMP_DIR / f"{name}.png").read_bytes()
        b64[name] = "data:image/png;base64," + base64.b64encode(raw).decode("ascii")
    return b64


def build_svg(b64: dict[str, str]) -> str:
    # Unified A2 steel blue #236396 / deep #164266; pure-vector backslash lines in Damaged swatch
    return f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"
     width="{W_MM}mm" height="{H_MM}mm" viewBox="0 0 {W_MM} {H_MM}">
  <defs>
    <style>
      text {{ font-family: Arial, Helvetica, sans-serif; }}
      .sec-title {{ font-size: 3.23px; font-weight: 700; letter-spacing: -0.04px; }}
      .mod-title {{ font-size: 2.60px; font-weight: 700; }}
      .lbl       {{ font-size: 2.50px; font-weight: 400; fill: #334155; }}
      .lbl-bold  {{ font-size: 2.50px; font-weight: 700; }}
      .lbl-inset {{ font-size: 2.50px; font-weight: 700; fill: #1E293B; }}
      .lbl-ital  {{ font-size: 2.50px; font-style: italic; fill: #64748B; }}
    </style>

    <marker id="arr-ink" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="4.2" markerHeight="4.2" orient="auto">
      <path d="M0,1.2 L7.4,4 L0,6.8 Z" fill="#1E293B"/>
    </marker>
    <marker id="arr-teal" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="4.4" markerHeight="4.4" orient="auto">
      <path d="M0,1.2 L7.4,4 L0,6.8 Z" fill="#1E847F"/>
    </marker>
    <marker id="arr-blue" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="4.4" markerHeight="4.4" orient="auto">
      <path d="M0,1.2 L7.4,4 L0,6.8 Z" fill="#236396"/>
    </marker>
    <marker id="arr-navy" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="4.5" markerHeight="4.5" orient="auto">
      <path d="M0,1.2 L7.4,4 L0,6.8 Z" fill="#164266"/>
    </marker>
    <marker id="arr-purple" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="4.3" markerHeight="4.3" orient="auto">
      <path d="M0,1.2 L7.4,4 L0,6.8 Z" fill="#5E3C99"/>
    </marker>
    <marker id="arr-ochre" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="4.3" markerHeight="4.3" orient="auto">
      <path d="M0,1.2 L7.4,4 L0,6.8 Z" fill="#9A6112"/>
    </marker>
    <marker id="arr-gray" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="4.2" markerHeight="4.2" orient="auto">
      <path d="M0,1.2 L7.4,4 L0,6.8 Z" fill="#64748B"/>
    </marker>
    <marker id="arr-gate" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="3.6" markerHeight="3.6" orient="auto">
      <path d="M0,1.2 L7.4,4 L0,6.8 Z" fill="#94A3B8"/>
    </marker>
    <marker id="arr-slate-both-s" viewBox="0 0 8 8" refX="1" refY="4" markerWidth="3.6" markerHeight="3.6" orient="auto">
      <path d="M7.4,1.2 L0,4 L7.4,6.8 Z" fill="#475569"/>
    </marker>
    <marker id="arr-slate-both-e" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="3.6" markerHeight="3.6" orient="auto">
      <path d="M0,1.2 L7.4,4 L0,6.8 Z" fill="#475569"/>
    </marker>

    <clipPath id="clip-dmg-swatch">
      <rect x="166.4" y="43.4" width="2.8" height="2.4"/>
    </clipPath>
    <clipPath id="clip-excl-roi">
      <rect x="77.4" y="70.9" width="2.7" height="2.7"/>
    </clipPath>
    <clipPath id="clip-excl-swatch">
      <rect x="169.2" y="87.6" width="2.2" height="2.2"/>
    </clipPath>
  </defs>

  <rect x="0" y="0" width="{W_MM}" height="{H_MM}" fill="#FFFFFF"/>

  <g id="layer-containers">
    <rect x="16.5" y="2.0" width="43.5" height="11.4" rx="2.0"
          fill="#FFFFFF" stroke="#64748B" stroke-width="0.32" stroke-dasharray="1.8,1.1"/>
    <rect x="62.6" y="7.6" width="81.6" height="39.2" rx="2.2"
          fill="#FFFFFF" stroke="#1E847F" stroke-opacity="0.65" stroke-width="0.35"/>
    <rect x="62.6" y="54.4" width="81.6" height="47.2" rx="2.2"
          fill="#FFFFFF" stroke="#236396" stroke-opacity="0.68" stroke-width="0.35"/>
    <rect x="2.2" y="88.8" width="57.0" height="12.8" rx="2.0"
          fill="#FFFFFF" stroke="#64748B" stroke-width="0.32" stroke-dasharray="1.8,1.1"/>
    <rect x="146.8" y="51.8" width="36.2" height="49.8" rx="2.0"
          fill="#FFFFFF" stroke="#94A3B8" stroke-width="0.32"/>
  </g>

  <g id="layer-encoder">
    <text x="2.4" y="21.0" class="mod-title" fill="#1E293B">Pre-event</text>
    <image x="2.4" y="22.8" width="22.5" height="22.5" href="{b64['pre_patch']}" preserveAspectRatio="xMidYMid slice"/>
    <rect x="2.4" y="22.8" width="22.5" height="22.5" fill="none" stroke="#94A3B8" stroke-width="0.30"/>

    <text x="2.4" y="53.4" class="mod-title" fill="#1E293B">Post-event</text>
    <image x="2.4" y="55.2" width="22.5" height="22.5" href="{b64['post_patch']}" preserveAspectRatio="xMidYMid slice"/>
    <rect x="2.4" y="55.2" width="22.5" height="22.5" fill="none" stroke="#94A3B8" stroke-width="0.30"/>

    <line x1="25.4" y1="34.1" x2="28.7" y2="34.1" stroke="#1E293B" stroke-width="0.30" marker-end="url(#arr-ink)"/>
    <line x1="25.4" y1="66.4" x2="28.7" y2="66.4" stroke="#1E293B" stroke-width="0.30" marker-end="url(#arr-ink)"/>

    <text x="37.2" y="23.2" text-anchor="middle" class="mod-title" fill="#1E293B">Encoder + FPN</text>

    <rect x="29.4" y="28.0" width="2.6" height="12.0" fill="#CCFBF1" stroke="#1E847F" stroke-width="0.22"/>
    <rect x="32.8" y="29.4" width="2.4" height="9.2"  fill="#99F6E4" stroke="#1E847F" stroke-width="0.22"/>
    <rect x="36.0" y="30.7" width="2.2" height="6.6"  fill="#5EEAD4" stroke="#1E847F" stroke-width="0.22"/>
    <rect x="39.0" y="31.8" width="2.0" height="4.4"  fill="#1E847F" stroke="#0F766E" stroke-width="0.22"/>
    <polygon points="43.2,27.6 46.2,29.0 46.2,40.4 43.2,39.0" fill="#1E847F" fill-opacity="0.22" stroke="#1E847F" stroke-width="0.26"/>

    <line x1="30.7" y1="41.6" x2="30.7" y2="57.8" stroke="#475569" stroke-width="0.24"
          marker-start="url(#arr-slate-both-s)" marker-end="url(#arr-slate-both-e)"/>
    <text x="32.3" y="48.2" class="lbl-bold" fill="#1E293B">Weight-shared</text>
    <text x="32.3" y="51.9" class="lbl" fill="#475569">(VMamba-Tiny)</text>

    <!-- Harmonized A2 steel-blue Post pyramid -->
    <rect x="29.4" y="60.4" width="2.6" height="12.0" fill="#E6F0F8" stroke="#236396" stroke-width="0.22"/>
    <rect x="32.8" y="61.8" width="2.4" height="9.2"  fill="#BDD5EA" stroke="#236396" stroke-width="0.22"/>
    <rect x="36.0" y="63.1" width="2.2" height="6.6"  fill="#6E9EC4" stroke="#236396" stroke-width="0.22"/>
    <rect x="39.0" y="64.2" width="2.0" height="4.4"  fill="#236396" stroke="#164266" stroke-width="0.22"/>
    <polygon points="43.2,60.0 46.2,61.4 46.2,72.8 43.2,71.4" fill="#236396" fill-opacity="0.22" stroke="#236396" stroke-width="0.26"/>

    <polyline points="46.4,34.7 57.6,34.7 57.6,27.0 66.5,27.0" fill="none" stroke="#1E847F" stroke-width="0.32" marker-end="url(#arr-teal)"/>
    <polyline points="57.6,34.7 57.6,72.6 66.9,72.6" fill="none" stroke="#1E847F" stroke-width="0.30" marker-end="url(#arr-teal)"/>
    <text x="59.8" y="24.8" text-anchor="middle" class="lbl-bold" fill="#1E847F">Pre</text>

    <polyline points="46.4,67.1 54.6,67.1 54.6,78.6 66.9,78.6" fill="none" stroke="#236396" stroke-width="0.32" marker-end="url(#arr-blue)"/>
    <text x="58.4" y="82.6" text-anchor="middle" class="lbl-bold" fill="#236396">Post</text>
  </g>

  <g id="layer-separation">
    <text x="103.4" y="12.5" text-anchor="middle" class="sec-title" fill="#1E847F">Contact-Seam Roof Separation</text>

    <image x="67.6" y="15.8" width="22.5" height="22.5" href="{b64['pillar1_seam']}" preserveAspectRatio="xMidYMid slice"/>
    <rect x="67.6" y="15.8" width="22.5" height="22.5" fill="none" stroke="#94A3B8" stroke-width="0.30"/>
    <text x="78.85" y="42.5" text-anchor="middle" class="lbl-bold" fill="#1E847F">Foreground &amp; seams</text>

    <line x1="91.1" y1="27.05" x2="115.6" y2="27.05" stroke="#1E847F" stroke-width="0.34" marker-end="url(#arr-teal)"/>
    <text x="103.35" y="22.0" text-anchor="middle" class="lbl-bold" fill="#1E847F">Marker</text>
    <text x="103.35" y="25.2" text-anchor="middle" class="lbl-bold" fill="#1E847F">watershed</text>

    <image x="116.6" y="15.8" width="22.5" height="22.5" href="{b64['pillar1_watershed']}" preserveAspectRatio="xMidYMid slice"/>
    <rect x="116.6" y="15.8" width="22.5" height="22.5" fill="none" stroke="#94A3B8" stroke-width="0.30"/>
    <text x="127.85" y="42.5" text-anchor="middle" class="lbl-bold" fill="#1E847F">Separated roofs</text>

    <polyline points="127.85,44.3 127.85,51.6 69.6,51.6 69.6,66.4" fill="none" stroke="#1E847F" stroke-width="0.34" marker-end="url(#arr-teal)"/>
    <text x="102.8" y="49.8" text-anchor="middle" class="lbl-bold" fill="#1E847F">Building masks</text>
  </g>

  <g id="layer-classification">
    <text x="106.8" y="59.6" text-anchor="middle" class="sec-title" fill="#236396">Exclusive-Ring Readout &amp; Classification</text>

    <!-- Dual-Region ROI schematic (pure-vector hatched excluded zone) -->
    <rect x="67.4" y="67.2" width="16.0" height="15.4" rx="1.6" fill="#FFFFFF" stroke="#94A3B8" stroke-width="0.24"/>
    <rect x="77.4" y="68.7" width="4.8" height="4.8" fill="#5B8DB8" fill-opacity="0.52" stroke="#236396" stroke-width="0.22"/>
    <rect x="69.2" y="70.9" width="10.9" height="9.8" fill="#EAB308" fill-opacity="0.78" stroke="#9A6112" stroke-width="0.24"/>
    <rect x="77.4" y="70.9" width="2.7" height="2.7" fill="#C51B7D"/>
    <g clip-path="url(#clip-excl-roi)" stroke="#FFFFFF" stroke-width="0.38">
      <line x1="76.8" y1="73.9" x2="80.4" y2="70.3"/>
      <line x1="78.1" y1="73.9" x2="81.0" y2="71.0"/>
      <line x1="76.8" y1="72.5" x2="79.1" y2="70.2"/>
    </g>
    <rect x="77.4" y="70.9" width="2.7" height="2.7" fill="none" stroke="#C51B7D" stroke-width="0.20"/>
    <rect x="71.4" y="73.1" width="6.4" height="5.5" fill="#5E3C99" stroke="#FFFFFF" stroke-width="0.26"/>

    <text x="75.4" y="86.2" text-anchor="middle" class="mod-title" fill="#236396">Dual-Region ROI</text>
    <text x="75.4" y="89.7" text-anchor="middle" class="lbl">Excludes neighbors</text>

    <polyline points="77.8,75.8 86.2,75.8 86.2,70.2 109.1,70.2" fill="none" stroke="#5E3C99" stroke-width="0.32" marker-end="url(#arr-purple)"/>
    <text x="95.4" y="68.2" text-anchor="middle" class="lbl-bold" fill="#5E3C99">Roof interior</text>

    <polyline points="80.1,79.2 86.2,79.2 86.2,86.2 98.0,86.2" fill="none" stroke="#9A6112" stroke-width="0.32" marker-end="url(#arr-ochre)"/>
    <text x="95.7" y="91.8" text-anchor="middle" class="lbl-bold" fill="#9A6112">Exterior ring</text>

    <circle cx="101.2" cy="70.2" r="0.52" fill="#5E3C99"/>
    <line x1="101.2" y1="70.2" x2="101.2" y2="74.6" stroke="#94A3B8" stroke-width="0.25" marker-end="url(#arr-gate)"/>
    <circle cx="94.0" cy="86.2" r="0.52" fill="#9A6112"/>
    <polyline points="94.0,86.2 94.0,77.1 97.0,77.1" fill="none" stroke="#94A3B8" stroke-width="0.25" marker-end="url(#arr-gate)"/>

    <rect x="97.4" y="75.1" width="7.6" height="4.0" rx="1.1" fill="#F8FAFC" stroke="#64748B" stroke-width="0.24"/>
    <text x="101.2" y="77.8" text-anchor="middle" class="lbl-bold" fill="#475569">Gate</text>
    <line x1="101.2" y1="79.1" x2="101.2" y2="83.4" stroke="#9A6112" stroke-width="0.26" marker-end="url(#arr-ochre)"/>

    <circle cx="101.2" cy="86.2" r="2.3" fill="#FFFFFF" stroke="#9A6112" stroke-width="0.32"/>
    <text x="101.2" y="87.1" text-anchor="middle" class="lbl-bold" fill="#9A6112">×</text>

    <circle cx="112.1" cy="70.2" r="2.3" fill="#FFFFFF" stroke="#236396" stroke-width="0.32"/>
    <text x="112.1" y="71.1" text-anchor="middle" class="lbl-bold" fill="#236396">+</text>
    <polyline points="103.5,86.2 112.1,86.2 112.1,73.1" fill="none" stroke="#236396" stroke-width="0.30" marker-end="url(#arr-blue)"/>

    <line x1="114.4" y1="70.2" x2="122.2" y2="70.2" stroke="#236396" stroke-width="0.32" marker-end="url(#arr-blue)"/>

    <rect x="123.0" y="64.0" width="15.0" height="13.0" rx="1.2" fill="#F1F6FA" stroke="#236396" stroke-width="0.28"/>
    <text x="130.5" y="69.5" text-anchor="middle" class="mod-title" fill="#164266">Instance</text>
    <text x="130.5" y="72.9" text-anchor="middle" class="mod-title" fill="#164266">Classifier</text>

    <line x1="130.5" y1="77.2" x2="130.5" y2="87.2" stroke="#64748B" stroke-width="0.28" stroke-dasharray="1.5,1.0" marker-end="url(#arr-gray)"/>
    <text x="130.5" y="91.0" text-anchor="middle" class="lbl-bold" fill="#475569">Logit adjustment</text>
    <text x="130.5" y="94.4" text-anchor="middle" class="lbl-ital">(train only)</text>
  </g>

  <g id="layer-train-only">
    <text x="38.25" y="6.2" text-anchor="middle" class="mod-title" fill="#475569">Auxiliary Change Head</text>
    <text x="38.25" y="10.2" text-anchor="middle" class="lbl-ital">Dense supervision (train only)</text>

    <circle cx="49.2" cy="34.7" r="0.65" fill="#1E847F"/>
    <polyline points="49.2,34.7 49.2,17.4 50.6,17.4" fill="none" stroke="#64748B" stroke-width="0.28" stroke-dasharray="1.5,1.0"/>
    <circle cx="52.0" cy="67.1" r="0.65" fill="#236396"/>
    <line x1="52.0" y1="67.1" x2="52.0" y2="36.0" stroke="#64748B" stroke-width="0.28" stroke-dasharray="1.5,1.0"/>
    <path d="M 52.0,36.0 A 1.3,1.3 0 0,1 52.0,33.4" fill="none" stroke="#64748B" stroke-width="0.28"/>
    <polyline points="52.0,33.4 52.0,17.4 50.6,17.4" fill="none" stroke="#64748B" stroke-width="0.28" stroke-dasharray="1.5,1.0"/>
    <circle cx="50.6" cy="17.4" r="0.65" fill="#64748B"/>
    <line x1="50.6" y1="17.4" x2="50.6" y2="14.1" stroke="#64748B" stroke-width="0.28" stroke-dasharray="1.5,1.0" marker-end="url(#arr-gray)"/>

    <line x1="37.2" y1="88.8" x2="37.2" y2="73.8" stroke="#64748B" stroke-width="0.28" stroke-dasharray="1.5,1.0" marker-end="url(#arr-gray)"/>
    <text x="30.7" y="93.9" text-anchor="middle" class="mod-title" fill="#475569">Pre-disaster Replay</text>
    <text x="30.7" y="98.3" text-anchor="middle" class="lbl-ital">xBD building footprints (train only)</text>

    <line x1="68.0" y1="107.2" x2="76.5" y2="107.2" stroke="#1E293B" stroke-width="0.32" marker-end="url(#arr-ink)"/>
    <text x="78.0" y="108.1" class="lbl-bold" fill="#1E293B">Training &amp; inference</text>
    <line x1="110.0" y1="107.2" x2="118.5" y2="107.2" stroke="#64748B" stroke-width="0.28" stroke-dasharray="1.5,1.0" marker-end="url(#arr-gray)"/>
    <text x="120.0" y="108.1" class="lbl-ital">Training only</text>
  </g>

  <g id="layer-right">
    <polyline points="138.0,70.2 145.4,70.2 145.4,28.3 151.4,28.3" fill="none" stroke="#164266" stroke-width="0.38" marker-end="url(#arr-navy)"/>

    <text x="164.9" y="12.5" text-anchor="middle" class="sec-title" fill="#164266">Building Damage Map</text>
    <image x="152.4" y="15.8" width="25.0" height="25.0" href="{b64['output_bda']}" preserveAspectRatio="xMidYMid slice"/>
    <rect x="152.4" y="15.8" width="25.0" height="25.0" fill="none" stroke="#164266" stroke-width="0.32"/>

    <rect x="152.4" y="43.4" width="2.8" height="2.4" fill="#1E847F"/>
    <text x="156.2" y="45.5" class="lbl">Intact</text>
    <!-- Pure-vector Damaged swatch matching Figs. 7-10: orange + light backslash stripes + pure black border -->
    <rect x="166.4" y="43.4" width="2.8" height="2.4" fill="#D55E00"/>
    <g clip-path="url(#clip-dmg-swatch)" stroke="#FFF8E0" stroke-width="0.32">
      <line x1="166.1" y1="43.9" x2="168.0" y2="45.8"/>
      <line x1="167.2" y1="43.2" x2="169.4" y2="45.4"/>
      <line x1="168.5" y1="43.2" x2="169.8" y2="44.5"/>
    </g>
    <rect x="166.4" y="43.4" width="2.8" height="2.4" fill="none" stroke="#000000" stroke-width="0.48"/>
    <text x="170.3" y="45.5" class="lbl">Damaged</text>

    <text x="164.9" y="56.5" text-anchor="middle" class="lbl-inset">Exclusive-ring geometry</text>
    <text x="164.9" y="59.8" text-anchor="middle" class="lbl-ital">(Ground truth)</text>

    <image x="155.15" y="63.4" width="19.5" height="19.5" href="{b64['ring_geom_nurdagi129']}" preserveAspectRatio="xMidYMid slice"/>
    <rect x="155.15" y="63.4" width="19.5" height="19.5" fill="none" stroke="#94A3B8" stroke-width="0.28"/>

    <rect x="148.0" y="87.6" width="2.2" height="2.2" fill="#5E3C99"/>
    <text x="150.7" y="89.6" class="lbl">Interior</text>
    <rect x="159.7" y="87.6" width="2.2" height="2.2" fill="#EAB308" stroke="#9A6112" stroke-width="0.16"/>
    <text x="162.4" y="89.6" class="lbl">Ring</text>
    <rect x="169.2" y="87.6" width="2.2" height="2.2" fill="#C51B7D"/>
    <g clip-path="url(#clip-excl-swatch)" stroke="#FFFFFF" stroke-width="0.34">
      <line x1="168.8" y1="90.0" x2="171.6" y2="87.2"/>
      <line x1="170.0" y1="90.0" x2="172.0" y2="88.0"/>
      <line x1="168.8" y1="88.9" x2="170.4" y2="87.3"/>
    </g>
    <rect x="169.2" y="87.6" width="2.2" height="2.2" fill="none" stroke="#C51B7D" stroke-width="0.20"/>
    <text x="171.9" y="89.6" class="lbl">Excluded</text>

    <text x="164.9" y="95.1" text-anchor="middle" class="lbl">Adjacent roofs excluded</text>
    <text x="164.9" y="98.5" text-anchor="middle" class="lbl">to isolate local context</text>
  </g>
</svg>
'''


def make_fig3() -> None:
    b64 = export_components()
    svg_txt = build_svg(b64)
    svg_out = FIG_DIR / "Fig3_prism_v2_architecture.svg"
    pdf_out = FIG_DIR / "Fig3_prism_v2_architecture.pdf"
    png_stem = FIG_DIR / "Fig3_prism_v2_architecture"
    svg_out.write_text(svg_txt, encoding="utf-8")

    html_txt = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  @page {{ size: {W_MM}mm {H_MM}mm; margin: 0; }}
  html, body {{ margin: 0; padding: 0; width: {W_MM}mm; height: {H_MM}mm; overflow: hidden; background: #fff; }}
  svg {{ display: block; width: {W_MM}mm; height: {H_MM}mm; }}
</style>
</head>
<body>
{svg_txt}
</body>
</html>"""
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tf:
        tf.write(html_txt)
        html_path = Path(tf.name)

    try:
        subprocess.run([
            CHROME, "--headless=new", "--disable-gpu", "--no-sandbox",
            f"--print-to-pdf={pdf_out}",
            "--no-pdf-header-footer",
            f"file://{html_path}",
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    finally:
        html_path.unlink(missing_ok=True)

    subprocess.run(["pdftoppm", "-png", "-r", "300", "-singlefile", str(pdf_out), str(png_stem)], check=True)
    print(f"[SAVED] {pdf_out}")


if __name__ == "__main__":
    make_fig3()

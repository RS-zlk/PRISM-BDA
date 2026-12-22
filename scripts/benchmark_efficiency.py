#!/usr/bin/env python3
"""Exact 6-model RTX 4090 D pure GPU forward latency + real-tile CPU post-processing audit."""

from __future__ import annotations

import json
import os
import platform
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

# Optional: set HF_HUB_OFFLINE=1 in offline environments

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("PRISM_DATA_ROOT", REPO / "datasets" / "benchmarks"))
OUT_JSON = REPO / "outputs/exp06_p0_revision_audits/rtx4090d_efficiency_benchmark.json"
sys.path.insert(0, str(REPO))

from src.data.unified_bda_dataset import UnifiedBDADataset
from src.models.external_baselines import ChangeOSBaseline, DamFormerBaseline
from src.models.prism_bda import MambaBDABaseline, PRISMBDAModel
from src.models.watershed_utils import extract_watershed_instances


def bench_gpu_forward(fn, warmup: int = 10, repeats: int = 30) -> dict:
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(warmup):
            _ = fn()
        torch.cuda.synchronize()
        times_ms: list[float] = []
        for _ in range(repeats):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = fn()
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            times_ms.append((t1 - t0) * 1000.0)
    return {
        "mean_ms": round(statistics.mean(times_ms), 3),
        "std_ms": round(statistics.stdev(times_ms), 3),
        "mean_ms_1dp": round(statistics.mean(times_ms), 1),
        "std_ms_1dp": round(statistics.stdev(times_ms), 1),
        "median_ms": round(statistics.median(times_ms), 3),
        "min_ms": round(min(times_ms), 3),
        "max_ms": round(max(times_ms), 3),
        "warmup": warmup,
        "repeats": repeats,
        "all_ms": [round(x, 3) for x in times_ms],
    }


def main() -> None:
    assert torch.cuda.is_available(), "CUDA not available"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    gpu_vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
    print(f"GPU: {gpu_name} ({gpu_vram_gb} GB) | PyTorch {torch.__version__} | CUDA {torch.version.cuda}", flush=True)

    torch.manual_seed(42)
    pre = torch.randn(1, 3, 1024, 1024, device=device, dtype=torch.float32)
    post = torch.randn(1, 3, 1024, 1024, device=device, dtype=torch.float32)

    specs = [
        (
            "ChangeOS-R50",
            lambda: ChangeOSBaseline(num_damage_classes=2),
            "outputs/exp05_stage_c_final_baselines_and_seeds/changeos_r50/best_val.pt",
            "dense_logits",
        ),
        (
            "DamFormer-PVTv2-B2",
            lambda: DamFormerBaseline(num_damage_classes=2),
            "outputs/exp05_stage_c_final_baselines_and_seeds/damformer_pvtv2_b2/best_val.pt",
            "dense_logits",
        ),
        (
            "MambaBDA-Tiny",
            lambda: MambaBDABaseline(num_damage_classes=2, vmamba_ckpt_path=None),
            "outputs/exp01_vmamba_flagship_vs_mambabda/mambabda_tiny/best_val.pt",
            "mambabda",
        ),
        (
            "PRISM-BDA (Swin-Tiny)",
            lambda: PRISMBDAModel(
                backbone_name="swin_tiny",
                num_damage_classes=2,
                pretrained=False,
                use_parallax=True,
                use_exterior_ring=True,
                gated_exterior_ring=False,
            ),
            "outputs/exp02_cross_backbone_and_ablations/prism_swin_tiny/best_val.pt",
            "prism",
        ),
        (
            "PRISM-BDA (ConvNeXt-V2-Tiny)",
            lambda: PRISMBDAModel(
                backbone_name="convnextv2_tiny",
                num_damage_classes=2,
                pretrained=False,
                use_parallax=True,
                use_exterior_ring=True,
                gated_exterior_ring=False,
            ),
            "outputs/exp02_cross_backbone_and_ablations/prism_convnextv2_tiny/best_val.pt",
            "prism",
        ),
        (
            "PRISM-BDA V2 (VMamba-Tiny)",
            lambda: PRISMBDAModel(
                backbone_name="vmamba_tiny",
                num_damage_classes=2,
                pretrained=False,
                use_parallax=False,
                use_exterior_ring=True,
                gated_exterior_ring=True,
                la_tau=0.5,
            ),
            "outputs/exp04_prism_v2_orthogonal/v2_04_xbdpre_la05_replay035/best_val.pt",
            "prism",
        ),
    ]

    results = {}
    summary_6 = {}
    for name, builder, rel, kind in specs:
        p = REPO / rel
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
        model = builder()
        model.load_state_dict(ckpt["model"], strict=True)
        model.to(device).eval()

        params_m = round(sum(x.numel() for x in model.parameters()) / 1e6, 2)
        ckpt_mb = round(p.stat().st_size / (1024 * 1024), 1)

        if kind == "dense_logits":
            fn = lambda m=model: m.forward_logits(pre, post)
        elif kind == "mambabda":
            fn = lambda m=model: m.model(pre, post)
        elif kind == "prism":
            def _prism_fn(m=model):
                f_pre, f_post = m.encode_bitemporal(pre, post)
                fg_l, bnd_l = m.watershed_head(f_pre, out_hw=(1024, 1024))
                return fg_l, bnd_l, f_post
            fn = _prism_fn
        else:
            raise ValueError(kind)

        stats = bench_gpu_forward(fn, warmup=10, repeats=30)
        results[name] = {
            "checkpoint": rel,
            "params_m": params_m,
            "ckpt_mb": ckpt_mb,
            "gpu_forward_bf16_1024": stats,
        }
        summary_6[name] = {
            "params_m": params_m,
            "ckpt_mb": ckpt_mb,
            "gpu_forward_ms_mean": stats["mean_ms_1dp"],
            "gpu_forward_ms_std": stats["std_ms_1dp"],
        }
        print(
            f"[GPU] {name:30s} | {params_m:5.2f} M | {ckpt_mb:5.1f} MB | "
            f"{stats['mean_ms']:6.2f} +/- {stats['std_ms']:4.2f} ms "
            f"(1dp: {stats['mean_ms_1dp']:.1f} +/- {stats['std_ms_1dp']:.1f})",
            flush=True,
        )

        del model
        torch.cuda.empty_cache()

    # Real-tile CPU post-processing & instance_head breakdown on 30 real BRIGHT-Opt test tiles
    ds = UnifiedBDADataset(
        subset_dir=DATA_ROOT / "BRIGHT_Turkey",
        split_csv=REPO / "splits/bright_turkey_spatial_splits.csv",
        split="test",
        transform=None,
    )
    sample_indices = np.linspace(0, len(ds) - 1, min(30, len(ds)), dtype=int).tolist()
    real_tiles = []
    for idx in sample_indices:
        item = ds[idx]
        real_tiles.append(
            (item["sample_id"], item["pre_image"].unsqueeze(0).to(device), item["post_image"].unsqueeze(0).to(device))
        )
    print(f"\nLoaded {len(real_tiles)} real BRIGHT-Opt test tiles for post-processing breakdown.", flush=True)

    # 1) PRISM-BDA V2 (VMamba-Tiny) real-tile breakdown
    p_v2 = REPO / "outputs/exp04_prism_v2_orthogonal/v2_04_xbdpre_la05_replay035/best_val.pt"
    m_v2 = PRISMBDAModel(
        backbone_name="vmamba_tiny",
        num_damage_classes=2,
        pretrained=False,
        use_parallax=False,
        use_exterior_ring=True,
        gated_exterior_ring=True,
        la_tau=0.5,
    )
    m_v2.load_state_dict(torch.load(p_v2, map_location="cpu", weights_only=False)["model"], strict=True)
    m_v2.to(device).eval()

    prism_gpu_enc_ms, prism_cpu_ws_ms, prism_inst_head_ms, prism_total_ms, prism_n_inst = [], [], [], [], []
    with torch.no_grad():
        for _, tpre, tpost in real_tiles[:3]:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = m_v2.predict_tile(tpre, tpost)
        torch.cuda.synchronize()
        for sid, tpre, tpost in real_tiles:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                f_pre, f_post = m_v2.encode_bitemporal(tpre, tpost)
                fg_l, bnd_l = m_v2.watershed_head(f_pre, out_hw=(1024, 1024))
            torch.cuda.synchronize()
            t1 = time.perf_counter()

            fg_prob = torch.sigmoid(fg_l.float())[0].cpu().numpy()
            bnd_prob = torch.sigmoid(bnd_l.float())[0].cpu().numpy()
            pred_inst_map = extract_watershed_instances(fg_prob, bnd_prob, fg_thr=0.50, seed_thr=0.60, min_area_px=16)
            t2 = time.perf_counter()

            k_num = int(pred_inst_map.max())
            if k_num > 0:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    cls_logits, delta_p = m_v2.instance_head.forward_single_tile(
                        f_pre[0].float(), f_post[0].float(), pred_inst_map
                    )
                _ = F.softmax(cls_logits.float(), dim=-1).cpu().numpy()
            torch.cuda.synchronize()
            t3 = time.perf_counter()

            prism_gpu_enc_ms.append((t1 - t0) * 1000.0)
            prism_cpu_ws_ms.append((t2 - t1) * 1000.0)
            prism_inst_head_ms.append((t3 - t2) * 1000.0)
            prism_total_ms.append((t3 - t0) * 1000.0)
            prism_n_inst.append(k_num)

    del m_v2
    torch.cuda.empty_cache()

    # 2) MambaBDA-Tiny real-tile breakdown
    p_mb = REPO / "outputs/exp01_vmamba_flagship_vs_mambabda/mambabda_tiny/best_val.pt"
    m_mb = MambaBDABaseline(num_damage_classes=2, vmamba_ckpt_path=None)
    m_mb.load_state_dict(torch.load(p_mb, map_location="cpu", weights_only=False)["model"], strict=True)
    m_mb.to(device).eval()

    mb_gpu_ms, mb_cpu_cc_vote_ms, mb_total_ms, mb_n_inst = [], [], [], []
    with torch.no_grad():
        for _, tpre, tpost in real_tiles[:3]:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = m_mb.predict_tile(tpre, tpost)
        torch.cuda.synchronize()
        for sid, tpre, tpost in real_tiles:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loc_l, dam_l = m_mb.model(tpre, tpost)
            torch.cuda.synchronize()
            t1 = time.perf_counter()

            fg_prob = F.softmax(loc_l.float(), dim=1)[0, 1].cpu().numpy()
            dam_probs = F.softmax(dam_l.float(), dim=1)[0].cpu().numpy()
            pred_inst_map = extract_watershed_instances(fg_prob, bnd_prob=None, fg_thr=0.50, min_area_px=16)
            k_num = int(pred_inst_map.max())
            if k_num > 0:
                flat = pred_inst_map.ravel()
                cnt = np.bincount(flat, minlength=k_num + 1)[1:].astype(np.float64)
                fg_cls = dam_probs[1:]
                _ = np.stack(
                    [np.bincount(flat, weights=fg_cls[c].ravel(), minlength=k_num + 1)[1:] for c in range(2)], axis=1
                )
            t2 = time.perf_counter()

            mb_gpu_ms.append((t1 - t0) * 1000.0)
            mb_cpu_cc_vote_ms.append((t2 - t1) * 1000.0)
            mb_total_ms.append((t2 - t0) * 1000.0)
            mb_n_inst.append(k_num)

    del m_mb
    torch.cuda.empty_cache()

    def _agg(arr):
        return {
            "mean": round(statistics.mean(arr), 2),
            "std": round(statistics.stdev(arr), 2),
            "median": round(statistics.median(arr), 2),
            "min": round(min(arr), 2),
            "max": round(max(arr), 2),
        }

    mamba_ms = results["MambaBDA-Tiny"]["gpu_forward_bf16_1024"]["mean_ms"]
    prism_ms = results["PRISM-BDA V2 (VMamba-Tiny)"]["gpu_forward_bf16_1024"]["mean_ms"]
    ratio_exact = round(mamba_ms / prism_ms, 4)
    ratio_2dp = round(mamba_ms / prism_ms, 2)

    out = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "hardware": {
            "gpu_name": gpu_name,
            "gpu_vram_gb": gpu_vram_gb,
            "pytorch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "python_version": platform.python_version(),
            "cpu_count": os.cpu_count(),
        },
        "protocol": {
            "input_shape": [1, 3, 1024, 1024],
            "dtype": "bfloat16 (torch.amp.autocast)",
            "warmup": 10,
            "repeats": 30,
            "sync": "torch.cuda.synchronize() before and after each repeat",
            "scope": "pure GPU forward pass (excludes disk I/O and CPU post-processing)",
        },
        "speed_ratio_mambabda_over_prism_v2": {
            "exact": ratio_exact,
            "rounded_2dp": ratio_2dp,
            "using_1dp_table_means": round(
                summary_6["MambaBDA-Tiny"]["gpu_forward_ms_mean"]
                / summary_6["PRISM-BDA V2 (VMamba-Tiny)"]["gpu_forward_ms_mean"],
                2,
            ),
        },
        "model_efficiency_json": summary_6,
        "detailed_gpu_forward": results,
        "real_tile_postprocessing_audit_30_bright_opt_test_tiles": {
            "n_tiles": len(real_tiles),
            "prism_v2_vmamba_tiny": {
                "mean_instances_per_tile": round(statistics.mean(prism_n_inst), 1),
                "gpu_encode_and_watershed_head_ms": _agg(prism_gpu_enc_ms),
                "cpu_transfer_and_watershed_ms": _agg(prism_cpu_ws_ms),
                "dual_region_roi_and_classifier_ms": _agg(prism_inst_head_ms),
                "total_inference_excl_io_ms": _agg(prism_total_ms),
            },
            "mambabda_tiny": {
                "mean_instances_per_tile": round(statistics.mean(mb_n_inst), 1),
                "gpu_forward_ms": _agg(mb_gpu_ms),
                "cpu_transfer_8cc_and_vote_ms": _agg(mb_cpu_cc_vote_ms),
                "total_inference_excl_io_ms": _agg(mb_total_ms),
            },
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== SUMMARY ===", flush=True)
    print(f"Ratio MambaBDA / PRISM-V2: exact={ratio_exact:.4f} (2dp={ratio_2dp:.2f}x)", flush=True)
    print(
        "PRISM-V2 real-tile (30 BRIGHT-Opt test):",
        json.dumps(out["real_tile_postprocessing_audit_30_bright_opt_test_tiles"]["prism_v2_vmamba_tiny"], indent=2),
        flush=True,
    )
    print(
        "MambaBDA real-tile (30 BRIGHT-Opt test):",
        json.dumps(out["real_tile_postprocessing_audit_30_bright_opt_test_tiles"]["mambabda_tiny"], indent=2),
        flush=True,
    )
    print("Saved:", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()

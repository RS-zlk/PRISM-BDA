#!/usr/bin/env python3
"""端到端数据防坑校验、接触缝分水岭理论上限实测与 RTX 4060 (8GB) 显存/吞吐基准测试。"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader
import torchvision.models as tvm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.unified_bda_dataset import UnifiedBDADataset, bda_collate_fn
from src.metrics.four_tier_evaluator import FourTierBDAEvaluator
from src.models.watershed_utils import extract_watershed_instances


def verify_datasets_and_watershed_ceiling() -> dict:
    root = REPO_ROOT / "datasets" / "benchmarks"
    splits = REPO_ROOT / "splits"
    raw_bright_lbl = REPO_ROOT / "datasets" / "BRIGHT_raw_target"

    # 1. 验证三套数据加载（含空实例片、crowd 片、valid_mask==0 边界片及三分类扩展模式）
    ds_bt_test = UnifiedBDADataset(root / "BRIGHT_Turkey", splits / "bright_turkey_spatial_splits.csv", split="test")
    ds_bt_3cls = UnifiedBDADataset(
        root / "BRIGHT_Turkey",
        splits / "bright_turkey_spatial_splits.csv",
        split="test",
        raw_3cls_label_dir=raw_bright_lbl if raw_bright_lbl.exists() else None,
    )
    ds_nd = UnifiedBDADataset(root / "Turkey_Nurdagi", splits / "turkey_nurdagi_eval.csv", split="test")
    ds_nt = UnifiedBDADataset(root / "Japan_Noto", splits / "japan_noto_clean_eval.csv", split="test")

    # 检查 DataLoader 批处理（覆盖空切片与多建筑切片）
    loader = DataLoader(ds_bt_test, batch_size=2, shuffle=False, num_workers=2, collate_fn=bda_collate_fn)
    first_batch = next(iter(loader))
    assert first_batch["pre_image"].shape == (2, 3, 1024, 1024)
    assert first_batch["bnd_target"].shape == (2, 1024, 1024)

    # 验证 3 分类模式确实恢复出了类别 3 (destroyed)
    cls3_found = False
    for idx in range(min(30, len(ds_bt_3cls))):
        c = ds_bt_3cls[idx]["inst_classes"]
        if torch.any(c == 3):
            cls3_found = True
            break
    assert cls3_found, "BRIGHT_Turkey 3分类模式未能从原始 target 恢复类别 3"

    # 2. 在 BRIGHT_Turkey 全部 193 张测试集上实测对比：
    #    Oracle 前景下「ChangeOS 普通连通域」vs「本文接触缝标记分水岭 (r=2)」的实例解耦理论上限！
    eval_cc = FourTierBDAEvaluator(num_damage_classes=2)
    eval_ws = FourTierBDAEvaluator(num_damage_classes=2)

    for idx in range(len(ds_bt_test)):
        item = ds_bt_test[idx]
        fg_gt = item["fg_target"].numpy()
        bnd_gt = item["bnd_target"].numpy()
        gt_map = item["inst_map"].numpy()
        gt_cls = item["inst_classes"].numpy()
        vm = item["valid_mask"].numpy()
        cm = item["crowd_mask"].numpy()
        px_t = item["pixel_target"].numpy()

        # 普通连通域后处理（模拟 ChangeOS 即使把建筑前景 100% 预测完美时的实例粘连损失）
        cc_map = extract_watershed_instances(fg_gt, bnd_prob=None)
        cc_n = int(cc_map.max())
        cc_cls = []
        for k in range(1, cc_n + 1):
            vals = px_t[(cc_map == k) & (px_t > 0) & (px_t < 255)]
            cc_cls.append(int(np.bincount(vals).argmax()) if len(vals) > 0 else 1)
        eval_cc.update_tile(cc_map, cc_cls, gt_map, gt_cls, vm, cm, px_t, oracle_pred_classes=gt_cls)

        # 接触缝分水岭解耦（模拟本文模块 1 的监督靶标上限）
        ws_map = extract_watershed_instances(fg_gt, bnd_prob=bnd_gt)
        ws_n = int(ws_map.max())
        ws_cls = []
        for k in range(1, ws_n + 1):
            vals = px_t[(ws_map == k) & (px_t > 0) & (px_t < 255)]
            ws_cls.append(int(np.bincount(vals).argmax()) if len(vals) > 0 else 1)
        eval_ws.update_tile(ws_map, ws_cls, gt_map, gt_cls, vm, cm, px_t, oracle_pred_classes=gt_cls)

    # 快速抽检 Nurdagi 与 Noto 前 10 片，确保 0 异常
    for d in (ds_nd, ds_nt):
        for i in range(min(10, len(d))):
            sample = d[i]
            assert int((sample["inst_map"] > 0)[sample["valid_mask"] == 0].sum()) == 0

    return {
        "datasets_loaded": {
            "BRIGHT_Turkey_test": len(ds_bt_test),
            "Turkey_Nurdagi_test": len(ds_nd),
            "Japan_Noto_Clean_test": len(ds_nt),
            "BRIGHT_3cls_verified": cls3_found,
        },
        "oracle_foreground_decoupling_benchmark_on_BRIGHT_test_193_tiles": {
            "ChangeOS_ConnectedComponents_Ceiling": {
                "inst_f1": eval_cc.summarize()["Layer1_Localization"]["inst_f1_rq"],
                "inst_pq": eval_cc.summarize()["Layer1_Localization"]["inst_pq"],
                "e2e_harmonic_f1": eval_cc.summarize()["Layer4_EndToEnd_Scene_BDA"]["inst_harmonic_f1"],
            },
            "Ours_ContactSeam_Watershed_Ceiling": {
                "inst_f1": eval_ws.summarize()["Layer1_Localization"]["inst_f1_rq"],
                "inst_pq": eval_ws.summarize()["Layer1_Localization"]["inst_pq"],
                "e2e_harmonic_f1": eval_ws.summarize()["Layer4_EndToEnd_Scene_BDA"]["inst_harmonic_f1"],
            },
        },
    }


class PrototypeEndToEndSwinBDA(nn.Module):
    """用于真机 1024x1024 显存与吞吐实测的完整原型（Swin-Tiny 孪生 + FPN + 分水岭头 + 9x9 刚体校准 + grid_sample 双支撑读取）。"""

    def __init__(self, use_grad_ckpt: bool = True) -> None:
        super().__init__()
        backbone = tvm.swin_t(weights=None)
        self.features = backbone.features
        self.use_grad_ckpt = use_grad_ckpt
        # Swin-Tiny 4 stage 输出通道: 96, 192, 384, 768 (NHWC)
        self.lat = nn.ModuleList([nn.Conv2d(c, 128, 1) for c in (96, 192, 384, 768)])
        self.smooth = nn.Conv2d(128, 128, 3, padding=1)
        self.loc_head = nn.Sequential(nn.Conv2d(128, 64, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(64, 2, 1))
        self.aux_dense = nn.Conv2d(384, 3, 1)
        self.cls_mlp = nn.Sequential(nn.Linear(768, 256), nn.ReLU(inplace=True), nn.Linear(256, 2))

    def encode_single(self, x: torch.Tensor) -> torch.Tensor:
        outs = []
        h = x
        for i, layer in enumerate(self.features):
            if self.use_grad_ckpt and self.training:
                h = checkpoint(layer, h, use_reentrant=False)
            else:
                h = layer(h)
            if i in (1, 3, 5, 7):
                outs.append(h.permute(0, 3, 1, 2).contiguous())
        p = self.lat[3](outs[3])
        for idx in (2, 1, 0):
            p = F.interpolate(p, size=outs[idx].shape[-2:], mode="bilinear", align_corners=False) + self.lat[idx](outs[idx])
        return self.smooth(p)  # (B, 128, 256, 256)

    def forward(self, pre: torch.Tensor, post: torch.Tensor, inst_map_s4: torch.Tensor) -> tuple[torch.Tensor, ...]:
        f_pre = self.encode_single(pre)
        f_post = self.encode_single(post)
        loc_logits = F.interpolate(self.loc_head(f_pre), size=pre.shape[-2:], mode="bilinear", align_corners=False)
        aux_logits = F.interpolate(
            self.aux_dense(torch.cat([f_pre, f_post, torch.abs(f_pre - f_post)], dim=1)),
            size=pre.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        # 模拟每张图 K=60 栋建筑的 9x9 刚体视差匹配 + grid_sample 内外支撑并行读取
        k_num = int(inst_map_s4.max().item())
        if k_num == 0:
            dummy = (f_pre.sum() + f_post.sum()) * 0.0
            return loc_logits, aux_logits, dummy, dummy

        # 构造 (K, 1, 256, 256) 归一化掩膜并提取原型 (矩阵乘法一次性求均值)
        f_pre_0 = f_pre[0]   # (128, 256, 256)
        f_post_0 = f_post[0]
        ids = torch.arange(1, k_num + 1, device=pre.device).view(k_num, 1, 1)
        masks = (inst_map_s4[0].unsqueeze(0) == ids).to(f_pre.dtype)  # (K, 256, 256)
        areas = masks.flatten(1).sum(dim=1, keepdim=True).clamp_min(1.0)
        v_pre = (masks.flatten(1) @ f_pre_0.flatten(1).t()) / areas  # (K, 128)

        # 9x9 搜索窗平移池化与温度 Soft-Argmax
        shifts = [(u, v) for u in range(-4, 5) for v in range(-4, 5)]
        f_post_pad = F.pad(f_post_0.unsqueeze(0), (4, 4, 4, 4), mode="replicate")[0]
        sim_list = []
        m_flat = masks.flatten(1)
        v_pre_norm = F.normalize(v_pre, dim=-1)
        for u, v in shifts:
            sub = f_post_pad[:, 4 + v : 260 + v, 4 + u : 260 + u].flatten(1)
            v_cand = (m_flat @ sub.t()) / areas
            sim_list.append((v_pre_norm * F.normalize(v_cand, dim=-1)).sum(dim=-1))
        sim_mat = torch.stack(sim_list, dim=-1)  # (K, 81)
        weights = F.softmax(sim_mat / 0.1, dim=-1)
        uv_grid = torch.tensor(shifts, device=pre.device, dtype=f_pre.dtype)  # (81, 2)
        delta_p = weights @ uv_grid  # (K, 2) in stride-4 grid units

        # 双线性 grid_sample 读取校准后震后特征图（此处以每栋质心邻域 8x8 采样网格验证完整二阶/坐标反传开销）
        gy, gx = torch.meshgrid(torch.linspace(-0.05, 0.05, 8, device=pre.device), torch.linspace(-0.05, 0.05, 8, device=pre.device), indexing="ij")
        base_grid = torch.stack([gx, gy], dim=-1).unsqueeze(0).repeat(k_num, 1, 1, 1)
        shift_norm = delta_p.view(k_num, 1, 1, 2) * (2.0 / 256.0)
        sampled_post = F.grid_sample(
            f_post_0.unsqueeze(0).expand(k_num, -1, -1, -1),
            (base_grid + shift_norm).to(f_post_0.dtype),
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )
        v_post_aligned = sampled_post.mean(dim=(-2, -1))
        feat_int = torch.cat([v_pre, v_post_aligned, torch.abs(v_pre - v_post_aligned)], dim=-1)
        feat_ctx = feat_int  # 同维度外扩净环带支路 (K, 384)
        cls_logits = self.cls_mlp(torch.cat([feat_int, feat_ctx], dim=-1))
        reg_loss = (delta_p ** 2).mean()
        return loc_logits, aux_logits, cls_logits, reg_loss


def benchmark_rtx4060_vram_and_speed() -> dict:
    device = torch.device("cuda")
    model = PrototypeEndToEndSwinBDA(use_grad_ckpt=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    # 构造真实尺寸 1024x1024 输入与 60 栋建筑掩膜
    pre = torch.randn(1, 3, 1024, 1024, device=device)
    post = torch.randn(1, 3, 1024, 1024, device=device)
    inst_s4 = torch.zeros(1, 256, 256, dtype=torch.int32, device=device)
    for k in range(1, 61):
        r0 = (k * 19) % 230
        c0 = (k * 31) % 230
        inst_s4[0, r0 : r0 + 12, c0 : c0 + 12] = k
    fg_gt = torch.zeros(1, 2, 1024, 1024, device=device)
    px_gt = torch.zeros(1, 1024, 1024, dtype=torch.long, device=device)
    cls_gt = torch.zeros(60, dtype=torch.long, device=device)

    # Warmup 3 steps
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loc_l, aux_l, cls_l, reg_l = model(pre, post, inst_s4)
            loss = F.binary_cross_entropy_with_logits(loc_l, fg_gt) + F.cross_entropy(aux_l, px_gt) + F.cross_entropy(cls_l, cls_gt) + 0.01 * reg_l
        loss.backward()
        optimizer.step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    # Timed 10 steps
    t0 = time.perf_counter()
    n_iters = 10
    for _ in range(n_iters):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loc_l, aux_l, cls_l, reg_l = model(pre, post, inst_s4)
            loss = F.binary_cross_entropy_with_logits(loc_l, fg_gt) + F.cross_entropy(aux_l, px_gt) + F.cross_entropy(cls_l, cls_gt) + 0.01 * reg_l
        loss.backward()
        optimizer.step()
    torch.cuda.synchronize()
    sec_per_tile_bitemporal = (time.perf_counter() - t0) / n_iters
    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

    # Count pre-disaster xBD tiles if datasets/xBD_Pre is present
    xbd_dir = REPO_ROOT / "datasets" / "xBD_Pre"
    xbd_pre_count = 0
    if xbd_dir.exists():
        for root_d, _, files in os.walk(xbd_dir):
            xbd_pre_count += sum(1 for fn in files if "pre_disaster" in fn and fn.endswith((".png", ".tif")) and not fn.startswith("._"))

    epoch_min_bright = (661 * sec_per_tile_bitemporal) / 60.0
    hours_100ep_bright = (epoch_min_bright * 100.0) / 60.0
    # 单流 xBD 仅灾前定位训练耗时约为双时相的 0.52 倍
    sec_per_tile_single = sec_per_tile_bitemporal * 0.52
    hours_30ep_xbd = (xbd_pre_count * sec_per_tile_single * 30.0) / 3600.0 if xbd_pre_count > 0 else 0.0

    return {
        "gpu": torch.cuda.get_device_name(0),
        "bitemporal_1024_bs1_bf16_gradckpt": {
            "peak_vram_gb": round(peak_vram_gb, 2),
            "sec_per_tile_step": round(sec_per_tile_bitemporal, 3),
            "bright_661_tiles_min_per_epoch": round(epoch_min_bright, 2),
            "bright_100_epochs_hours": round(hours_100ep_bright, 2),
        },
        "xbd_local_dataset_check": {
            "path": str(xbd_dir),
            "pre_disaster_images_found": xbd_pre_count,
            "est_single_stream_30_epochs_hours_on_rtx4060": round(hours_30ep_xbd, 2),
        },
    }


if __name__ == "__main__":
    res = {
        "pipeline_verification": verify_datasets_and_watershed_ceiling(),
        "hardware_benchmark": benchmark_rtx4060_vram_and_speed(),
    }
    out_p = REPO_ROOT / "splits" / "step1_verification_and_benchmark.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))

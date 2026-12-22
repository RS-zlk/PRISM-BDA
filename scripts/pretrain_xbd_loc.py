#!/usr/bin/env python3
"""Stage-0：在 xBD 全球 9,168 张多灾种灾前影像上预训练 VMamba-Tiny + FPN + 接触缝分水岭定位头。

严格红线：
- 仅使用 *_pre_disaster.png 与 *_pre_disaster.json 建筑轮廓，绝不使用任何灾后影像或损毁标签；
- 模块命名与 PRISMBDAModel 完全对齐 (backbone / fpn / watershed_head)，产出 best_xbd_loc.pt 无缝供下游 BDA 微调加载；
- 训练结束后额外输出 Stage-0 权重在 BRIGHT_Turkey / Turkey_Nurdagi / Japan_Noto 三套测试集上的零样本 Layer 1 定位诊断。
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.optimize  # noqa: F401
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.unified_bda_dataset import UnifiedBDADataset
from src.data.xbd_pre_dataset import XBDPreLocalizationDataset
from src.metrics.four_tier_evaluator import FourTierBDAEvaluator
from src.models.backbones import UnifiedBackbone
from src.models.losses import BCEDiceLoss, BCETverskyLoss
from src.models.prism_heads import BitemporalFPNNeck, ContactWatershedHead
from src.models.watershed_utils import extract_watershed_instances


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class XBDPreLocModel(nn.Module):
    """与 PRISMBDAModel 共享相同前缀键名 (backbone / fpn / watershed_head) 的灾前定位预训练封装。"""

    def __init__(self, backbone_name: str = "vmamba_tiny", vmamba_ckpt_path: str | Path | None = None, feat_dim: int = 128) -> None:
        super().__init__()
        self.backbone = UnifiedBackbone(backbone_name=backbone_name, pretrained=True, vmamba_ckpt_path=vmamba_ckpt_path)
        self.fpn = BitemporalFPNNeck(self.backbone.out_channels, out_dim=feat_dim)
        self.watershed_head = ContactWatershedHead(in_dim=feat_dim)
        self.fg_loss_fn = BCETverskyLoss(alpha=0.3, beta=0.7)
        self.bnd_loss_fn = BCEDiceLoss(pos_weight=6.0)

    def backbone_parameters(self) -> list[nn.Parameter]:
        return list(self.backbone.parameters())

    def head_parameters(self) -> list[nn.Parameter]:
        bb_ids = {id(p) for p in self.backbone.parameters()}
        return [p for p in self.parameters() if id(p) not in bb_ids]

    def forward_train(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        img = batch["image"]
        _, _, h, w = img.shape
        f_pre = self.fpn.forward_single(self.backbone(img))
        fg_logits, bnd_logits = self.watershed_head(f_pre, out_hw=(h, w))
        vm = batch["valid_mask"]
        loss_fg = self.fg_loss_fn(fg_logits, batch["fg_target"], vm)
        loss_bnd = self.bnd_loss_fn(bnd_logits, batch["bnd_target"], vm)
        return {"loss": loss_fg + loss_bnd, "loss_fg": loss_fg.detach(), "loss_bnd": loss_bnd.detach()}

    @torch.no_grad()
    def predict_instances(self, img: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        _, _, h, w = img.shape
        f_pre = self.fpn.forward_single(self.backbone(img))
        fg_logits, bnd_logits = self.watershed_head(f_pre, out_hw=(h, w))
        fg_p = torch.sigmoid(fg_logits.float())[0].cpu().numpy()
        bnd_p = torch.sigmoid(bnd_logits.float())[0].cpu().numpy()
        inst = extract_watershed_instances(fg_p, bnd_p, fg_thr=0.50, seed_thr=0.60, min_area_px=16)
        return inst, (inst > 0).astype(np.int64)


@torch.no_grad()
def evaluate_xbd_hold(model: XBDPreLocModel, dataset: XBDPreLocalizationDataset, device: torch.device) -> dict[str, Any]:
    model.eval()
    ev = FourTierBDAEvaluator(num_damage_classes=2)
    for i in range(len(dataset)):
        item = dataset[i]
        img = item["image"].unsqueeze(0).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred_inst, pred_px = model.predict_instances(img)
        gt_inst = item["inst_map"].numpy()
        g_num = int(gt_inst.max())
        p_num = int(pred_inst.max())
        ev.update_tile(
            pred_inst_map=pred_inst,
            pred_inst_classes=[1] * p_num,
            gt_inst_map=gt_inst,
            gt_inst_classes=np.ones(g_num, dtype=np.int64),
            valid_mask=item["valid_mask"].numpy(),
            crowd_mask=np.zeros_like(gt_inst, dtype=np.uint8),
            gt_pixel_target=(gt_inst > 0).astype(np.int64),
            pred_pixel_map=pred_px,
            oracle_pred_classes=[1] * g_num,
        )
    return ev.summarize()["Layer1_Localization"]


@torch.no_grad()
def evaluate_target_zeroshot_loc(model: XBDPreLocModel, dataset: UnifiedBDADataset, device: torch.device) -> dict[str, Any]:
    model.eval()
    ev = FourTierBDAEvaluator(num_damage_classes=2)
    for i in range(len(dataset)):
        item = dataset[i]
        img = item["pre_image"].unsqueeze(0).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred_inst, pred_px = model.predict_instances(img)
        gt_inst = item["inst_map"].numpy()
        g_num = int(gt_inst.max())
        p_num = int(pred_inst.max())
        ev.update_tile(
            pred_inst_map=pred_inst,
            pred_inst_classes=[1] * p_num,
            gt_inst_map=gt_inst,
            gt_inst_classes=item["inst_classes"].numpy(),
            valid_mask=item["valid_mask"].numpy(),
            crowd_mask=item["crowd_mask"].numpy(),
            gt_pixel_target=item["pixel_target"].numpy(),
            pred_pixel_map=pred_px,
            oracle_pred_classes=[1] * g_num,
        )
    return ev.summarize()["Layer1_Localization"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage-0 xBD 灾前建筑实例定位与接触缝预训练")
    p.add_argument("--xbd-root", type=Path, default=REPO_ROOT / "datasets" / "xBD_Pre")
    p.add_argument("--target-dataset-root", type=Path, default=REPO_ROOT / "datasets" / "benchmarks")
    p.add_argument("--splits-dir", type=Path, default=REPO_ROOT / "splits")
    p.add_argument("--vmamba-ckpt", type=Path, default=REPO_ROOT / "weights" / "vssm_tiny_0230_ckpt_epoch_262.pth")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr-backbone", type=float, default=7.5e-5)
    p.add_argument("--lr-head", type=float, default=1.5e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--val-interval", type=int, default=3)
    p.add_argument("--val-max-samples", type=int, default=300)
    p.add_argument("--num-workers", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-steps-per-epoch", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")

    with open(args.output_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, f, indent=2, ensure_ascii=False)

    train_ds = XBDPreLocalizationDataset(args.xbd_root, splits=("train", "tier3"), augment=True)
    val_ds = XBDPreLocalizationDataset(args.xbd_root, splits=("hold",), augment=False, max_samples=args.val_max_samples, seed=args.seed)
    print(f"[xBD-Pre] 训练集={len(train_ds)} 张全球多灾种灾前影像 | 验证集(hold子集)={len(val_ds)} 张", flush=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        drop_last=True,
    )

    model = XBDPreLocModel(backbone_name="vmamba_tiny", vmamba_ckpt_path=args.vmamba_ckpt).to(device)
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in model.backbone_parameters() if p.requires_grad], "lr": args.lr_backbone},
            {"params": [p for p in model.head_parameters() if p.requires_grad], "lr": args.lr_head},
        ],
        weight_decay=args.weight_decay,
    )

    def lr_lambda(ep: int) -> float:
        warmup = 1
        if ep < warmup:
            return float(ep + 1) / float(warmup)
        progress = float(ep - warmup) / float(max(1, args.epochs - warmup))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    start_epoch = 1
    best_f1 = -1.0
    last_ckpt = args.output_dir / "last_xbd_loc.pt"
    best_ckpt = args.output_dir / "best_xbd_loc.pt"
    if last_ckpt.exists():
        ck = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        start_epoch = int(ck["epoch"]) + 1
        best_f1 = float(ck.get("best_f1", -1.0))
        print(f"[Resume xBD-Pre] 从 Epoch {start_epoch} 继续 (best_inst_f1={best_f1:.2f})", flush=True)

    history_path = args.output_dir / "metrics_history.jsonl"
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        t0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        optimizer.zero_grad(set_to_none=True)

        run_loss = 0.0
        run_fg = 0.0
        run_bnd = 0.0
        n_steps = 0
        total_steps = len(train_loader) if args.max_steps_per_epoch == 0 else min(len(train_loader), args.max_steps_per_epoch)

        for step_idx, batch in enumerate(train_loader, start=1):
            if args.max_steps_per_epoch > 0 and step_idx > args.max_steps_per_epoch:
                break
            batch_gpu = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model.forward_train(batch_gpu)
                loss = out["loss"] / float(args.grad_accum)
            loss.backward()
            run_loss += float(out["loss"].item())
            run_fg += float(out["loss_fg"].item())
            run_bnd += float(out["loss_bnd"].item())
            n_steps += 1

            if step_idx % args.grad_accum == 0 or step_idx == total_steps:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        scheduler.step()
        ep_sec = time.perf_counter() - t0
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        rec: dict[str, Any] = {
            "epoch": epoch,
            "avg_loss": round(run_loss / max(1, n_steps), 4),
            "avg_fg": round(run_fg / max(1, n_steps), 4),
            "avg_bnd": round(run_bnd / max(1, n_steps), 4),
            "lr_head": round(optimizer.param_groups[1]["lr"], 7),
            "epoch_sec": round(ep_sec, 1),
            "peak_vram_gb": round(peak_gb, 2),
        }

        if epoch % args.val_interval == 0 or epoch == args.epochs:
            val_loc = evaluate_xbd_hold(model, val_ds, device)
            rec["hold_inst_f1"] = val_loc["inst_f1_rq"]
            rec["hold_inst_pq"] = val_loc["inst_pq"]
            rec["hold_pixel_f1"] = val_loc["pixel_fg_f1"]
            if float(val_loc["inst_f1_rq"]) > best_f1:
                best_f1 = float(val_loc["inst_f1_rq"])
                torch.save({"epoch": epoch, "best_f1": best_f1, "model": model.state_dict(), "val_loc": val_loc}, best_ckpt)
                rec["saved_new_best"] = True

        torch.save(
            {"epoch": epoch, "best_f1": best_f1, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()},
            last_ckpt,
        )
        with open(history_path, "a", encoding="utf-8") as hf:
            hf.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(json.dumps(rec, ensure_ascii=False), flush=True)

    # 预训练完成后，直接诊断 Stage-0 权重在三套目标测试集上的零样本 Layer 1 定位表现
    if best_ckpt.exists():
        ck = torch.load(best_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        best_ep = ck["epoch"]
    else:
        best_ep = args.epochs

    print(f"[Stage-0 Zero-Shot Loc Eval] 加载最佳权重 (Epoch {best_ep}) 评估三套目标测试集零样本定位...", flush=True)
    ds_bt = UnifiedBDADataset(args.target_dataset_root / "BRIGHT_Turkey", args.splits_dir / "bright_turkey_spatial_splits.csv", split="test")
    ds_nd = UnifiedBDADataset(args.target_dataset_root / "Turkey_Nurdagi", args.splits_dir / "turkey_nurdagi_eval.csv", split="test")
    ds_nt = UnifiedBDADataset(args.target_dataset_root / "Japan_Noto", args.splits_dir / "japan_noto_clean_eval.csv", split="test")
    diag = {
        "best_epoch": best_ep,
        "BRIGHT_Turkey_Test_ZeroShot_Loc": evaluate_target_zeroshot_loc(model, ds_bt, device),
        "Turkey_Nurdagi_ZeroShot_Loc": evaluate_target_zeroshot_loc(model, ds_nd, device),
        "Japan_Noto_Clean_ZeroShot_Loc": evaluate_target_zeroshot_loc(model, ds_nt, device),
    }
    out_diag = args.output_dir / "stage0_zeroshot_loc_eval.json"
    out_diag.write_text(json.dumps(diag, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Done] Stage-0 xBD-Pre 预训练与零样本定位诊断完成: {out_diag}", flush=True)


if __name__ == "__main__":
    main()

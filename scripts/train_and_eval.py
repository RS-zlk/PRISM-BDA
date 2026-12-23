#!/usr/bin/env python3
"""双时相实例级建筑损毁评估统一训练与三数据集自动四层评测主程序（V1/V2 全兼容）。

V2 核心增强（全部通过显式 CLI 参数控制，默认 100% 兼容 V1 行为）：
- --gated-exterior-ring：启用零初始化门控残差净外环融合，抑制 96% 无外溢建筑周边噪声稀释；
- --la-tau <float>：启用无手工类别权重的 Logit Adjustment 先验校准损失（如 0.5），自动按训练集真实先验计算；
- --proposal-start-ratio <float>：可调在线分水岭微调启动比例（45 轮推荐 0.55 即第 26 轮）；
- --xbd-replay-root / --xbd-replay-weight：分步反传（Split-Backward）抗遗忘 xBD-Pre 灾前定位回放，零额外峰值显存；
- 终评期严格在 BRIGHT_Turkey_Val 上网格搜索最优 Layer-4 端到端阈值，并同时输出 0.50 与 Val 校准双口径全量报告。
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
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.unified_bda_dataset import UnifiedBDADataset, bda_collate_fn
from src.data.xbd_pre_dataset import XBDPreLocalizationDataset
from src.metrics.four_tier_evaluator import FourTierBDAEvaluator
from src.models.external_baselines import ChangeOSBaseline, DamFormerBaseline
from src.models.prism_bda import MambaBDABaseline, PRISMBDAModel


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class BitemporalTrainTransform:
    """双时相严格同步几何翻转/旋转 + 独立温和辐射抖动。"""

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        pre = sample["pre_rgb"]
        post = sample["post_rgb"]
        sem = sample["sem_label"]
        vm = sample["valid_mask"]
        inst = sample["inst_map"]
        crowd = sample["crowd_mask"]

        if random.random() < 0.5:
            pre = np.ascontiguousarray(pre[:, ::-1])
            post = np.ascontiguousarray(post[:, ::-1])
            sem = np.ascontiguousarray(sem[:, ::-1])
            vm = np.ascontiguousarray(vm[:, ::-1])
            inst = np.ascontiguousarray(inst[:, ::-1])
            crowd = np.ascontiguousarray(crowd[:, ::-1])

        if random.random() < 0.5:
            pre = np.ascontiguousarray(pre[::-1, :])
            post = np.ascontiguousarray(post[::-1, :])
            sem = np.ascontiguousarray(sem[::-1, :])
            vm = np.ascontiguousarray(vm[::-1, :])
            inst = np.ascontiguousarray(inst[::-1, :])
            crowd = np.ascontiguousarray(crowd[::-1, :])

        k_rot = random.randint(0, 3)
        if k_rot > 0:
            pre = np.ascontiguousarray(np.rot90(pre, k_rot))
            post = np.ascontiguousarray(np.rot90(post, k_rot))
            sem = np.ascontiguousarray(np.rot90(sem, k_rot))
            vm = np.ascontiguousarray(np.rot90(vm, k_rot))
            inst = np.ascontiguousarray(np.rot90(inst, k_rot))
            crowd = np.ascontiguousarray(np.rot90(crowd, k_rot))

        if random.random() < 0.7:
            for name in ("pre", "post"):
                img = pre if name == "pre" else post
                alpha = random.uniform(0.88, 1.12)
                beta = random.uniform(-12.0, 12.0)
                aug = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
                aug[vm == 0] = 0
                if name == "pre":
                    pre = aug
                else:
                    post = aug

        return {
            "pre_rgb": pre,
            "post_rgb": post,
            "sem_label": sem,
            "valid_mask": vm,
            "inst_map": inst,
            "crowd_mask": crowd,
        }


def compute_train_class_priors(train_ds: UnifiedBDADataset, num_classes: int) -> list[float]:
    """从训练集 CSV 直接读取真实实例类别先验（零耗时，严禁窥视验证/测试集）。"""
    if num_classes == 2:
        intact = 0
        damaged = 0
        for r in train_ds.records:
            intact += int(r.get("n_intact", 0) or 0)
            if "n_damaged_2cls" in r and r["n_damaged_2cls"] != "":
                damaged += int(r["n_damaged_2cls"])
            elif "n_damaged" in r and r["n_damaged"] != "":
                damaged += int(r["n_damaged"])
            elif "n_damaged_orig" in r or "n_destroyed_orig" in r:
                damaged += int(r.get("n_damaged_orig", 0) or 0) + int(r.get("n_destroyed_orig", 0) or 0)
        total = max(1, intact + damaged)
        if intact > 0 and damaged > 0:
            return [intact / total, damaged / total]
        print(
            "[WARN] compute_train_class_priors: failed to read positive intact/damaged counts "
            "from split CSV (expected n_intact and n_damaged_2cls/n_damaged); "
            "falling back to default [0.9593, 0.0407].",
            flush=True,
        )
    return [0.9593, 0.0407] if num_classes == 2 else [0.95, 0.025, 0.025]


def build_model(
    arch: str,
    num_classes: int,
    vmamba_ckpt: Path,
    use_watershed: bool = True,
    use_parallax: bool = True,
    use_exterior_ring: bool = True,
    gated_exterior_ring: bool = False,
    ctx_alpha_init: float = 0.0,
    la_tau: float = 0.0,
    class_priors: list[float] | None = None,
) -> torch.nn.Module:
    arch = arch.lower()
    if arch == "mambabda_tiny":
        return MambaBDABaseline(num_damage_classes=num_classes, vmamba_ckpt_path=vmamba_ckpt)
    if arch == "changeos_r50":
        return ChangeOSBaseline(num_damage_classes=num_classes)
    if arch == "damformer_pvtv2_b2":
        return DamFormerBaseline(num_damage_classes=num_classes)
    kw = dict(
        num_damage_classes=num_classes,
        use_watershed=use_watershed,
        use_parallax=use_parallax,
        use_exterior_ring=use_exterior_ring,
        gated_exterior_ring=gated_exterior_ring,
        ctx_alpha_init=ctx_alpha_init,
        la_tau=la_tau,
        class_priors=class_priors,
    )
    if arch == "prism_vmamba_tiny":
        return PRISMBDAModel(backbone_name="vmamba_tiny", vmamba_ckpt_path=vmamba_ckpt, **kw)
    if arch == "prism_convnextv2_tiny":
        return PRISMBDAModel(backbone_name="convnextv2_tiny", **kw)
    if arch == "prism_swin_tiny":
        return PRISMBDAModel(backbone_name="swin_tiny", **kw)
    raise ValueError(f"未知模型架构: {arch}")


@torch.no_grad()
def evaluate_dataset(
    model: torch.nn.Module,
    dataset: UnifiedBDADataset,
    device: torch.device,
    num_classes: int,
    dmg_threshold: float = 0.50,
) -> dict[str, Any]:
    model.eval()
    evaluator = FourTierBDAEvaluator(num_damage_classes=num_classes)
    for idx in range(len(dataset)):
        item = dataset[idx]
        pre = item["pre_image"].unsqueeze(0).to(device, non_blocking=True)
        post = item["post_image"].unsqueeze(0).to(device, non_blocking=True)
        gt_inst_np = item["inst_map"].numpy()

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred = model.predict_tile(pre, post, gt_inst_map=gt_inst_np, dmg_threshold=dmg_threshold)

        evaluator.update_tile(
            pred_inst_map=pred["pred_inst_map"],
            pred_inst_classes=pred["pred_inst_classes"],
            gt_inst_map=gt_inst_np,
            gt_inst_classes=item["inst_classes"].numpy(),
            valid_mask=item["valid_mask"].numpy(),
            crowd_mask=item["crowd_mask"].numpy(),
            gt_pixel_target=item["pixel_target"].numpy(),
            pred_pixel_map=pred["pred_pixel_map"],
            oracle_pred_classes=pred["oracle_pred_classes"],
        )
    return evaluator.summarize()


@torch.no_grad()
def calibrate_layer4_threshold_on_val(
    model: torch.nn.Module,
    val_ds: UnifiedBDADataset,
    device: torch.device,
    num_classes: int,
) -> tuple[float, dict[str, Any]]:
    """严格仅在 BRIGHT_Turkey_Val 上缓存一次前向预测，网格搜索最大化 Layer-4 Inst xView2 的最优阈值。"""
    if num_classes != 2:
        return 0.50, {}
    model.eval()
    cached = []
    for idx in range(len(val_ds)):
        item = val_ds[idx]
        pre = item["pre_image"].unsqueeze(0).to(device, non_blocking=True)
        post = item["post_image"].unsqueeze(0).to(device, non_blocking=True)
        gt_inst_np = item["inst_map"].numpy()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred = model.predict_tile(pre, post, gt_inst_map=gt_inst_np, dmg_threshold=0.50)
        cached.append((item, pred))

    best_thr = 0.50
    best_score = -1.0
    best_summary: dict[str, Any] = {}
    for thr in [round(x, 2) for x in np.linspace(0.10, 0.80, 15)]:
        ev = FourTierBDAEvaluator(num_damage_classes=2)
        for item, pred in cached:
            p_inst = pred["pred_inst_map"]
            p_probs = pred.get("pred_inst_dmg_probs", [])
            o_probs = pred.get("oracle_pred_dmg_probs", [])
            p_cls = [2 if p >= thr else 1 for p in p_probs]
            o_cls = [2 if p >= thr else 1 for p in o_probs] if o_probs is not None else None
            if len(p_cls) > 0:
                lut = np.array([0] + p_cls, dtype=np.int64)
                p_px = lut[p_inst]
            else:
                p_px = np.zeros_like(p_inst, dtype=np.int64)
            ev.update_tile(
                pred_inst_map=p_inst,
                pred_inst_classes=p_cls,
                gt_inst_map=item["inst_map"].numpy(),
                gt_inst_classes=item["inst_classes"].numpy(),
                valid_mask=item["valid_mask"].numpy(),
                crowd_mask=item["crowd_mask"].numpy(),
                gt_pixel_target=item["pixel_target"].numpy(),
                pred_pixel_map=p_px,
                oracle_pred_classes=o_cls,
            )
        summ = ev.summarize()
        score = float(summ["Layer4_EndToEnd_Scene_BDA"]["inst_xview2_overall"])
        if score > best_score:
            best_score = score
            best_thr = float(thr)
            best_summary = summ
    return best_thr, best_summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="训练并全量四层评测双时相 BDA 模型（V1/V2 全兼容）")
    p.add_argument("--arch", type=str, required=True, choices=["mambabda_tiny", "changeos_r50", "damformer_pvtv2_b2", "prism_vmamba_tiny", "prism_convnextv2_tiny", "prism_swin_tiny"])
    p.add_argument("--dataset-root", type=Path, default=REPO_ROOT / "datasets" / "benchmarks")
    p.add_argument("--splits-dir", type=Path, default=REPO_ROOT / "splits")
    p.add_argument("--vmamba-ckpt", type=Path, default=REPO_ROOT / "weights" / "vssm_tiny_0230_ckpt_epoch_262.pth")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr-head", type=float, default=1.5e-4)
    p.add_argument("--lr-backbone", type=float, default=7.5e-5)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--val-interval", type=int, default=5)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--num-classes", type=int, default=2, choices=[2, 3])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--disable-watershed", action="store_true", help="消融开关：禁用接触缝分水岭，退化为普通连通域")
    p.add_argument("--disable-parallax", action="store_true", help="消融开关：禁用无监督刚体视差校准 (Δp=0)")
    p.add_argument("--disable-exterior-ring", action="store_true", help="消融开关：禁用排他性净外扩环带，仅使用内部特征")
    p.add_argument("--gated-exterior-ring", action="store_true", help="V2：启用门控残差净外环融合")
    p.add_argument("--ctx-alpha-init", type=float, default=0.0, help="门控残差缩放因子 ctx_alpha 初始值（默认 0.0；P0 修复实验用 0.1）")
    p.add_argument("--no-wd-ctx-alpha", action="store_true", help="对 ctx_alpha 参数关闭 AdamW weight decay")
    p.add_argument("--la-tau", type=float, default=0.0, help="V2：Logit Adjustment 先验平滑系数 (>0 时替换手工加权 FocalLoss，推荐 0.5)")
    p.add_argument("--class-priors", type=str, default=None, help="可选：显式指定逗号分隔的类别先验（例如 '0.9593,0.0407'）；未指定时自动从训练集 CSV 统计")
    p.add_argument("--proposal-start-ratio", type=float, default=0.70, help="开启在线分水岭预测实例微调的轮次比例（45 轮推荐 0.55）")
    p.add_argument("--init-loc-ckpt", type=Path, default=None, help="可选：从 Stage-0 xBD-Pre 灾前定位预训练权重初始化")
    p.add_argument("--xbd-replay-root", type=Path, default=None, help="V2：可选 xBD_Pre 目录，开启分步反传抗遗忘灾前定位回放")
    p.add_argument("--xbd-replay-weight", type=float, default=0.35, help="V2：抗遗忘灾前定位回放损失权重 λ_replay")
    p.add_argument("--xbd-replay-batch-size", type=int, default=4, help="V2：抗遗忘回放单步 batch size")
    p.add_argument("--max-steps-per-epoch", type=int, default=0, help="仅用于冒烟测试限制步数，0 表示全量")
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

    bt_dir = args.dataset_root / "BRIGHT_Turkey"
    bt_csv = args.splits_dir / "bright_turkey_spatial_splits.csv"
    train_ds = UnifiedBDADataset(bt_dir, bt_csv, split="train", transform=BitemporalTrainTransform())
    val_ds = UnifiedBDADataset(bt_dir, bt_csv, split="val", transform=None)
    if args.class_priors:
        class_priors = [float(x.strip()) for x in args.class_priors.split(",") if x.strip()]
        if len(class_priors) != args.num_classes:
            raise ValueError(f"--class-priors 长度 ({len(class_priors)}) 与 --num-classes ({args.num_classes}) 不一致")
    else:
        class_priors = compute_train_class_priors(train_ds, args.num_classes)

    cfg_dump = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    cfg_dump["computed_train_class_priors"] = [round(x, 6) for x in class_priors]
    with open(args.output_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg_dump, f, indent=2, ensure_ascii=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        collate_fn=bda_collate_fn,
    )

    xbd_loader = None
    if args.xbd_replay_root is not None and args.xbd_replay_weight > 0.0:
        xbd_ds = XBDPreLocalizationDataset(args.xbd_replay_root, splits=("train", "tier3"), augment=True)
        xbd_loader = DataLoader(
            xbd_ds,
            batch_size=args.xbd_replay_batch_size,
            shuffle=True,
            num_workers=max(2, args.num_workers // 2),
            pin_memory=True,
            persistent_workers=True,
            drop_last=True,
        )
        print(f"[xBD Replay] 启用分步反传抗遗忘灾前定位回放: N={len(xbd_ds)}, bs={args.xbd_replay_batch_size}, λ={args.xbd_replay_weight}", flush=True)

    model = build_model(
        args.arch,
        args.num_classes,
        args.vmamba_ckpt,
        use_watershed=not args.disable_watershed,
        use_parallax=not args.disable_parallax,
        use_exterior_ring=not args.disable_exterior_ring,
        gated_exterior_ring=args.gated_exterior_ring,
        ctx_alpha_init=args.ctx_alpha_init,
        la_tau=args.la_tau,
        class_priors=class_priors,
    ).to(device)
    if args.init_loc_ckpt is not None and not (args.output_dir / "last.pt").exists():
        assert hasattr(model, "load_localization_pretrain"), f"--init-loc-ckpt 不支持架构 {args.arch}"
        model.load_localization_pretrain(args.init_loc_ckpt)

    no_wd_ids = set()
    if args.no_wd_ctx_alpha and isinstance(model, PRISMBDAModel) and model.instance_head.gated_exterior_ring:
        no_wd_ids.add(id(model.instance_head.ctx_alpha))
    param_groups = [
        {"params": [p for p in model.backbone_parameters() if p.requires_grad], "lr": args.lr_backbone, "weight_decay": args.weight_decay},
        {"params": [p for p in model.head_parameters() if p.requires_grad and id(p) not in no_wd_ids], "lr": args.lr_head, "weight_decay": args.weight_decay},
    ]
    if no_wd_ids:
        param_groups.append({"params": [model.instance_head.ctx_alpha], "lr": args.lr_head, "weight_decay": 0.0})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)

    def lr_lambda(ep: int) -> float:
        warmup = min(3, max(1, args.epochs // 10))
        if ep < warmup:
            return float(ep + 1) / float(warmup)
        progress = float(ep - warmup) / float(max(1, args.epochs - warmup))
        return max(0.01, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    start_epoch = 1
    best_score = -1.0
    last_ckpt = args.output_dir / "last.pt"
    best_ckpt = args.output_dir / "best_val.pt"
    if last_ckpt.exists():
        ckpt_data = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt_data["model"])
        optimizer.load_state_dict(ckpt_data["optimizer"])
        scheduler.load_state_dict(ckpt_data["scheduler"])
        start_epoch = int(ckpt_data["epoch"]) + 1
        best_score = float(ckpt_data.get("best_score", -1.0))
        print(f"[Resume] 从 Epoch {start_epoch} 继续训练 (当前 best_score={best_score:.2f})", flush=True)

    history_path = args.output_dir / "metrics_history.jsonl"
    proposal_start_epoch = max(2, int(round(args.epochs * args.proposal_start_ratio)) + 1)
    xbd_iter = iter(xbd_loader) if xbd_loader is not None else None

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        use_online_prop = epoch >= proposal_start_epoch
        t_ep0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        optimizer.zero_grad(set_to_none=True)

        running_loss = 0.0
        running_replay = 0.0
        n_batches = 0
        total_batches = len(train_loader) if args.max_steps_per_epoch == 0 else min(len(train_loader), args.max_steps_per_epoch)

        for step_idx, batch in enumerate(train_loader, start=1):
            if args.max_steps_per_epoch > 0 and step_idx > args.max_steps_per_epoch:
                break

            # 分步反传 Step 1：轻量 xBD-Pre 灾前定位抗遗忘回放（独立 backward 立即释放计算图，零额外峰值显存）
            if xbd_loader is not None and hasattr(model, "forward_xbd_replay"):
                try:
                    xbd_batch = next(xbd_iter)
                except StopIteration:
                    xbd_iter = iter(xbd_loader)
                    xbd_batch = next(xbd_iter)
                xbd_gpu = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in xbd_batch.items()}
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    rep_dict = model.forward_xbd_replay(xbd_gpu)
                    rep_loss = (args.xbd_replay_weight * rep_dict["loss"]) / float(args.grad_accum)
                rep_loss.backward()
                running_replay += float(rep_dict["loss"].item())
                del xbd_gpu, rep_dict, rep_loss

            # 分步反传 Step 2：主双时相建筑损毁评估分支
            batch_gpu = {
                k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_dict = model.forward_train(batch_gpu, use_online_proposals=use_online_prop)
                loss = out_dict["loss"] / float(args.grad_accum)

            loss.backward()
            running_loss += float(out_dict["loss"].item())
            n_batches += 1

            if step_idx % args.grad_accum == 0 or step_idx == total_batches:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        scheduler.step()
        ep_sec = time.perf_counter() - t_ep0
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        avg_loss = running_loss / max(1, n_batches)

        record: dict[str, Any] = {
            "epoch": epoch,
            "avg_loss": round(avg_loss, 4),
            "lr_head": round(optimizer.param_groups[1]["lr"], 7),
            "use_online_proposals": use_online_prop,
            "epoch_sec": round(ep_sec, 1),
            "peak_vram_gb": round(peak_gb, 2),
        }
        if xbd_loader is not None:
            record["avg_xbd_replay_loss"] = round(running_replay / max(1, n_batches), 4)
        if isinstance(model, PRISMBDAModel) and model.instance_head.gated_exterior_ring:
            record["ctx_alpha_abs_mean"] = round(float(model.instance_head.ctx_alpha.detach().abs().mean().item()), 4)

        if epoch % args.val_interval == 0 or epoch == args.epochs:
            val_metrics = evaluate_dataset(model, val_ds, device, args.num_classes)
            l4 = val_metrics["Layer4_EndToEnd_Scene_BDA"]
            l1 = val_metrics["Layer1_Localization"]
            val_score = float(l4["inst_xview2_overall"]) + 0.01 * float(l4["inst_macro_f1"])
            record["val_inst_loc_f1"] = l1["inst_f1_rq"]
            record["val_inst_pq"] = l1["inst_pq"]
            record["val_e2e_harmonic_f1"] = l4["inst_harmonic_f1"]
            record["val_e2e_macro_f1"] = l4["inst_macro_f1"]
            record["val_inst_xview2_overall"] = l4["inst_xview2_overall"]
            record["val_pixel_xview2_overall"] = l4["pixel_reference"]["pixel_xview2_overall"]

            if val_score > best_score:
                best_score = val_score
                torch.save({"epoch": epoch, "best_score": best_score, "model": model.state_dict(), "val_metrics": val_metrics}, best_ckpt)
                record["saved_new_best"] = True

        torch.save(
            {
                "epoch": epoch,
                "best_score": best_score,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            },
            last_ckpt,
        )

        with open(history_path, "a", encoding="utf-8") as hf:
            hf.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(json.dumps(record, ensure_ascii=False), flush=True)

    if best_ckpt.exists():
        best_state = torch.load(best_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(best_state["model"])
        best_ep = best_state["epoch"]
    else:
        best_ep = args.epochs

    print(f"[Final Eval] 加载最佳权重 (Epoch {best_ep}) 执行三套测试集四层评测 (默认阈值 0.50)...", flush=True)
    ds_bt_all = UnifiedBDADataset(bt_dir, bt_csv, split="test", only_pure_gt=False)
    ds_bt_pure = UnifiedBDADataset(bt_dir, bt_csv, split="test", only_pure_gt=True)
    ds_nd = UnifiedBDADataset(args.dataset_root / "Turkey_Nurdagi", args.splits_dir / "turkey_nurdagi_eval.csv", split="test")
    ds_nt = UnifiedBDADataset(args.dataset_root / "Japan_Noto", args.splits_dir / "japan_noto_clean_eval.csv", split="test")

    final_eval = {
        "arch": args.arch,
        "best_val_epoch": best_ep,
        "dmg_threshold": 0.50,
        "BRIGHT_Turkey_Test_All_193": evaluate_dataset(model, ds_bt_all, device, args.num_classes, dmg_threshold=0.50),
        "BRIGHT_Turkey_Test_PureOfficialManual_175": evaluate_dataset(model, ds_bt_pure, device, args.num_classes, dmg_threshold=0.50),
        "Turkey_Nurdagi_ZeroShot_114": evaluate_dataset(model, ds_nd, device, args.num_classes, dmg_threshold=0.50),
        "Japan_Noto_Clean_ZeroShot_100": evaluate_dataset(model, ds_nt, device, args.num_classes, dmg_threshold=0.50),
    }
    out_eval_path = args.output_dir / "final_three_datasets_eval.json"
    with open(out_eval_path, "w", encoding="utf-8") as f:
        json.dump(final_eval, f, ensure_ascii=False, indent=2)

    # 额外：严格在 BRIGHT_Turkey_Val 上标定最优 Layer-4 阈值并固定迁移到四套测试集（零测试集泄露）
    if args.num_classes == 2:
        cal_thr, val_cal_summ = calibrate_layer4_threshold_on_val(model, val_ds, device, args.num_classes)
        print(f"[Val-Cal Eval] BRIGHT_Val 最优 Layer-4 阈值 = {cal_thr:.2f} -> 迁移评测四套测试集...", flush=True)
        final_eval_cal = {
            "arch": args.arch,
            "best_val_epoch": best_ep,
            "val_calibrated_threshold": cal_thr,
            "BRIGHT_Turkey_Val_92_Calibrated": val_cal_summ,
            "BRIGHT_Turkey_Test_All_193": evaluate_dataset(model, ds_bt_all, device, args.num_classes, dmg_threshold=cal_thr),
            "BRIGHT_Turkey_Test_PureOfficialManual_175": evaluate_dataset(model, ds_bt_pure, device, args.num_classes, dmg_threshold=cal_thr),
            "Turkey_Nurdagi_ZeroShot_114": evaluate_dataset(model, ds_nd, device, args.num_classes, dmg_threshold=cal_thr),
            "Japan_Noto_Clean_ZeroShot_100": evaluate_dataset(model, ds_nt, device, args.num_classes, dmg_threshold=cal_thr),
        }
        with open(args.output_dir / "final_three_datasets_eval_valcal.json", "w", encoding="utf-8") as f:
            json.dump(final_eval_cal, f, ensure_ascii=False, indent=2)

    print(f"[Done] 全量评测完成，结果已保存至 {out_eval_path}", flush=True)


if __name__ == "__main__":
    main()

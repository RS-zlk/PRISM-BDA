"""完整模型与对比基线统一封装：
1. MambaBDABaseline：直接调用官方 ChangeMambaBDA（VMamba-Tiny + SemanticDecoder + STSS ChangeDecoder），
   推理期兼具像素输出与 ChangeOS 式连通域实例投票输出。
2. PRISMBDAModel（V1/V2 全兼容）：
   - 共享孪生骨干（VMamba-Tiny / ConvNeXt-V2-Tiny / Swin-Tiny）+ BitemporalFPNNeck；
   - 支柱 1：接触缝标记分水岭实例解耦；
   - 支柱 2：剔除邻楼的本体内部 + 净外扩环带双支撑读取（V2 支持零初始化门控残差融合与无手工权重 Logit Adjustment 先验校准）；
   - 支柱 3：支持 xBD-Pre 灾前定位预训练初始化与分步反传抗遗忘定位回放（forward_xbd_replay，零额外峰值显存）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.metrics.four_tier_evaluator import compute_pairwise_iou_sparse
from src.models.backbones import UnifiedBackbone, _ensure_changemamba_on_path, get_vmamba_tiny_kwargs
from src.models.losses import (
    BCEDiceLoss,
    BCETverskyLoss,
    FocalCrossEntropyLoss,
    LogitAdjustedCrossEntropyLoss,
    MaskedDenseDamageLoss,
)
from src.models.prism_heads import BitemporalFPNNeck, ContactWatershedHead, RigidParallaxAndDualSupportHead
from src.models.watershed_utils import extract_watershed_instances


class MambaBDABaseline(nn.Module):
    """官方 IEEE TGRS 2024 ChangeMamba (MambaBDA-Tiny) 基线封装。"""

    def __init__(self, num_damage_classes: int = 2, vmamba_ckpt_path: str | Path | None = None) -> None:
        super().__init__()
        _ensure_changemamba_on_path()
        from changedetection.models.ChangeMambaBDA import ChangeMambaBDA

        self.num_damage_classes = num_damage_classes
        ckpt = str(vmamba_ckpt_path) if vmamba_ckpt_path is not None else None
        self.model = ChangeMambaBDA(
            output_building=2,
            output_damage=num_damage_classes + 1,
            pretrained=ckpt,
            **get_vmamba_tiny_kwargs(),
        )
        self.fg_loss_fn = BCETverskyLoss(alpha=0.3, beta=0.7)
        self.dam_loss_fn = MaskedDenseDamageLoss(num_damage_classes=num_damage_classes)

    def load_localization_pretrain(self, ckpt_path: str | Path) -> dict[str, int]:
        """从 Stage-0 xBD-Pre 灾前定位预训练权重中加载 VMamba-Tiny 编码器（208/208 键 100% 匹配）。"""
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        src_sd = ckpt.get("model", ckpt)
        enc_sd = self.model.encoder.state_dict()
        to_load: dict[str, torch.Tensor] = {}
        matched = 0
        skipped = 0
        for k, v in src_sd.items():
            if k.startswith("backbone.net."):
                sub_k = k[len("backbone.net."):]
                if sub_k in enc_sd and enc_sd[sub_k].shape == v.shape:
                    to_load[sub_k] = v
                    matched += 1
                    continue
            skipped += 1
        self.model.encoder.load_state_dict(to_load, strict=False)
        print(f"[MambaBDA xBD-Pre Init] 加载灾前编码器权重 {ckpt_path}: matched={matched}/{len(enc_sd)}, skipped={skipped}", flush=True)
        return {"matched": matched, "total_encoder": len(enc_sd), "skipped": skipped}

    def forward_xbd_replay(self, xbd_batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        """MambaBDA 分步反传抗遗忘灾前定位回放前向（仅走 encoder + decoder_building，严守零灾后/损毁标签泄露）。"""
        img = xbd_batch["image"]
        pre_features = self.model.encoder(img)
        loc_logits_2c = F.interpolate(
            self.model.aux_clf(self.model.decoder_building(pre_features)),
            size=img.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        fg_logits = loc_logits_2c[:, 1] - loc_logits_2c[:, 0]
        loss_fg = self.fg_loss_fn(fg_logits, xbd_batch["fg_target"], xbd_batch["valid_mask"])
        return {"loss": loss_fg, "loss_fg": loss_fg.detach()}

    def backbone_parameters(self) -> list[nn.Parameter]:
        return list(self.model.encoder.parameters())

    def head_parameters(self) -> list[nn.Parameter]:
        enc_ids = {id(p) for p in self.model.encoder.parameters()}
        return [p for p in self.parameters() if id(p) not in enc_ids]

    def forward_train(self, batch: dict[str, Any], use_online_proposals: bool = False) -> dict[str, torch.Tensor]:
        pre = batch["pre_image"]
        post = batch["post_image"]
        loc_logits_2c, dam_logits = self.model(pre, post)
        fg_logits = loc_logits_2c[:, 1] - loc_logits_2c[:, 0]
        loss_loc = self.fg_loss_fn(fg_logits, batch["fg_target"], batch["valid_mask"])
        loss_dam = self.dam_loss_fn(dam_logits, batch["pixel_target"])
        total = loss_loc + loss_dam
        return {"loss": total, "loss_loc": loss_loc.detach(), "loss_dam": loss_dam.detach()}

    @torch.no_grad()
    def predict_tile(
        self,
        pre: torch.Tensor,
        post: torch.Tensor,
        gt_inst_map: np.ndarray | None = None,
        dmg_threshold: float = 0.50,
    ) -> dict[str, Any]:
        loc_logits_2c, dam_logits = self.model(pre, post)
        fg_prob = F.softmax(loc_logits_2c.float(), dim=1)[0, 1].cpu().numpy()
        dam_probs = F.softmax(dam_logits.float(), dim=1)[0].cpu().numpy()
        pred_px = dam_probs.argmax(axis=0).astype(np.int64)

        pred_inst_map = extract_watershed_instances(fg_prob, bnd_prob=None, fg_thr=0.50, min_area_px=16)
        k_num = int(pred_inst_map.max())
        pred_classes: list[int] = []
        pred_dmg_probs: list[float] = []
        fg_cls_probs = dam_probs[1:]
        def _fast_vote(inst_map: np.ndarray, num_ids: int) -> tuple[list[int], list[float]]:
            if num_ids == 0:
                return [], []
            flat = inst_map.ravel()
            cnt = np.bincount(flat, minlength=num_ids + 1)[1:].astype(np.float64)
            sums = np.stack([np.bincount(flat, weights=fg_cls_probs[c].ravel(), minlength=num_ids + 1)[1:] for c in range(self.num_damage_classes)], axis=1)
            valid = cnt > 0
            means = np.zeros_like(sums)
            means[valid] = sums[valid] / cnt[valid, None]
            if self.num_damage_classes == 2:
                denom = np.maximum(1e-8, means[:, 0] + means[:, 1])
                p_ds = np.where(valid, means[:, 1] / denom, 0.0)
                clss = np.where(p_ds >= dmg_threshold, 2, 1)
                return clss.tolist(), p_ds.tolist()
            clss = np.where(valid, means.argmax(axis=1) + 1, 1)
            return clss.tolist(), []

        pred_classes, pred_dmg_probs = _fast_vote(pred_inst_map, k_num)
        oracle_classes: list[int] | None = None
        oracle_dmg_probs: list[float] | None = None
        if gt_inst_map is not None:
            oracle_classes, oracle_dmg_probs = _fast_vote(gt_inst_map, int(gt_inst_map.max()))

        return {
            "pred_inst_map": pred_inst_map,
            "pred_inst_classes": pred_classes,
            "pred_inst_dmg_probs": pred_dmg_probs,
            "oracle_pred_classes": oracle_classes,
            "oracle_pred_dmg_probs": oracle_dmg_probs,
            "pred_pixel_map": pred_px,
            "raw_fg_cls_probs": fg_cls_probs,
        }


class PRISMBDAModel(nn.Module):
    """本文提出的端到端物理引导实例级双时相建筑损毁评估模型（PRISM-BDA V1/V2 全兼容）。"""

    def __init__(
        self,
        backbone_name: str = "vmamba_tiny",
        num_damage_classes: int = 2,
        pretrained: bool = True,
        vmamba_ckpt_path: str | Path | None = None,
        feat_dim: int = 128,
        search_radius: int = 4,
        ring_radius: int = 3,
        parallax_reg_weight: float = 0.01,
        aux_dense_weight: float = 0.40,
        use_watershed: bool = True,
        use_parallax: bool = True,
        use_exterior_ring: bool = True,
        gated_exterior_ring: bool = False,
        ctx_alpha_init: float = 0.0,
        la_tau: float = 0.0,
        class_priors: list[float] | tuple[float, ...] | None = None,
    ) -> None:
        super().__init__()
        self.num_damage_classes = num_damage_classes
        self.parallax_reg_weight = parallax_reg_weight
        self.aux_dense_weight = aux_dense_weight
        self.use_watershed = use_watershed
        self.use_parallax = use_parallax
        self.use_exterior_ring = use_exterior_ring
        self.gated_exterior_ring = gated_exterior_ring
        self.la_tau = float(la_tau)

        self.backbone = UnifiedBackbone(
            backbone_name=backbone_name,
            pretrained=pretrained,
            vmamba_ckpt_path=vmamba_ckpt_path,
        )
        self.fpn = BitemporalFPNNeck(self.backbone.out_channels, out_dim=feat_dim)
        self.watershed_head = ContactWatershedHead(in_dim=feat_dim)
        self.instance_head = RigidParallaxAndDualSupportHead(
            feat_dim=feat_dim,
            num_damage_classes=num_damage_classes,
            search_radius=search_radius,
            ring_radius=ring_radius,
            use_parallax=use_parallax,
            use_exterior_ring=use_exterior_ring,
            gated_exterior_ring=gated_exterior_ring,
            ctx_alpha_init=ctx_alpha_init,
        )
        self.aux_dense_head = nn.Sequential(
            nn.Conv2d(feat_dim * 3, feat_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, feat_dim),
            nn.GELU(),
            nn.Conv2d(feat_dim, num_damage_classes + 1, kernel_size=1),
        )

        self.fg_loss_fn = BCETverskyLoss(alpha=0.3, beta=0.7)
        self.bnd_loss_fn = BCEDiceLoss(pos_weight=6.0)
        if self.la_tau > 0.0:
            priors = list(class_priors) if class_priors is not None else ([0.9593, 0.0407] if num_damage_classes == 2 else [0.95, 0.025, 0.025])
            self.inst_cls_loss_fn: nn.Module = LogitAdjustedCrossEntropyLoss(class_priors=priors, tau=self.la_tau, label_smoothing=0.02)
        else:
            self.inst_cls_loss_fn = FocalCrossEntropyLoss(num_damage_classes=num_damage_classes, gamma=1.5)
        self.aux_dense_loss_fn = MaskedDenseDamageLoss(num_damage_classes=num_damage_classes)

    def load_localization_pretrain(self, ckpt_path: str | Path) -> dict[str, int]:
        """从 Stage-0 xBD-Pre 灾前定位预训练权重中加载 backbone + fpn + watershed_head。"""
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        src_sd = ckpt.get("model", ckpt)
        cur_sd = self.state_dict()
        matched = 0
        skipped = 0
        allowed_prefixes = ("backbone.", "fpn.", "watershed_head.")
        to_load: dict[str, torch.Tensor] = {}
        for k, v in src_sd.items():
            if k.startswith(allowed_prefixes) and k in cur_sd and cur_sd[k].shape == v.shape:
                to_load[k] = v
                matched += 1
            else:
                skipped += 1
        self.load_state_dict(to_load, strict=False)
        print(f"[xBD-Pre Init] 加载灾前定位预训练权重 {ckpt_path}: matched={matched}, skipped={skipped}", flush=True)
        return {"matched": matched, "skipped": skipped}

    def backbone_parameters(self) -> list[nn.Parameter]:
        return list(self.backbone.parameters())

    def head_parameters(self) -> list[nn.Parameter]:
        bb_ids = {id(p) for p in self.backbone.parameters()}
        return [p for p in self.parameters() if id(p) not in bb_ids]

    def encode_bitemporal(self, pre: torch.Tensor, post: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f_pre = self.fpn.forward_single(self.backbone(pre))
        f_post = self.fpn.forward_single(self.backbone(post))
        return f_pre, f_post

    def forward_xbd_replay(self, xbd_batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        """V2 抗遗忘灾前定位回放前向（单时相 pre，供独立分步 backward 使用，严守零灾后/损毁标签泄露）。"""
        img = xbd_batch["image"]
        _, _, h, w = img.shape
        f_pre = self.fpn.forward_single(self.backbone(img))
        fg_logits, bnd_logits = self.watershed_head(f_pre, out_hw=(h, w))
        vm = xbd_batch["valid_mask"]
        loss_fg = self.fg_loss_fn(fg_logits, xbd_batch["fg_target"], vm)
        if self.use_watershed:
            loss_bnd = self.bnd_loss_fn(bnd_logits, xbd_batch["bnd_target"], vm)
        else:
            loss_bnd = bnd_logits.sum() * 0.0
        return {"loss": loss_fg + loss_bnd, "loss_fg": loss_fg.detach(), "loss_bnd": loss_bnd.detach()}

    def forward_train(self, batch: dict[str, Any], use_online_proposals: bool = False) -> dict[str, torch.Tensor]:
        pre = batch["pre_image"]
        post = batch["post_image"]
        bsz, _, h, w = pre.shape

        f_pre, f_post = self.encode_bitemporal(pre, post)
        fg_logits, bnd_logits = self.watershed_head(f_pre, out_hw=(h, w))

        loss_fg = self.fg_loss_fn(fg_logits, batch["fg_target"], batch["valid_mask"])
        if self.use_watershed:
            loss_bnd = self.bnd_loss_fn(bnd_logits, batch["bnd_target"], batch["bnd_valid_mask"])
        else:
            loss_bnd = bnd_logits.sum() * 0.0
        loss_loc = loss_fg + loss_bnd

        aux_feat = torch.cat([f_pre, f_post, torch.abs(f_pre - f_post)], dim=1)
        aux_logits = F.interpolate(self.aux_dense_head(aux_feat), size=(h, w), mode="bilinear", align_corners=False)
        loss_aux = self.aux_dense_loss_fn(aux_logits, batch["pixel_target"])

        cls_losses = []
        reg_losses = []

        for b_idx in range(bsz):
            gt_inst_np = batch["inst_map"][b_idx].cpu().numpy()
            gt_cls_t = batch["inst_classes_list"][b_idx].to(pre.device)
            if gt_cls_t.numel() > 0:
                logits_gt, dp_gt = self.instance_head.forward_single_tile(f_pre[b_idx], f_post[b_idx], gt_inst_np)
                cls_losses.append(self.inst_cls_loss_fn(logits_gt, gt_cls_t - 1))
                reg_losses.append((dp_gt ** 2).mean() if self.use_parallax else (dp_gt.sum() * 0.0))

            if use_online_proposals and gt_cls_t.numel() > 0:
                with torch.no_grad():
                    fg_p = torch.sigmoid(fg_logits[b_idx].detach().float()).cpu().numpy()
                    bnd_p = torch.sigmoid(bnd_logits[b_idx].detach().float()).cpu().numpy() if self.use_watershed else None
                    vm_np = batch["valid_mask"][b_idx].cpu().numpy()
                    pred_inst_np = extract_watershed_instances(fg_p * (vm_np == 1), bnd_p, fg_thr=0.50, seed_thr=0.60)

                num_p = int(pred_inst_np.max())
                num_g = int(gt_cls_t.numel())
                if num_p > 0:
                    iou_mat = compute_pairwise_iou_sparse(pred_inst_np, gt_inst_np, num_p, num_g)
                    best_iou = iou_mat.max(axis=1)
                    best_g = iou_mat.argmax(axis=1)
                    keep = np.nonzero(best_iou >= 0.40)[0]
                    if len(keep) > 0:
                        lut = np.zeros(num_p + 1, dtype=np.int32)
                        lut[keep + 1] = np.arange(1, len(keep) + 1, dtype=np.int32)
                        matched_map = lut[pred_inst_np]
                        gt_cls_cpu = gt_cls_t.cpu().numpy()
                        matched_targets = (gt_cls_cpu[best_g[keep]] - 1).tolist()
                        logits_pr, dp_pr = self.instance_head.forward_single_tile(f_pre[b_idx], f_post[b_idx], matched_map)
                        tgt_pr = torch.tensor(matched_targets, device=pre.device, dtype=torch.long)
                        cls_losses.append(0.5 * self.inst_cls_loss_fn(logits_pr, tgt_pr))
                        reg_losses.append(0.5 * (dp_pr ** 2).mean() if self.use_parallax else (dp_pr.sum() * 0.0))

        if cls_losses:
            loss_inst = torch.stack(cls_losses).mean()
            loss_reg = torch.stack(reg_losses).mean()
        else:
            zero_anchor = (f_pre.sum() + f_post.sum()) * 0.0
            loss_inst = zero_anchor
            loss_reg = zero_anchor

        total = loss_loc + loss_inst + self.aux_dense_weight * loss_aux + self.parallax_reg_weight * loss_reg
        return {
            "loss": total,
            "loss_loc": loss_loc.detach(),
            "loss_inst": loss_inst.detach(),
            "loss_aux": loss_aux.detach(),
            "loss_reg": loss_reg.detach(),
        }

    @torch.no_grad()
    def predict_tile(
        self,
        pre: torch.Tensor,
        post: torch.Tensor,
        gt_inst_map: np.ndarray | None = None,
        dmg_threshold: float = 0.50,
    ) -> dict[str, Any]:
        _, _, h, w = pre.shape
        f_pre, f_post = self.encode_bitemporal(pre, post)
        fg_logits, bnd_logits = self.watershed_head(f_pre, out_hw=(h, w))

        fg_prob = torch.sigmoid(fg_logits.float())[0].cpu().numpy()
        bnd_prob = torch.sigmoid(bnd_logits.float())[0].cpu().numpy() if self.use_watershed else None
        pred_inst_map = extract_watershed_instances(fg_prob, bnd_prob, fg_thr=0.50, seed_thr=0.60, min_area_px=16)

        k_num = int(pred_inst_map.max())
        pred_dmg_probs: list[float] = []
        if k_num > 0:
            cls_logits, delta_p = self.instance_head.forward_single_tile(f_pre[0].float(), f_post[0].float(), pred_inst_map)
            probs = F.softmax(cls_logits.float(), dim=-1).cpu().numpy()
            if self.num_damage_classes == 2:
                pred_dmg_probs = probs[:, 1].tolist()
                pred_classes = [2 if p >= dmg_threshold else 1 for p in pred_dmg_probs]
            else:
                pred_classes = (cls_logits.argmax(dim=-1) + 1).cpu().tolist()
            shifts_px = (delta_p * 4.0).cpu().tolist()
        else:
            pred_classes = []
            shifts_px = []

        pred_px = np.zeros((h, w), dtype=np.int64)
        if k_num > 0:
            lut = np.array([0] + pred_classes, dtype=np.int64)
            pred_px = lut[pred_inst_map]

        oracle_classes: list[int] | None = None
        oracle_dmg_probs: list[float] | None = None
        if gt_inst_map is not None:
            g_num = int(gt_inst_map.max())
            if g_num > 0:
                o_logits, _ = self.instance_head.forward_single_tile(f_pre[0].float(), f_post[0].float(), gt_inst_map)
                o_probs = F.softmax(o_logits.float(), dim=-1).cpu().numpy()
                if self.num_damage_classes == 2:
                    oracle_dmg_probs = o_probs[:, 1].tolist()
                    oracle_classes = [2 if p >= dmg_threshold else 1 for p in oracle_dmg_probs]
                else:
                    oracle_classes = (o_logits.argmax(dim=-1) + 1).cpu().tolist()
            else:
                oracle_classes = []
                oracle_dmg_probs = []

        return {
            "pred_inst_map": pred_inst_map,
            "pred_inst_classes": pred_classes,
            "pred_inst_dmg_probs": pred_dmg_probs,
            "oracle_pred_classes": oracle_classes,
            "oracle_pred_dmg_probs": oracle_dmg_probs,
            "pred_pixel_map": pred_px,
            "pred_shifts_px": shifts_px,
        }

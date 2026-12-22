"""外部横向对比 SOTA 基线：ChangeOS (ResNet-50, RSE 2021) 与 DamFormer (PVT-v2-B2 Siamese Transformer, CVPRW 2022)。

均与 MambaBDABaseline 严格对齐相同的损失函数、valid_mask 契约及四层评测接口。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from src.models.losses import BCETverskyLoss, MaskedDenseDamageLoss
from src.models.watershed_utils import extract_watershed_instances


def _conv_bn_relu(in_ch: int, out_ch: int, k: int = 3, p: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=k, padding=p, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class _DenseDualTaskBDABaseline(nn.Module):
    """双任务像素级 BDA 外部基线公共基类（共享训练损失与对象投票四层评测接口）。"""

    def __init__(self, num_damage_classes: int = 2) -> None:
        super().__init__()
        self.num_damage_classes = num_damage_classes
        self.fg_loss_fn = BCETverskyLoss(alpha=0.3, beta=0.7)
        self.dam_loss_fn = MaskedDenseDamageLoss(num_damage_classes=num_damage_classes)

    def forward_logits(self, pre: torch.Tensor, post: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def forward_train(self, batch: dict[str, Any], use_online_proposals: bool = False) -> dict[str, torch.Tensor]:
        pre = batch["pre_image"]
        post = batch["post_image"]
        loc_logits_2c, dam_logits = self.forward_logits(pre, post)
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
        loc_logits_2c, dam_logits = self.forward_logits(pre, post)
        fg_prob = F.softmax(loc_logits_2c.float(), dim=1)[0, 1].cpu().numpy()
        dam_probs = F.softmax(dam_logits.float(), dim=1)[0].cpu().numpy()
        pred_px = dam_probs.argmax(axis=0).astype(np.int64)

        pred_inst_map = extract_watershed_instances(fg_prob, bnd_prob=None, fg_thr=0.50, min_area_px=16)
        k_num = int(pred_inst_map.max())
        fg_cls_probs = dam_probs[1:]

        def _fast_vote(inst_map: np.ndarray, num_ids: int) -> tuple[list[int], list[float]]:
            if num_ids == 0:
                return [], []
            flat = inst_map.ravel()
            cnt = np.bincount(flat, minlength=num_ids + 1)[1:].astype(np.float64)
            sums = np.stack(
                [
                    np.bincount(flat, weights=fg_cls_probs[c].ravel(), minlength=num_ids + 1)[1:]
                    for c in range(self.num_damage_classes)
                ],
                axis=1,
            )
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


class _SimpleFPNDecoder(nn.Module):
    """标准 4 级自顶向下 FPN 解码器（输出 stride=4 融合特征）。"""

    def __init__(self, in_channels: list[int], out_channels: int = 256) -> None:
        super().__init__()
        self.laterals = nn.ModuleList([nn.Conv2d(c, out_channels, kernel_size=1, bias=False) for c in in_channels])
        self.smooths = nn.ModuleList([_conv_bn_relu(out_channels, out_channels, 3, 1) for _ in in_channels])
        self.fuse = _conv_bn_relu(out_channels * len(in_channels), out_channels, 3, 1)

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        lat = [l(f) for l, f in zip(self.laterals, feats)]
        for i in range(len(lat) - 2, -1, -1):
            lat[i] = lat[i] + F.interpolate(lat[i + 1], size=lat[i].shape[-2:], mode="bilinear", align_corners=False)
        outs = [s(x) for s, x in zip(self.smooths, lat)]
        target_hw = outs[0].shape[-2:]
        up = [outs[0]] + [F.interpolate(x, size=target_hw, mode="bilinear", align_corners=False) for x in outs[1:]]
        return self.fuse(torch.cat(up, dim=1))


class ChangeOSBaseline(_DenseDualTaskBDABaseline):
    """ChangeOS (Zheng et al., RSE 2021): Siamese ResNet-50 + Dual FPN + Deep Object-Based Voting。"""

    def __init__(self, num_damage_classes: int = 2, fpn_dim: int = 256) -> None:
        super().__init__(num_damage_classes=num_damage_classes)
        r50 = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
        self.stem = nn.Sequential(r50.conv1, r50.bn1, r50.relu, r50.maxpool)
        self.layer1 = r50.layer1
        self.layer2 = r50.layer2
        self.layer3 = r50.layer3
        self.layer4 = r50.layer4
        self._enc_modules = [self.stem, self.layer1, self.layer2, self.layer3, self.layer4]

        in_chs = [256, 512, 1024, 2048]
        self.loc_fpn = _SimpleFPNDecoder(in_chs, out_channels=fpn_dim)
        self.dam_fpn = _SimpleFPNDecoder([c * 2 for c in in_chs], out_channels=fpn_dim)

        self.loc_head = nn.Sequential(
            _conv_bn_relu(fpn_dim, fpn_dim // 2, 3, 1),
            nn.Conv2d(fpn_dim // 2, 2, kernel_size=1),
        )
        self.dam_head = nn.Sequential(
            _conv_bn_relu(fpn_dim, fpn_dim // 2, 3, 1),
            nn.Conv2d(fpn_dim // 2, num_damage_classes + 1, kernel_size=1),
        )

    def _encode(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.stem(x)
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return [c2, c3, c4, c5]

    def backbone_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for m in self._enc_modules:
            params.extend(m.parameters())
        return params

    def head_parameters(self) -> list[nn.Parameter]:
        enc_ids = {id(p) for p in self.backbone_parameters()}
        return [p for p in self.parameters() if id(p) not in enc_ids]

    def forward_logits(self, pre: torch.Tensor, post: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h, w = pre.shape[-2:]
        f_pre = self._encode(pre)
        f_post = self._encode(post)
        f_cat = [torch.cat([a, b], dim=1) for a, b in zip(f_pre, f_post)]

        loc_feat = self.loc_fpn(f_pre)
        dam_feat = self.dam_fpn(f_cat)
        loc_logits = F.interpolate(self.loc_head(loc_feat), size=(h, w), mode="bilinear", align_corners=False)
        dam_logits = F.interpolate(self.dam_head(dam_feat), size=(h, w), mode="bilinear", align_corners=False)
        return loc_logits, dam_logits


class _CrossTemporalFusionBlock(nn.Module):
    """DamFormer 风格跨时相多尺度特征交互融合块。"""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.proj = _conv_bn_relu(in_ch * 3, out_ch, k=1, p=0)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_ch, max(16, out_ch // 4), kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(16, out_ch // 4), out_ch, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, f_pre: torch.Tensor, f_post: torch.Tensor) -> torch.Tensor:
        x = torch.cat([f_pre, f_post, torch.abs(f_pre - f_post)], dim=1)
        y = self.proj(x)
        return y * self.se(y)


class _AllMLPDecoder(nn.Module):
    """SegFormer / DamFormer 风格 All-MLP 多尺度轻量解码器。"""

    def __init__(self, in_channels: list[int], embed_dim: int, num_classes: int) -> None:
        super().__init__()
        self.projs = nn.ModuleList([nn.Conv2d(c, embed_dim, kernel_size=1, bias=False) for c in in_channels])
        self.fuse = _conv_bn_relu(embed_dim * len(in_channels), embed_dim, k=1, p=0)
        self.drop = nn.Dropout2d(0.1)
        self.cls = nn.Conv2d(embed_dim, num_classes, kernel_size=1)

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        target_hw = feats[0].shape[-2:]
        ups = [
            F.interpolate(p(f), size=target_hw, mode="bilinear", align_corners=False)
            for p, f in zip(self.projs, feats)
        ]
        x = self.fuse(torch.cat(ups, dim=1))
        return self.cls(self.drop(x))


class DamFormerBaseline(_DenseDualTaskBDABaseline):
    """DamFormer (Chen et al., CVPRW 2022): 孪生层次化 Transformer (PVT-v2-B2) + 跨时相融合 + 双 All-MLP 解码器。"""

    def __init__(self, num_damage_classes: int = 2, embed_dim: int = 256) -> None:
        super().__init__(num_damage_classes=num_damage_classes)
        self.encoder = timm.create_model("pvt_v2_b2", pretrained=True, features_only=True)
        in_chs = list(self.encoder.feature_info.channels())  # [64, 128, 320, 512]

        self.temporal_fusions = nn.ModuleList([_CrossTemporalFusionBlock(c, embed_dim) for c in in_chs])
        self.loc_decoder = _AllMLPDecoder(in_chs, embed_dim=embed_dim, num_classes=2)
        self.dam_decoder = _AllMLPDecoder([embed_dim] * len(in_chs), embed_dim=embed_dim, num_classes=num_damage_classes + 1)

    def backbone_parameters(self) -> list[nn.Parameter]:
        return list(self.encoder.parameters())

    def head_parameters(self) -> list[nn.Parameter]:
        enc_ids = {id(p) for p in self.encoder.parameters()}
        return [p for p in self.parameters() if id(p) not in enc_ids]

    def forward_logits(self, pre: torch.Tensor, post: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h, w = pre.shape[-2:]
        f_pre = self.encoder(pre)
        f_post = self.encoder(post)
        f_fused = [blk(a, b) for blk, a, b in zip(self.temporal_fusions, f_pre, f_post)]

        loc_logits = F.interpolate(self.loc_decoder(f_pre), size=(h, w), mode="bilinear", align_corners=False)
        dam_logits = F.interpolate(self.dam_decoder(f_fused), size=(h, w), mode="bilinear", align_corners=False)
        return loc_logits, dam_logits

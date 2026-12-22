"""面向双时相建筑实例解耦与类别不平衡损毁判别的复合损失函数库。

包含：
1. BCETverskyLoss：用于建筑前景定位 P_fg（alpha=0.3, beta=0.7 保建筑召回，严格屏蔽 valid_mask==0）。
2. BCEDiceLoss：用于建筑间紧邻接触缝 P_bnd（高正类权重应对细缝稀疏像素，屏蔽 valid_mask==0 与 crowd_mask）。
3. MaskedDenseDamageLoss：用于对比基线像素分类与本文训练期密集辅助头（类别加权 CE + 多类软 Dice，忽略 255）。
4. FocalCrossEntropyLoss：V1 实例级损毁分类头损失（保留完全向后兼容）。
5. LogitAdjustedCrossEntropyLoss：V2 类别先验校准损失（Menon et al., ICLR 2021），移除手工类别权重杜绝双重补偿，
   通过温和 tau * log(pi) 平移校准 23.6:1 长尾先验，解决跨城/跨国零样本概率过度压缩问题。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BCETverskyLoss(nn.Module):
    def __init__(self, alpha: float = 0.3, beta: float = 0.7, smooth: float = 1.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        valid = valid_mask.float()
        denom_v = valid.sum().clamp_min(1.0)
        bce = (F.binary_cross_entropy_with_logits(logits, targets, reduction="none") * valid).sum() / denom_v

        probs = torch.sigmoid(logits) * valid
        tgt = targets * valid
        tp = (probs * tgt).sum(dim=(-2, -1))
        fp = (probs * (1.0 - tgt)).sum(dim=(-2, -1))
        fn = ((1.0 - probs) * tgt).sum(dim=(-2, -1))
        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        return 0.5 * bce + 0.5 * (1.0 - tversky.mean())


class BCEDiceLoss(nn.Module):
    def __init__(self, pos_weight: float = 6.0, smooth: float = 1.0) -> None:
        super().__init__()
        self.pos_weight = pos_weight
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        valid = valid_mask.float()
        denom_v = valid.sum().clamp_min(1.0)
        pw = torch.tensor(self.pos_weight, device=logits.device, dtype=logits.dtype)
        bce = (F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pw, reduction="none") * valid).sum() / denom_v

        probs = torch.sigmoid(logits) * valid
        tgt = targets * valid
        inter = (probs * tgt).sum(dim=(-2, -1))
        union = probs.sum(dim=(-2, -1)) + tgt.sum(dim=(-2, -1))
        dice = (2.0 * inter + self.smooth) / (union + self.smooth)
        return 0.5 * bce + 0.5 * (1.0 - dice.mean())


class MaskedDenseDamageLoss(nn.Module):
    def __init__(self, num_damage_classes: int = 2, ignore_index: int = 255) -> None:
        super().__init__()
        self.num_total_classes = num_damage_classes + 1
        self.ignore_index = ignore_index
        weights = [0.5, 1.0, 3.5] if num_damage_classes == 2 else [0.5, 1.0, 3.5, 4.0]
        self.register_buffer("cls_weights", torch.tensor(weights, dtype=torch.float32))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        valid = targets != self.ignore_index
        if not torch.any(valid):
            return logits.sum() * 0.0

        ce = F.cross_entropy(
            logits,
            targets,
            weight=self.cls_weights.to(dtype=logits.dtype, device=logits.device),
            ignore_index=self.ignore_index,
        )

        probs = F.softmax(logits, dim=1)
        valid_f = valid.unsqueeze(1).to(probs.dtype)
        safe_t = torch.where(valid, targets, torch.zeros_like(targets))
        one_hot = F.one_hot(safe_t, num_classes=self.num_total_classes).permute(0, 3, 1, 2).to(probs.dtype)

        probs = probs * valid_f
        one_hot = one_hot * valid_f
        inter = (probs[:, 1:] * one_hot[:, 1:]).sum(dim=(0, 2, 3))
        denom = (probs[:, 1:] + one_hot[:, 1:]).sum(dim=(0, 2, 3))
        dice_loss = 1.0 - ((2.0 * inter + 1.0) / (denom + 1.0)).mean()
        return 0.6 * ce + 0.4 * dice_loss


class FocalCrossEntropyLoss(nn.Module):
    def __init__(self, num_damage_classes: int = 2, gamma: float = 1.5) -> None:
        super().__init__()
        self.gamma = gamma
        weights = [1.0, 3.2] if num_damage_classes == 2 else [1.0, 3.2, 3.8]
        self.register_buffer("cls_weights", torch.tensor(weights, dtype=torch.float32))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.numel() == 0 or targets.numel() == 0:
            return logits.sum() * 0.0
        ce_raw = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce_raw)
        w = self.cls_weights.to(device=logits.device, dtype=logits.dtype)[targets]
        loss = w * ((1.0 - pt) ** self.gamma) * ce_raw
        return loss.mean()


class LogitAdjustedCrossEntropyLoss(nn.Module):
    """V2 类别先验校准交叉熵损失（严格移除手工类别权重，避免与先验平移双重补偿）。

    训练期对 raw logits 施加 +tau * log(pi_c) 平移（Menon et al., ICLR 2021）：
    推理期直接使用未经平移的 raw logits，从而天然提升稀有受损类召回且抑制过度自信。
    默认温和 tau=0.5 兼顾 Precision/Recall 平衡，避免 Layer 4 端到端误检激增。
    """

    def __init__(
        self,
        class_priors: list[float] | tuple[float, ...],
        tau: float = 0.5,
        label_smoothing: float = 0.02,
    ) -> None:
        super().__init__()
        priors = torch.tensor(class_priors, dtype=torch.float32).clamp_min(1e-6)
        priors = priors / priors.sum()
        self.tau = float(tau)
        self.label_smoothing = float(label_smoothing)
        self.register_buffer("log_priors", torch.log(priors))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.numel() == 0 or targets.numel() == 0:
            return logits.sum() * 0.0
        adj = logits.float() + self.tau * self.log_priors.to(device=logits.device, dtype=torch.float32).unsqueeze(0)
        return F.cross_entropy(adj, targets, label_smoothing=self.label_smoothing)

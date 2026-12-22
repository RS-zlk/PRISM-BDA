"""跨三代视觉架构（VMamba-Tiny / ConvNeXt-V2-Tiny / Swin-Tiny）统一 4 级特征骨干封装。

所有骨干统一接收 (B, 3, H, W) 影像，返回 4 个尺度的 NCHW 特征图列表：
- Stage 1 (stride=4):  (B, 96,  H/4,  W/4)
- Stage 2 (stride=8):  (B, 192, H/8,  W/8)
- Stage 3 (stride=16): (B, 384, H/16, W/16)
- Stage 4 (stride=32): (B, 768, H/32, W/32)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import timm
import torch
import torch.nn as nn
import torchvision.models as tvm

REPO_ROOT = Path(__file__).resolve().parents[2]
CM_ROOT = REPO_ROOT / "third_party" / "ChangeMamba"


def _ensure_changemamba_on_path() -> None:
    cm_str = str(CM_ROOT)
    if cm_str not in sys.path:
        sys.path.insert(0, cm_str)


def get_vmamba_tiny_kwargs(use_checkpoint: bool = True) -> dict:
    """直接读取 ChangeMamba 官方 vssm_tiny_224_0229flex.yaml 配置并启用激活检查点防 8GB 溢出。"""
    _ensure_changemamba_on_path()
    from changedetection.configs.config import get_config
    from changedetection.script.script_utils import get_vssm_kwargs

    cfg_file = CM_ROOT / "changedetection" / "configs" / "vssm1" / "vssm_tiny_224_0229flex.yaml"
    dummy_args = argparse.Namespace(
        cfg=str(cfg_file),
        opts=None,
        batch_size=None,
        data_path=None,
        zip=False,
        cache_mode="part",
        pretrained=None,
        resume=None,
        accumulation_steps=None,
        use_checkpoint=use_checkpoint,
        amp_opt_level="",
        output=None,
        tag=None,
        eval=False,
        throughput=False,
    )
    config = get_config(dummy_args)
    kw = get_vssm_kwargs(config)
    kw["use_checkpoint"] = use_checkpoint
    return kw


class UnifiedBackbone(nn.Module):
    def __init__(
        self,
        backbone_name: str = "vmamba_tiny",
        pretrained: bool = True,
        vmamba_ckpt_path: str | Path | None = None,
        use_checkpoint: bool = True,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name.lower()
        self.out_channels = (96, 192, 384, 768)

        if self.backbone_name == "vmamba_tiny":
            _ensure_changemamba_on_path()
            from changedetection.models.Mamba_backbone import Backbone_VSSM

            ckpt = str(vmamba_ckpt_path) if (pretrained and vmamba_ckpt_path is not None) else None
            kw = get_vmamba_tiny_kwargs(use_checkpoint=use_checkpoint)
            self.net = Backbone_VSSM(out_indices=(0, 1, 2, 3), pretrained=ckpt, **kw)
        elif self.backbone_name == "convnextv2_tiny":
            self.net = timm.create_model(
                "convnextv2_tiny.fcmae_ft_in22k_in1k",
                pretrained=pretrained,
                features_only=True,
                out_indices=(0, 1, 2, 3),
            )
        elif self.backbone_name == "swin_tiny":
            weights = tvm.Swin_T_Weights.IMAGENET1K_V1 if pretrained else None
            swin = tvm.swin_t(weights=weights)
            self.net = swin.features
        else:
            raise ValueError(f"不支持的骨干网络: {backbone_name}")

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        if self.backbone_name in ("vmamba_tiny", "convnextv2_tiny"):
            return list(self.net(x))

        outs = []
        h = x
        for i, layer in enumerate(self.net):
            h = layer(h)
            if i in (1, 3, 5, 7):
                outs.append(h.permute(0, 3, 1, 2).contiguous())
        return outs

"""编码器无关（Backbone-Agnostic）的物理引导实例级双时相评估核心模块。

可无缝挂载于任意输出 4 级特征图 (stride=4, 8, 16, 32) 的视觉骨干（VMamba / ConvNeXt-V2 / Swin）：
1. BitemporalFPNNeck：双时相共享多尺度特征金字塔聚合，输出 stride=4 (256x256, C=128) 高分辨率特征图。
2. ContactWatershedHead（支柱 1）：预测建筑前景 P_fg 与紧邻建筑接触缝 P_bnd，通过标记分水岭解耦独立建筑实例。
3. RigidParallaxAndDualSupportHead（支柱 2 & V1 消融兼容）：
   - 剔除邻楼后的双时相「本体内部 + 净外扩瓦砾环带」双支撑并行 grid_sample 读取；
   - V2 升级：支持零初始化门控残差融合 (gated_exterior_ring=True)：
       h = h_int + alpha * (sigmoid(Gate([h_int, h_ctx])) * h_ctx)，其中 alpha 初始化为 0，
       防止 96% 无外溢瓦砾建筑的周边街道/车辆噪声稀释屋顶本体特征，仅在真正存在外溢坍塌线索时自适应开启外环门控；
   - 保留 use_parallax 开关用于 V1 权重兼容与反事实对比（V2 正式版默认关闭无监督相似性视差）。
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class BitemporalFPNNeck(nn.Module):
    def __init__(self, in_channels: list[int] | tuple[int, ...], out_dim: int = 128) -> None:
        super().__init__()
        assert len(in_channels) == 4
        self.laterals = nn.ModuleList([nn.Conv2d(c, out_dim, kernel_size=1, bias=False) for c in in_channels])
        self.smooths = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(out_dim, out_dim, kernel_size=3, padding=1, bias=False),
                    nn.GroupNorm(16, out_dim),
                    nn.GELU(),
                )
                for _ in range(4)
            ]
        )
        self.fuse_out = nn.Sequential(
            nn.Conv2d(out_dim * 4, out_dim, kernel_size=1, bias=False),
            nn.GroupNorm(16, out_dim),
            nn.GELU(),
            nn.Conv2d(out_dim, out_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, out_dim),
            nn.GELU(),
        )

    def forward_single(self, feats: list[torch.Tensor]) -> torch.Tensor:
        lats = [lat(f) for lat, f in zip(self.laterals, feats)]
        for i in range(2, -1, -1):
            lats[i] = lats[i] + F.interpolate(lats[i + 1], size=lats[i].shape[-2:], mode="bilinear", align_corners=False)
        outs = [sm(lat) for sm, lat in zip(self.smooths, lats)]
        target_hw = outs[0].shape[-2:]
        upsampled = [outs[0]] + [
            F.interpolate(outs[i], size=target_hw, mode="bilinear", align_corners=False) for i in range(1, 4)
        ]
        return self.fuse_out(torch.cat(upsampled, dim=1))


class ContactWatershedHead(nn.Module):
    """支柱 1：轻量震前前景 + 紧邻建筑接触缝解耦预测头。"""

    def __init__(self, in_dim: int = 128) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Conv2d(in_dim, 96, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, 96),
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # 512x512
            nn.Conv2d(96, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, 64),
            nn.GELU(),
        )
        self.fg_out = nn.Conv2d(64, 1, kernel_size=1)
        self.bnd_out = nn.Conv2d(64, 1, kernel_size=1)

    def forward(self, f_pre: torch.Tensor, out_hw: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(f_pre)
        fg_logits = F.interpolate(self.fg_out(h), size=out_hw, mode="bilinear", align_corners=False).squeeze(1)
        bnd_logits = F.interpolate(self.bnd_out(h), size=out_hw, mode="bilinear", align_corners=False).squeeze(1)
        return fg_logits, bnd_logits


class RigidParallaxAndDualSupportHead(nn.Module):
    """本体内部与排他性净外扩环带双支撑读取头（支持 V2 零初始化门控残差融合 & V1 全兼容）。"""

    def __init__(
        self,
        feat_dim: int = 128,
        num_damage_classes: int = 2,
        search_radius: int = 4,
        ring_radius: int = 3,
        roi_size: int = 16,
        softmax_temp: float = 0.10,
        use_parallax: bool = True,
        use_exterior_ring: bool = True,
        gated_exterior_ring: bool = False,
        ctx_alpha_init: float = 0.0,
    ) -> None:
        super().__init__()
        self.feat_dim = feat_dim
        self.num_damage_classes = num_damage_classes
        self.search_radius = search_radius
        self.ring_radius = ring_radius
        self.roi_size = roi_size
        self.softmax_temp = softmax_temp
        self.use_parallax = use_parallax
        self.use_exterior_ring = use_exterior_ring
        self.gated_exterior_ring = bool(gated_exterior_ring and use_exterior_ring)

        shifts = [(u, v) for v in range(-search_radius, search_radius + 1) for u in range(-search_radius, search_radius + 1)]
        self.register_buffer("uv_offsets", torch.tensor(shifts, dtype=torch.float32), persistent=False)

        if self.gated_exterior_ring:
            hidden_dim = 256
            self.int_proj = nn.Sequential(
                nn.LayerNorm(feat_dim * 4),
                nn.Linear(feat_dim * 4, hidden_dim),
                nn.GELU(),
            )
            self.ctx_proj = nn.Sequential(
                nn.LayerNorm(feat_dim * 4),
                nn.Linear(feat_dim * 4, hidden_dim),
                nn.GELU(),
            )
            self.ctx_gate = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.Sigmoid(),
            )
            # 零初始化逐通道门控缩放因子：初始严格等价于纯净内部特征，杜绝街道背景噪声稀释
            self.ctx_alpha = nn.Parameter(torch.full((hidden_dim,), float(ctx_alpha_init), dtype=torch.float32))
            self.classifier = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Dropout(0.15),
                nn.Linear(hidden_dim, 128),
                nn.GELU(),
                nn.Linear(128, num_damage_classes),
            )
        else:
            in_mlp_dim = feat_dim * 8 if use_exterior_ring else feat_dim * 4
            self.classifier = nn.Sequential(
                nn.LayerNorm(in_mlp_dim),
                nn.Linear(in_mlp_dim, 256),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(256, 128),
                nn.GELU(),
                nn.Linear(128, num_damage_classes),
            )

    @staticmethod
    def _masked_mean_std(feats: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """feats: (K, C, R, R), mask: (K, 1, R, R) -> mean (K, C), std (K, C)."""
        w_sum = mask.sum(dim=(-2, -1)).clamp_min(1.0)
        mean = (feats * mask).sum(dim=(-2, -1)) / w_sum
        var = (((feats - mean.unsqueeze(-1).unsqueeze(-1)) ** 2) * mask).sum(dim=(-2, -1)) / w_sum
        std = torch.sqrt(var + 1e-5)
        has_support = (mask.sum(dim=(-2, -1)) > 0.5).to(feats.dtype)
        return mean * has_support, std * has_support

    def forward_single_tile(
        self,
        f_pre: torch.Tensor,
        f_post: torch.Tensor,
        inst_map_full: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c_dim, h4, w4 = f_pre.shape
        k_num = int(inst_map_full.max())
        if k_num == 0:
            empty_logits = f_pre.new_zeros((0, self.num_damage_classes))
            empty_dp = f_pre.new_zeros((0, 2))
            return empty_logits, empty_dp

        inst_s4 = cv2.resize(inst_map_full, (w4, h4), interpolation=cv2.INTER_NEAREST)
        R = self.roi_size
        r_ring = self.ring_radius
        pad_r = r_ring if self.use_exterior_ring else 0

        base_grids = np.zeros((k_num, R, R, 2), dtype=np.float32)
        int_masks = np.zeros((k_num, 1, R, R), dtype=np.float32)
        ring_masks = np.zeros((k_num, 1, R, R), dtype=np.float32) if self.use_exterior_ring else None

        nz_y, nz_x = np.nonzero(inst_map_full)
        nz_ids = inst_map_full[nz_y, nz_x]
        order = np.argsort(nz_ids)
        nz_y, nz_x, nz_ids = nz_y[order], nz_x[order], nz_ids[order]
        splits = np.searchsorted(nz_ids, np.arange(1, k_num + 2))

        ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_ring + 1, 2 * r_ring + 1))

        for k in range(1, k_num + 1):
            s_idx, e_idx = splits[k - 1], splits[k]
            if s_idx == e_idx:
                x0_s4, y0_s4, x1_s4, y1_s4 = 0.0, 0.0, 2.0, 2.0
            else:
                ys = nz_y[s_idx:e_idx]
                xs = nz_x[s_idx:e_idx]
                cy4 = int(np.clip(round(float(ys.mean()) / 4.0), 0, h4 - 1))
                cx4 = int(np.clip(round(float(xs.mean()) / 4.0), 0, w4 - 1))
                if inst_s4[cy4, cx4] == 0:
                    inst_s4[cy4, cx4] = k
                x0_s4 = max(0, int(xs.min() // 4) - pad_r - 1)
                y0_s4 = max(0, int(ys.min() // 4) - pad_r - 1)
                x1_s4 = min(w4 - 1, int(xs.max() // 4) + pad_r + 1)
                y1_s4 = min(h4 - 1, int(ys.max() // 4) + pad_r + 1)
                if x1_s4 <= x0_s4:
                    x1_s4 = min(w4 - 1, x0_s4 + 1)
                if y1_s4 <= y0_s4:
                    y1_s4 = min(h4 - 1, y0_s4 + 1)

            patch_ids = inst_s4[int(y0_s4) : int(y1_s4) + 1, int(x0_s4) : int(x1_s4) + 1]
            self_m = (patch_ids == k).astype(np.uint8)
            if self_m.sum() == 0:
                self_m[self_m.shape[0] // 2, self_m.shape[1] // 2] = 1

            int_masks[k - 1, 0] = cv2.resize(self_m.astype(np.float32), (R, R), interpolation=cv2.INTER_NEAREST)
            if int_masks[k - 1, 0].sum() == 0:
                int_masks[k - 1, 0, R // 2, R // 2] = 1.0

            if self.use_exterior_ring and ring_masks is not None:
                dil_m = cv2.dilate(self_m, ring_kernel)
                net_ring_m = ((dil_m == 1) & (patch_ids == 0)).astype(np.uint8)
                ring_masks[k - 1, 0] = cv2.resize(net_ring_m.astype(np.float32), (R, R), interpolation=cv2.INTER_NEAREST)

            xs_lin = np.linspace(x0_s4 + 0.5, x1_s4 + 0.5, R, dtype=np.float32) / w4 * 2.0 - 1.0
            ys_lin = np.linspace(y0_s4 + 0.5, y1_s4 + 0.5, R, dtype=np.float32) / h4 * 2.0 - 1.0
            gx, gy = np.meshgrid(xs_lin, ys_lin, indexing="xy")
            base_grids[k - 1, :, :, 0] = gx
            base_grids[k - 1, :, :, 1] = gy

        device = f_pre.device
        dtype = f_pre.dtype
        base_grid_t = torch.from_numpy(base_grids).to(device=device, dtype=dtype)
        m_int_t = torch.from_numpy(int_masks).to(device=device, dtype=dtype)
        m_ring_t = torch.from_numpy(ring_masks).to(device=device, dtype=dtype) if (self.use_exterior_ring and ring_masks is not None) else None

        def _sample_feat(feat_2d: torch.Tensor, grids: torch.Tensor) -> torch.Tensor:
            k_cnt, r_h, r_w, _ = grids.shape
            g_packed = grids.reshape(1, k_cnt * r_h, r_w, 2)
            sampled = F.grid_sample(
                feat_2d.unsqueeze(0),
                g_packed,
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )
            return sampled.squeeze(0).view(feat_2d.shape[0], k_cnt, r_h, r_w).permute(1, 0, 2, 3).contiguous()

        pre_rois = _sample_feat(f_pre, base_grid_t)
        mean_pre_int, std_pre_int = self._masked_mean_std(pre_rois, m_int_t)

        if self.use_parallax:
            rad = self.search_radius
            inst_s4_t = torch.from_numpy(inst_s4).to(device=device, dtype=torch.int64)
            flat_ids = inst_s4_t.view(-1)
            fg_idx = torch.nonzero(flat_ids > 0, as_tuple=False).squeeze(1)
            fg_bldg_ids = flat_ids[fg_idx] - 1
            counts = torch.bincount(fg_bldg_ids, minlength=k_num).clamp_min(1).unsqueeze(1).to(dtype)

            f_post_pad = F.pad(f_post.unsqueeze(0), (rad, rad, rad, rad), mode="replicate")[0]
            v_pre_norm = F.normalize(mean_pre_int.float(), dim=-1)

            sim_cols = []
            fg_y = torch.div(fg_idx, w4, rounding_mode="floor")
            fg_x = fg_idx % w4
            for u, v in self.uv_offsets.tolist():
                ui, vi = int(round(u)), int(round(v))
                shifted_feats = f_post_pad[:, fg_y + rad + vi, fg_x + rad + ui].t()
                cand_sum = torch.zeros((k_num, c_dim), device=device, dtype=dtype)
                cand_sum.index_add_(0, fg_bldg_ids, shifted_feats)
                cand_mean = (cand_sum / counts).float()
                sim = (v_pre_norm * F.normalize(cand_mean, dim=-1)).sum(dim=-1)
                sim_cols.append(sim)

            sim_mat = torch.stack(sim_cols, dim=-1)
            attn_w = F.softmax(sim_mat / self.softmax_temp, dim=-1)
            delta_p = attn_w @ self.uv_offsets.to(device=device, dtype=torch.float32)

            shift_norm = torch.stack(
                [delta_p[:, 0] * (2.0 / w4), delta_p[:, 1] * (2.0 / h4)],
                dim=-1,
            ).view(k_num, 1, 1, 2).to(dtype)
            aligned_grid_t = (base_grid_t + shift_norm).clamp(-1.0, 1.0)
        else:
            delta_p = f_pre.new_zeros((k_num, 2), dtype=torch.float32)
            aligned_grid_t = base_grid_t

        post_rois = _sample_feat(f_post, aligned_grid_t)
        mean_post_int, std_post_int = self._masked_mean_std(post_rois, m_int_t)
        feat_int = torch.cat(
            [mean_pre_int, mean_post_int, torch.abs(mean_pre_int - mean_post_int), std_post_int - std_pre_int],
            dim=-1,
        ).float()

        if self.use_exterior_ring and m_ring_t is not None:
            mean_pre_ring, std_pre_ring = self._masked_mean_std(pre_rois, m_ring_t)
            mean_post_ring, std_post_ring = self._masked_mean_std(post_rois, m_ring_t)
            feat_ctx = torch.cat(
                [mean_pre_ring, mean_post_ring, torch.abs(mean_pre_ring - mean_post_ring), std_post_ring - std_pre_ring],
                dim=-1,
            ).float()
            if self.gated_exterior_ring:
                h_int = self.int_proj(feat_int)
                h_ctx = self.ctx_proj(feat_ctx)
                gate = self.ctx_gate(torch.cat([h_int, h_ctx], dim=-1))
                fused = h_int + self.ctx_alpha.unsqueeze(0) * (gate * h_ctx)
            else:
                fused = torch.cat([feat_int, feat_ctx], dim=-1)
        else:
            fused = feat_int

        cls_logits = self.classifier(fused)
        return cls_logits, delta_p

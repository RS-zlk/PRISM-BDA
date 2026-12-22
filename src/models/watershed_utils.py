"""标记分水岭实例解耦与普通连通域后处理工具（供本方法模块 1 与 ChangeOS 等基线共用）。"""

from __future__ import annotations

import cv2
import numpy as np
from skimage.segmentation import watershed


def extract_watershed_instances(
    fg_prob: np.ndarray,
    bnd_prob: np.ndarray | None = None,
    fg_thr: float = 0.50,
    seed_thr: float = 0.60,
    min_area_px: int = 16,
) -> np.ndarray:
    """由前景概率图 P_fg 与紧邻接触缝概率图 P_bnd 切分独立建筑实例掩膜。

    当 bnd_prob 为 None 时退化为普通二值连通域标记（即 ChangeOS 基线后处理）。
    采用纯向量化 NumPy LUT 映射，数学结果与逐 ID 循环 100% 严格一致且提速数十倍。
    返回:
        inst_map: (H, W) int32，0 为背景，1..K 为紧凑连续编号的独立建筑实例。
    """
    fg_mask = fg_prob > fg_thr
    if not np.any(fg_mask):
        return np.zeros(fg_prob.shape, dtype=np.int32)

    if bnd_prob is None:
        _, labels = cv2.connectedComponents(fg_mask.astype(np.uint8), connectivity=8)
        raw_inst = labels.astype(np.int32)
    else:
        seed_score = fg_prob * (1.0 - np.clip(bnd_prob, 0.0, 1.0))
        seed_mask = (seed_score > seed_thr) & fg_mask
        num_seeds, markers = cv2.connectedComponents(seed_mask.astype(np.uint8), connectivity=8)

        # 保召回兜底：若个别小面积独栋前景块最高分介于 (fg_thr, seed_thr] 未生成种子，为其单独补 1 个种子
        num_fg_cc, fg_cc = cv2.connectedComponents(fg_mask.astype(np.uint8), connectivity=8)
        if num_fg_cc > 1:
            seeded = np.zeros(num_fg_cc, dtype=bool)
            seeded[0] = True
            seeded[np.unique(fg_cc[markers > 0])] = True
            cc_areas = np.bincount(fg_cc.ravel(), minlength=num_fg_cc)
            unseeded_valid = np.flatnonzero((~seeded) & (cc_areas >= min_area_px))
            if len(unseeded_valid) > 0:
                add_lut = np.zeros(num_fg_cc, dtype=np.int32)
                add_lut[unseeded_valid] = np.arange(int(num_seeds), int(num_seeds) + len(unseeded_valid), dtype=np.int32)
                add_markers = add_lut[fg_cc]
                fill_mask = add_markers > 0
                markers[fill_mask] = add_markers[fill_mask]

        raw_inst = watershed(-fg_prob, markers=markers, mask=fg_mask).astype(np.int32)

    max_id = int(raw_inst.max())
    if max_id == 0:
        return np.zeros(fg_prob.shape, dtype=np.int32)

    areas = np.bincount(raw_inst.ravel(), minlength=max_id + 1)
    keep_ids = np.flatnonzero(areas[1:] >= min_area_px) + 1
    if len(keep_ids) == 0:
        return np.zeros(fg_prob.shape, dtype=np.int32)

    lut = np.zeros(max_id + 1, dtype=np.int32)
    lut[keep_ids] = np.arange(1, len(keep_ids) + 1, dtype=np.int32)
    return lut[raw_inst]

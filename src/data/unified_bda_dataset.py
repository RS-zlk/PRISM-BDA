"""统一建筑损毁数据集（UnifiedBDADataset）防坑加载器与分水岭监督靶标生成器。

核心职责与五条硬性边界：
1. 严格以 splits/*.csv 清单枚举样本，彻底免疫目录中 macOS 残留的 ._* AppleDouble 文件。
2. 像素标签与 JSON 实例掩膜双端强制联立 valid_mask == 1，有效像素 < min_instance_area_px 的残片自动忽略。
3. 实例 JSON 统一采用 utf-8-sig 读取（兼容 UTF-8 BOM），允许 geo_reference.epsg 为 null，实例面积实时重算。
4. 官方标注中 iscrowd == 1 的群组区域单独栅格化为 crowd_mask，不生成内部接触缝惩罚且在评测中按 COCO 规范忽略。
5. 向量化极速生成建筑前景靶标 G_fg 与紧邻建筑接触缝靶标 G_bnd（仅高亮两栋紧邻建筑贴合缝，绝不腐蚀独栋小房外缘），
   并优雅兼容 annotations == [] 的空实例切片（K = 0）。
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset


def compute_contact_boundary_map(inst_map: np.ndarray, radius_px: int = 2) -> np.ndarray:
    """利用 O(H*W) 形态学极大/极小正值滤波，精确提取不同建筑实例之间的紧邻接触缝 G_bnd。

    参数:
        inst_map: (H, W) int32，0 表示背景，1..K 表示互不重叠的独立建筑实例 ID。
        radius_px: 接触缝检测半径（像素），默认 2 px（即两栋楼间距 <= 4 px 处生成接触缝）。
    返回:
        bnd_map: (H, W) uint8 ∈ {0, 1}，仅在两栋不同建筑紧邻交界处为 1，独栋建筑外边界为 0。
    """
    max_k = int(inst_map.max())
    if max_k <= 1:
        return np.zeros_like(inst_map, dtype=np.uint8)

    ksize = 2 * radius_px + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    # OpenCV uint16 支持 0..65535 个单图建筑实例
    inst_u16 = inst_map.astype(np.uint16)
    max_id = cv2.dilate(inst_u16, kernel)

    sentinel = np.uint16(min(65535, max_k + 1))
    pos_u16 = np.where(inst_u16 > 0, inst_u16, sentinel)
    min_pos_id = cv2.erode(pos_u16, kernel)

    seam = (max_id > 0) & (min_pos_id < sentinel) & (max_id != min_pos_id)
    return seam.astype(np.uint8)


def rasterize_segmentation_rings(segmentation: list[Any], height: int, width: int) -> np.ndarray:
    """将 COCO polygon segmentation 列表栅格化为 (H, W) uint8 二值掩膜。"""
    mask = np.zeros((height, width), dtype=np.uint8)
    if not isinstance(segmentation, list):
        return mask
    polys = []
    for ring in segmentation:
        if isinstance(ring, list) and len(ring) >= 6:
            pts = np.asarray(ring, dtype=np.float32).reshape(-1, 2)
            # JSON 顶点为像素坐标，四舍五入至整数栅格顶点
            polys.append(np.round(pts).astype(np.int32))
    if polys:
        cv2.fillPoly(mask, polys, 1)
    return mask


class UnifiedBDADataset(Dataset):
    """面向 BRIGHT_Turkey / Turkey_Nurdagi / Japan_Noto / Venezuela_2026 的统一数据集加载器。"""

    IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(
        self,
        subset_dir: str | Path,
        split_csv: str | Path,
        split: str = "train",
        only_pure_gt: bool = False,
        min_instance_area_px: int = 16,
        contact_radius_px: int = 2,
        raw_3cls_label_dir: str | Path | None = None,
        transform: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        normalize: bool = True,
    ) -> None:
        super().__init__()
        self.subset_dir = Path(subset_dir)
        self.split_csv = Path(split_csv)
        self.split = split
        self.only_pure_gt = only_pure_gt
        self.min_instance_area_px = min_instance_area_px
        self.contact_radius_px = contact_radius_px
        self.raw_3cls_label_dir = Path(raw_3cls_label_dir) if raw_3cls_label_dir is not None else None
        self.transform = transform
        self.normalize = normalize

        with open(self.split_csv, "r", encoding="utf-8-sig") as f:
            all_rows = list(csv.DictReader(f))

        self.records = []
        for r in all_rows:
            if split != "all" and r["split"] != split:
                continue
            if only_pure_gt and int(r.get("is_pure_gt", "1")) != 1:
                continue
            sid = r["sample_id"]
            assert not sid.startswith("._"), f"检测到非法 AppleDouble 样本名: {sid}"
            self.records.append(r)

        if not self.records:
            raise ValueError(f"在 {self.split_csv} 中未找到 split={split}, only_pure_gt={only_pure_gt} 的样本")

    def __len__(self) -> int:
        return len(self.records)

    def _read_rgb(self, path: Path) -> np.ndarray:
        with rasterio.open(path) as ds:
            arr = ds.read([1, 2, 3]).transpose(1, 2, 0)
        return arr

    def _read_mask(self, path: Path) -> np.ndarray:
        with rasterio.open(path) as ds:
            arr = ds.read(1)
        return arr

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        sid = rec["sample_id"]
        src_sid = rec.get("source_sample_id", sid)

        pre_rgb = self._read_rgb(self.subset_dir / "pre" / f"{sid}_pre_disaster.tif")
        post_rgb = self._read_rgb(self.subset_dir / "post_RGB" / f"{sid}_post_disaster.tif")
        valid_mask = (self._read_mask(self.subset_dir / "valid_mask" / f"{sid}_valid_mask.tif") == 1).astype(np.uint8)

        if self.raw_3cls_label_dir is not None:
            raw_lbl_path = self.raw_3cls_label_dir / f"{src_sid}_building_damage.tif"
            sem_label = self._read_mask(raw_lbl_path)
        else:
            sem_label = self._read_mask(self.subset_dir / "label" / f"{sid}_building_damage.tif")

        h, w = valid_mask.shape
        json_path = self.subset_dir / "instance_labels_json" / f"{sid}_instance_damage.json"
        with open(json_path, "r", encoding="utf-8-sig") as f:
            jdata = json.load(f)

        inst_map = np.zeros((h, w), dtype=np.int32)
        crowd_mask = np.zeros((h, w), dtype=np.uint8)
        inst_classes: list[int] = []

        anns = jdata.get("annotations", [])
        cur_id = 0
        for ann in anns:
            poly_mask = rasterize_segmentation_rings(ann.get("segmentation", []), h, w)
            poly_valid = poly_mask & valid_mask
            if int(ann.get("iscrowd", 0)) == 1:
                crowd_mask |= poly_valid
                continue

            # 覆盖绘入实例图（后绘优先，随后统一统计最终幸存像素面积，确保每个像素归属唯一实例）
            cat_id = int(ann.get("category_id", 1))
            if self.raw_3cls_label_dir is not None and int(poly_valid.sum()) > 0:
                # 三分类模式下从原始 0/1/2/3 栅格中投票恢复精确 1/2/3 等级
                vals = sem_label[poly_valid == 1]
                pos_vals = vals[vals > 0]
                if len(pos_vals) > 0:
                    cat_id = int(np.bincount(pos_vals).argmax())

            if int(poly_valid.sum()) >= self.min_instance_area_px:
                cur_id += 1
                inst_map[poly_valid == 1] = cur_id
                inst_classes.append(cat_id)

        # 二次紧凑重编号：防止大实例覆盖导致个别被遮盖小实例残余有效像素 < min_instance_area_px
        if cur_id > 0:
            areas = np.bincount(inst_map.ravel(), minlength=cur_id + 1)
            compact_map = np.zeros((h, w), dtype=np.int32)
            compact_classes: list[int] = []
            new_id = 0
            for old_id in range(1, cur_id + 1):
                if areas[old_id] >= self.min_instance_area_px:
                    new_id += 1
                    compact_map[inst_map == old_id] = new_id
                    compact_classes.append(inst_classes[old_id - 1])
            inst_map = compact_map
            inst_classes = compact_classes

        if self.transform is not None:
            transformed = self.transform(
                {
                    "pre_rgb": pre_rgb,
                    "post_rgb": post_rgb,
                    "sem_label": sem_label,
                    "valid_mask": valid_mask,
                    "inst_map": inst_map,
                    "crowd_mask": crowd_mask,
                }
            )
            pre_rgb = transformed["pre_rgb"]
            post_rgb = transformed["post_rgb"]
            sem_label = transformed["sem_label"]
            valid_mask = transformed["valid_mask"]
            inst_map = transformed["inst_map"]
            crowd_mask = transformed["crowd_mask"]
            # 数据增强（如随机裁剪/翻转）后重新过滤边缘小于最小面积阈值的截断实例
            max_id = int(inst_map.max())
            if max_id > 0:
                inst_map = np.where(valid_mask == 1, inst_map, 0)
                areas = np.bincount(inst_map.ravel(), minlength=max_id + 1)
                compact_map = np.zeros_like(inst_map)
                compact_classes = []
                new_id = 0
                for old_id in range(1, max_id + 1):
                    if areas[old_id] >= self.min_instance_area_px:
                        new_id += 1
                        compact_map[inst_map == old_id] = new_id
                        compact_classes.append(inst_classes[old_id - 1])
                inst_map = compact_map
                inst_classes = compact_classes

        # 严格屏蔽 valid_mask == 0 与 crowd 像素
        pixel_target = np.where((valid_mask == 1) & (crowd_mask == 0), sem_label, 255).astype(np.int64)
        fg_target = (((inst_map > 0) | (crowd_mask > 0)) & (valid_mask == 1)).astype(np.float32)
        bnd_target = compute_contact_boundary_map(inst_map, radius_px=self.contact_radius_px).astype(np.float32)
        bnd_valid_mask = ((valid_mask == 1) & (crowd_mask == 0)).astype(np.float32)

        if self.normalize:
            pre_f = (pre_rgb.astype(np.float32) / 255.0 - self.IMAGENET_MEAN) / self.IMAGENET_STD
            post_f = (post_rgb.astype(np.float32) / 255.0 - self.IMAGENET_MEAN) / self.IMAGENET_STD
        else:
            pre_f = pre_rgb.astype(np.float32) / 255.0
            post_f = post_rgb.astype(np.float32) / 255.0

        return {
            "sample_id": sid,
            "source_sample_id": src_sid,
            "is_pure_gt": int(rec.get("is_pure_gt", "1")),
            "pre_image": torch.from_numpy(pre_f.transpose(2, 0, 1)).contiguous(),
            "post_image": torch.from_numpy(post_f.transpose(2, 0, 1)).contiguous(),
            "valid_mask": torch.from_numpy(valid_mask.astype(np.uint8)),
            "crowd_mask": torch.from_numpy(crowd_mask.astype(np.uint8)),
            "pixel_target": torch.from_numpy(pixel_target),
            "fg_target": torch.from_numpy(fg_target),
            "bnd_target": torch.from_numpy(bnd_target),
            "bnd_valid_mask": torch.from_numpy(bnd_valid_mask),
            "inst_map": torch.from_numpy(inst_map.astype(np.int32)),
            "inst_classes": torch.tensor(inst_classes, dtype=torch.long),
        }


def bda_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """支持每张影像含可变数量 K_i（含 K_i = 0）建筑实例的批处理打包函数。"""
    stacked_keys = [
        "pre_image",
        "post_image",
        "valid_mask",
        "crowd_mask",
        "pixel_target",
        "fg_target",
        "bnd_target",
        "bnd_valid_mask",
        "inst_map",
    ]
    out: dict[str, Any] = {k: torch.stack([b[k] for b in batch], dim=0) for k in stacked_keys}
    out["sample_ids"] = [b["sample_id"] for b in batch]
    out["source_sample_ids"] = [b["source_sample_id"] for b in batch]
    out["is_pure_gt"] = [b["is_pure_gt"] for b in batch]
    out["inst_classes_list"] = [b["inst_classes"] for b in batch]
    return out

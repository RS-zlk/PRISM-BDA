"""xBD 灾前多灾种建筑实例定位与接触缝预训练数据集（严格只读 pre_disaster，绝不接触任何灾后或损毁标签）。

核心设计：
- 仅加载 xBD_Pre/{train,tier3,hold}/images/*_pre_disaster.png 与 labels/*_pre_disaster.json（features.xy WKT 多边形）。
- 实时栅格化紧凑建筑实例图 inst_map (1..K) 并调用与主任务 100% 一致的 compute_contact_boundary_map 生成接触缝靶标 G_bnd。
- 训练集内置随机尺度抖动 [0.75, 1.35] 与跨传感器色彩/亮度/对比度/饱和度抖动，
  专门增强单阶段定位骨干面向 Google Earth (Turkey_Nurdagi) 及 0.2m 航片 (Japan_Noto) 的跨源零样本泛化能力。
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from shapely import wkt as shapely_wkt
from torch.utils.data import Dataset

from src.data.unified_bda_dataset import UnifiedBDADataset, compute_contact_boundary_map


def _rasterize_xbd_xy_polygons(json_path: Path, height: int, width: int, min_area_px: int = 16) -> np.ndarray:
    """解析 xBD pre_disaster JSON 中的 features.xy 建筑 WKT 多边形并栅格化为 (H, W) int32 实例图。"""
    with open(json_path, "r", encoding="utf-8-sig") as f:
        meta = json.load(f)

    xy_feats = meta.get("features", {}).get("xy", [])
    if not xy_feats:
        return np.zeros((height, width), dtype=np.int32)

    parsed: list[tuple[float, list[np.ndarray], list[np.ndarray]]] = []
    for feat in xy_feats:
        wkt_str = feat.get("wkt", "")
        if not wkt_str:
            continue
        try:
            geom = shapely_wkt.loads(wkt_str)
        except Exception:
            continue
        if geom.is_empty:
            continue
        area = float(geom.area)
        if area < float(min_area_px):
            continue

        polys = list(geom.geoms) if geom.geom_type == "MultiPolygon" else ([geom] if geom.geom_type == "Polygon" else [])
        exteriors = []
        interiors = []
        for poly in polys:
            if poly.exterior is not None:
                ext = np.round(np.asarray(poly.exterior.coords, dtype=np.float32)).astype(np.int32)
                if len(ext) >= 3:
                    exteriors.append(ext)
            for ring in poly.interiors:
                hole = np.round(np.asarray(ring.coords, dtype=np.float32)).astype(np.int32)
                if len(hole) >= 3:
                    interiors.append(hole)
        if exteriors:
            parsed.append((area, exteriors, interiors))

    if not parsed:
        return np.zeros((height, width), dtype=np.int32)

    # 按面积降序绘制，防止大轮廓覆盖小轮廓
    parsed.sort(key=lambda x: x[0], reverse=True)
    inst_map = np.zeros((height, width), dtype=np.int32)
    cur_id = 0
    for _, exts, holes in parsed:
        cur_id += 1
        cv2.fillPoly(inst_map, exts, cur_id)
        if holes:
            cv2.fillPoly(inst_map, holes, 0)
    return inst_map


class XBDPreLocalizationDataset(Dataset):
    """xBD 全球多灾种灾前建筑前景 + 接触缝预训练数据集。"""

    def __init__(
        self,
        xbd_root: str | Path,
        splits: tuple[str, ...] = ("train", "tier3"),
        augment: bool = True,
        min_instance_area_px: int = 16,
        contact_radius_px: int = 2,
        max_samples: int = 0,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.xbd_root = Path(xbd_root)
        self.augment = augment
        self.min_instance_area_px = min_instance_area_px
        self.contact_radius_px = contact_radius_px

        pairs: list[tuple[Path, Path]] = []
        for sp in splits:
            img_dir = self.xbd_root / sp / "images"
            lbl_dir = self.xbd_root / sp / "labels"
            if not img_dir.exists() or not lbl_dir.exists():
                continue
            for img_p in sorted(img_dir.glob("*_pre_disaster.png")):
                if img_p.name.startswith("._"):
                    continue
                lbl_p = lbl_dir / img_p.name.replace(".png", ".json")
                if lbl_p.exists():
                    pairs.append((img_p, lbl_p))

        if not pairs:
            raise ValueError(f"在 {self.xbd_root} 的 {splits} 中未找到任何 pre_disaster 影像与标签对")

        if max_samples > 0 and len(pairs) > max_samples:
            rng = random.Random(seed)
            idx = sorted(rng.sample(range(len(pairs)), max_samples))
            pairs = [pairs[i] for i in idx]

        self.pairs = pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def _augment(self, img: np.ndarray, inst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w = img.shape[:2]

        # 1. 随机翻转与 90 度旋转
        if random.random() < 0.5:
            img = np.ascontiguousarray(img[:, ::-1])
            inst = np.ascontiguousarray(inst[:, ::-1])
        if random.random() < 0.5:
            img = np.ascontiguousarray(img[::-1, :])
            inst = np.ascontiguousarray(inst[::-1, :])
        k_rot = random.randint(0, 3)
        if k_rot > 0:
            img = np.ascontiguousarray(np.rot90(img, k_rot))
            inst = np.ascontiguousarray(np.rot90(inst, k_rot))

        # 2. 随机尺度抖动 [0.75, 1.35] -> 模拟 0.2m 航片与 0.5m 卫星分辨率差异
        if random.random() < 0.65:
            scale = random.uniform(0.75, 1.35)
            nh, nw = max(64, int(round(h * scale))), max(64, int(round(w * scale)))
            img_s = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
            inst_s = cv2.resize(inst, (nw, nh), interpolation=cv2.INTER_NEAREST)
            if nh >= h and nw >= w:
                y0 = random.randint(0, nh - h)
                x0 = random.randint(0, nw - w)
                img = img_s[y0 : y0 + h, x0 : x0 + w]
                inst = inst_s[y0 : y0 + h, x0 : x0 + w]
            else:
                canvas_img = np.zeros((h, w, 3), dtype=np.uint8)
                canvas_inst = np.zeros((h, w), dtype=np.int32)
                y0 = random.randint(0, h - nh)
                x0 = random.randint(0, w - nw)
                canvas_img[y0 : y0 + nh, x0 : x0 + nw] = img_s
                canvas_inst[y0 : y0 + nh, x0 : x0 + nw] = inst_s
                img, inst = canvas_img, canvas_inst

        # 3. 跨传感器辐射/色温/伽马扰动（提升 Google Earth 与航片泛化）
        if random.random() < 0.80:
            f = img.astype(np.float32) / 255.0
            # 每通道独立轻微色温增益 + 亮度对比度 + 伽马
            gains = np.array([random.uniform(0.85, 1.15) for _ in range(3)], dtype=np.float32).reshape(1, 1, 3)
            bias = random.uniform(-0.08, 0.08)
            gamma = random.uniform(0.82, 1.22)
            f = np.clip(f * gains + bias, 0.0, 1.0)
            f = np.power(f, gamma)
            img = np.clip(f * 255.0, 0.0, 255.0).astype(np.uint8)

        return img, inst

    def __getitem__(self, idx: int) -> dict[str, Any]:
        img_p, lbl_p = self.pairs[idx]
        bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"无法读取图像: {img_p}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]

        inst_map = _rasterize_xbd_xy_polygons(lbl_p, h, w, min_area_px=self.min_instance_area_px)
        if self.augment:
            rgb, inst_map = self._augment(rgb, inst_map)

        # 有效区域掩膜（过滤全黑填充边）
        valid_mask = (rgb.max(axis=2) > 0).astype(np.uint8)
        inst_map = np.where(valid_mask == 1, inst_map, 0).astype(np.int32)
        fg_target = (inst_map > 0).astype(np.float32)
        bnd_target = compute_contact_boundary_map(inst_map, radius_px=self.contact_radius_px).astype(np.float32)

        img_f = rgb.astype(np.float32) / 255.0
        img_f = (img_f - UnifiedBDADataset.IMAGENET_MEAN) / UnifiedBDADataset.IMAGENET_STD
        img_t = torch.from_numpy(img_f.transpose(2, 0, 1)).contiguous()

        return {
            "sample_id": img_p.stem,
            "image": img_t,
            "fg_target": torch.from_numpy(fg_target),
            "bnd_target": torch.from_numpy(bnd_target),
            "valid_mask": torch.from_numpy(valid_mask),
            "inst_map": torch.from_numpy(inst_map),
        }

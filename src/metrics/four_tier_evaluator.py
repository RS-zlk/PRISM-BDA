"""四层实例匹配 + 像素级统一建筑损毁评估引擎（FourTierBDAEvaluator）。

严格实现全场景全局累计评价（Corpus-level Accumulation，拒绝按切片简单算术平均导致的稀疏片权重失真）：
- Layer 1（自动实例定位质量）：实例匈牙利一对一匹配（IoU >= 0.5）检出 Precision / Recall / F1 (RQ) / SQ / PQ + 像素前景 IoU；
- Layer 2（Oracle 真值实例下的损毁分类）：输入真实建筑轮廓时的 BA / 各类 F1 / Macro-F1；
- Layer 3（已匹配预测实例下的损毁分类）：在成功匹配的预测实例子集上的 BA / 各类 F1 / Macro-F1；
- Layer 4（端到端全场景实例级损毁制图，核心金标准）：纳入全部漏检(FN)、误检(FP)与错分的端到端实例各类 F1、
  Macro-F1、调和平均 Harmonic-F1、实例级 xView2 综合分，以及标准像素级 xView2 F1。
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment


def compute_pairwise_iou_sparse(pred_map: np.ndarray, gt_map: np.ndarray, num_pred: int, num_gt: int) -> np.ndarray:
    """利用稀疏共现直方图在 O(H*W) 时间内精确计算 (num_pred, num_gt) 实例两两掩膜 IoU 矩阵。"""
    if num_pred == 0 or num_gt == 0:
        return np.zeros((num_pred, num_gt), dtype=np.float64)

    pred_areas = np.bincount(pred_map.ravel(), minlength=num_pred + 1)[1 : num_pred + 1].astype(np.float64)
    gt_areas = np.bincount(gt_map.ravel(), minlength=num_gt + 1)[1 : num_gt + 1].astype(np.float64)

    fg_both = (pred_map > 0) & (gt_map > 0)
    if not np.any(fg_both):
        return np.zeros((num_pred, num_gt), dtype=np.float64)

    p_ids = pred_map[fg_both].astype(np.int64) - 1
    g_ids = gt_map[fg_both].astype(np.int64) - 1
    pair_keys = p_ids * num_gt + g_ids
    uniq_keys, inter_counts = np.unique(pair_keys, return_counts=True)

    iou_mat = np.zeros((num_pred, num_gt), dtype=np.float64)
    up = uniq_keys // num_gt
    ug = uniq_keys % num_gt
    unions = pred_areas[up] + gt_areas[ug] - inter_counts
    iou_mat[up, ug] = inter_counts / np.maximum(unions, 1e-9)
    return iou_mat


def _prf1(tp: float, fp: float, fn: float) -> dict[str, float]:
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2.0 * p * r / (p + r) if (p + r) > 0 else 0.0
    return {"precision": round(p * 100.0, 2), "recall": round(r * 100.0, 2), "f1": round(f1 * 100.0, 2)}


def _harmonic_mean(vals: list[float]) -> float:
    if not vals or any(v <= 0.0 for v in vals):
        return 0.0
    return float(len(vals) / sum(1.0 / v for v in vals))


def _confusion_metrics(cm: np.ndarray, class_names: list[str]) -> dict[str, Any]:
    """由 C x C 混淆矩阵（行=真实类，列=预测类）计算 BA、各类 F1、Macro-F1 与 Harmonic-F1（百分制）。"""
    c_num = cm.shape[0]
    recalls = []
    f1s = {}
    for i, cname in enumerate(class_names):
        tp = float(cm[i, i])
        fn = float(cm[i, :].sum() - tp)
        fp = float(cm[:, i].sum() - tp)
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = 2.0 * p * r / (p + r) if (p + r) > 0 else 0.0
        if (tp + fn) > 0:
            recalls.append(r * 100.0)
        f1s[f"f1_{cname}"] = round(f1 * 100.0, 2)

    ba = float(np.mean(recalls)) if recalls else 0.0
    f1_list = list(f1s.values())
    return {
        "balanced_accuracy": round(ba, 2),
        **f1s,
        "macro_f1": round(float(np.mean(f1_list)) if f1_list else 0.0, 2),
        "harmonic_f1": round(_harmonic_mean(f1_list), 2),
        "total_evaluated_instances": int(cm.sum()),
    }


class FourTierBDAEvaluator:
    """支持二分类（intact/damaged）与三分类（intact/damaged/destroyed）的四层统一评测器。"""

    def __init__(
        self,
        num_damage_classes: int = 2,
        iou_threshold: float = 0.50,
        min_instance_area_px: int = 16,
        crowd_iof_threshold: float = 0.50,
    ) -> None:
        if num_damage_classes == 2:
            self.class_names = ["intact", "damaged"]
        elif num_damage_classes == 3:
            self.class_names = ["intact", "damaged", "destroyed"]
        else:
            raise ValueError(f"不支持的损毁类别数: {num_damage_classes}")

        self.num_classes = num_damage_classes
        self.iou_threshold = iou_threshold
        self.min_instance_area_px = min_instance_area_px
        self.crowd_iof_threshold = crowd_iof_threshold
        self.reset()

    def reset(self) -> None:
        self.num_tiles = 0
        # Layer 1: 实例定位与像素定位统计
        self.loc_tp = 0
        self.loc_fp = 0
        self.loc_fn = 0
        self.loc_matched_iou_sum = 0.0
        self.px_fg_tp = 0
        self.px_fg_fp = 0
        self.px_fg_fn = 0

        # Layer 2 & Layer 3: C x C 混淆矩阵
        self.has_oracle = False
        self.oracle_cm = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        self.matched_cm = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

        # Layer 4: 端到端全场景实例级 TP / FP / FN + 像素级 (C+1)x(C+1) 混淆矩阵（含背景 0）
        self.e2e_tp = np.zeros(self.num_classes, dtype=np.int64)
        self.e2e_fp = np.zeros(self.num_classes, dtype=np.int64)
        self.e2e_fn = np.zeros(self.num_classes, dtype=np.int64)
        self.px_cm = np.zeros((self.num_classes + 1, self.num_classes + 1), dtype=np.int64)

    def update_tile(
        self,
        pred_inst_map: np.ndarray,
        pred_inst_classes: np.ndarray | list[int],
        gt_inst_map: np.ndarray,
        gt_inst_classes: np.ndarray | list[int],
        valid_mask: np.ndarray,
        crowd_mask: np.ndarray | None = None,
        gt_pixel_target: np.ndarray | None = None,
        pred_pixel_map: np.ndarray | None = None,
        oracle_pred_classes: np.ndarray | list[int] | None = None,
    ) -> None:
        """累计单张 1024x1024 切片的预测与真值（自动执行 valid_mask == 1 与 crowd 过滤）。"""
        self.num_tiles += 1
        valid = valid_mask == 1
        crowd = (crowd_mask == 1) & valid if crowd_mask is not None else np.zeros_like(valid)

        # 1. 裁剪并紧凑重排有效预测实例（类别取值 1..C）
        p_raw = np.where(valid, pred_inst_map, 0).astype(np.int32)
        p_cls_in = np.asarray(pred_inst_classes, dtype=np.int64)
        max_p = int(p_raw.max())
        p_map = np.zeros_like(p_raw)
        p_classes: list[int] = []
        if max_p > 0:
            p_areas = np.bincount(p_raw.ravel(), minlength=max_p + 1)
            new_k = 0
            for old_k in range(1, max_p + 1):
                if p_areas[old_k] >= self.min_instance_area_px:
                    new_k += 1
                    p_map[p_raw == old_k] = new_k
                    p_classes.append(int(p_cls_in[old_k - 1]))
        num_p = len(p_classes)

        # 2. 真值实例（UnifiedBDADataset 已保证 1..M 紧凑有效）
        g_map = np.where(valid, gt_inst_map, 0).astype(np.int32)
        g_classes = [int(x) for x in gt_inst_classes]
        num_g = len(g_classes)

        # Layer 2: Oracle 真值实例分类（如果提供）
        if oracle_pred_classes is not None and num_g > 0:
            self.has_oracle = True
            o_cls = [int(x) for x in oracle_pred_classes]
            assert len(o_cls) == num_g, "oracle_pred_classes 长度须等于真值实例数"
            for yt, yp in zip(g_classes, o_cls):
                self.oracle_cm[yt - 1, yp - 1] += 1

        # 3. 匈牙利一对一实例匹配（IoU >= 0.5）
        iou_mat = compute_pairwise_iou_sparse(p_map, g_map, num_p, num_g)
        matched_p: set[int] = set()
        matched_g: set[int] = set()
        matched_pairs: list[tuple[int, int, float]] = []
        if num_p > 0 and num_g > 0:
            row_ind, col_ind = linear_sum_assignment(-iou_mat)
            for r, c in zip(row_ind, col_ind):
                iou_val = float(iou_mat[r, c])
                if iou_val >= self.iou_threshold:
                    matched_p.add(int(r))
                    matched_g.add(int(c))
                    matched_pairs.append((int(r), int(c), iou_val))

        # 4. COCO crowd 忽略过滤：未匹配预测实例若 >50% 面积落在 crowd_mask 内，不计入 FP
        ignored_crowd_p: set[int] = set()
        if num_p > 0 and np.any(crowd):
            p_tot_areas = np.bincount(p_map.ravel(), minlength=num_p + 1)
            p_crd_areas = np.bincount(p_map[crowd].ravel(), minlength=num_p + 1)
            for k_idx in range(num_p):
                if k_idx not in matched_p:
                    iof = p_crd_areas[k_idx + 1] / max(1, p_tot_areas[k_idx + 1])
                    if iof > self.crowd_iof_threshold:
                        ignored_crowd_p.add(k_idx)

        valid_unmatched_p = [k for k in range(num_p) if k not in matched_p and k not in ignored_crowd_p]
        unmatched_g = [m for m in range(num_g) if m not in matched_g]

        # Layer 1 累计
        self.loc_tp += len(matched_pairs)
        self.loc_fp += len(valid_unmatched_p)
        self.loc_fn += len(unmatched_g)
        self.loc_matched_iou_sum += sum(iou_val for _, _, iou_val in matched_pairs)

        # Layer 3 & Layer 4 实例级累计
        for k_idx, m_idx, _ in matched_pairs:
            yp = p_classes[k_idx] - 1
            yt = g_classes[m_idx] - 1
            self.matched_cm[yt, yp] += 1
            if yp == yt:
                self.e2e_tp[yt] += 1
            else:
                self.e2e_fp[yp] += 1
                self.e2e_fn[yt] += 1

        for k_idx in valid_unmatched_p:
            yp = p_classes[k_idx] - 1
            self.e2e_fp[yp] += 1

        for m_idx in unmatched_g:
            yt = g_classes[m_idx] - 1
            self.e2e_fn[yt] += 1

        # 5. 像素级前景与 xView2 统计（若未显式给 pred_pixel_map，自动由预测实例与类别回填生成）
        if pred_pixel_map is None:
            pred_px = np.zeros_like(p_map, dtype=np.int64)
            if num_p > 0:
                lut = np.array([0] + p_classes, dtype=np.int64)
                pred_px = lut[p_map]
        else:
            pred_px = pred_pixel_map.astype(np.int64)

        if gt_pixel_target is not None:
            eval_px = valid & (~crowd) & (gt_pixel_target != 255)
            gt_px = gt_pixel_target[eval_px].astype(np.int64)
        else:
            eval_px = valid & (~crowd)
            lut_g = np.array([0] + g_classes, dtype=np.int64)
            gt_px = lut_g[g_map][eval_px]

        pr_px = np.clip(pred_px[eval_px], 0, self.num_classes)
        gt_px = np.clip(gt_px, 0, self.num_classes)

        fg_p = pr_px > 0
        fg_g = gt_px > 0
        self.px_fg_tp += int(np.sum(fg_p & fg_g))
        self.px_fg_fp += int(np.sum(fg_p & (~fg_g)))
        self.px_fg_fn += int(np.sum((~fg_p) & fg_g))

        k_num = self.num_classes + 1
        idx_flat = gt_px * k_num + pr_px
        self.px_cm += np.bincount(idx_flat, minlength=k_num * k_num).reshape(k_num, k_num)

    def summarize(self) -> dict[str, Any]:
        """汇总输出完整的四层指标字典。"""
        # Layer 1
        loc_prf = _prf1(self.loc_tp, self.loc_fp, self.loc_fn)
        rq = loc_prf["f1"] / 100.0
        sq = (self.loc_matched_iou_sum / self.loc_tp) if self.loc_tp > 0 else 0.0
        pq = sq * rq * 100.0
        px_denom = self.px_fg_tp + self.px_fg_fp + self.px_fg_fn
        px_fg_iou = (self.px_fg_tp / px_denom * 100.0) if px_denom > 0 else 0.0
        px_fg_prf = _prf1(self.px_fg_tp, self.px_fg_fp, self.px_fg_fn)

        layer1 = {
            "inst_precision": loc_prf["precision"],
            "inst_recall": loc_prf["recall"],
            "inst_f1_rq": loc_prf["f1"],
            "inst_sq": round(sq * 100.0, 2),
            "inst_pq": round(pq, 2),
            "pixel_fg_iou": round(px_fg_iou, 2),
            "pixel_fg_f1": px_fg_prf["f1"],
            "counts": {"tp": self.loc_tp, "fp": self.loc_fp, "fn": self.loc_fn},
        }

        # Layer 2
        layer2 = _confusion_metrics(self.oracle_cm, self.class_names) if self.has_oracle else None

        # Layer 3
        layer3 = _confusion_metrics(self.matched_cm, self.class_names)

        # Layer 4 (End-to-End Instance + Pixel xView2)
        e2e_per_cls = {}
        e2e_f1_vals = []
        for i, cname in enumerate(self.class_names):
            m = _prf1(float(self.e2e_tp[i]), float(self.e2e_fp[i]), float(self.e2e_fn[i]))
            e2e_per_cls[cname] = m
            e2e_f1_vals.append(m["f1"])

        inst_macro_f1 = float(np.mean(e2e_f1_vals)) if e2e_f1_vals else 0.0
        inst_harm_f1 = _harmonic_mean(e2e_f1_vals)
        inst_xview2_overall = 0.30 * loc_prf["f1"] + 0.70 * inst_harm_f1

        # Pixel-level xView2 reference
        px_cls_f1s = {}
        for i, cname in enumerate(self.class_names):
            c_idx = i + 1
            tp = float(self.px_cm[c_idx, c_idx])
            fp = float(self.px_cm[:, c_idx].sum() - tp)
            fn = float(self.px_cm[c_idx, :].sum() - tp)
            px_cls_f1s[f"pixel_f1_{cname}"] = _prf1(tp, fp, fn)["f1"]
        px_harm_f1 = _harmonic_mean(list(px_cls_f1s.values()))
        px_xview2_overall = 0.30 * px_fg_prf["f1"] + 0.70 * px_harm_f1

        layer4 = {
            "per_class_instance": e2e_per_cls,
            "inst_macro_f1": round(inst_macro_f1, 2),
            "inst_harmonic_f1": round(inst_harm_f1, 2),
            "inst_xview2_overall": round(inst_xview2_overall, 2),
            "pixel_reference": {
                "pixel_f1_loc": px_fg_prf["f1"],
                **px_cls_f1s,
                "pixel_f1_damage_harmonic": round(px_harm_f1, 2),
                "pixel_xview2_overall": round(px_xview2_overall, 2),
            },
        }

        return {
            "num_tiles": self.num_tiles,
            "Layer1_Localization": layer1,
            "Layer2_Oracle_GT_Classification": layer2,
            "Layer3_Matched_Pred_Classification": layer3,
            "Layer4_EndToEnd_Scene_BDA": layer4,
        }

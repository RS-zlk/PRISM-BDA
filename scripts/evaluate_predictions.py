#!/usr/bin/env python3
"""统一四层实例匹配 + 像素级 BDA 离线评测命令行入口。

输入预测目录结构约定：
- pred_dir/inst_map/{sample_id}.tif 或 .npy: (1024, 1024) int32 预测实例掩膜（1..K）
- pred_dir/inst_cls/{sample_id}.json: {"classes": [c_1, ..., c_K], "oracle_classes": [...](可选)}
自动联立 UnifiedBDADataset 的 valid_mask 与 crowd_mask，在 BRIGHT_Turkey 测试集上默认同步输出
all_test 与 official_or_manual_only 双口径四层指标 JSON。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rasterio

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.unified_bda_dataset import UnifiedBDADataset
from src.metrics.four_tier_evaluator import FourTierBDAEvaluator


def _load_inst_map(pred_dir: Path, sid: str) -> np.ndarray:
    npy_p = pred_dir / "inst_map" / f"{sid}.npy"
    tif_p = pred_dir / "inst_map" / f"{sid}.tif"
    if npy_p.exists():
        return np.load(npy_p).astype(np.int32)
    if tif_p.exists():
        with rasterio.open(tif_p) as ds:
            return ds.read(1).astype(np.int32)
    raise FileNotFoundError(f"未找到样本 {sid} 的预测实例掩膜 (.npy 或 .tif)")


def run_eval(dataset: UnifiedBDADataset, pred_dir: Path, num_classes: int) -> dict:
    evaluator = FourTierBDAEvaluator(num_damage_classes=num_classes)
    for idx in range(len(dataset)):
        item = dataset[idx]
        sid = item["sample_id"]
        pred_map = _load_inst_map(pred_dir, sid)
        with open(pred_dir / "inst_cls" / f"{sid}.json", "r", encoding="utf-8") as f:
            cinfo = json.load(f)
        evaluator.update_tile(
            pred_inst_map=pred_map,
            pred_inst_classes=cinfo.get("classes", []),
            gt_inst_map=item["inst_map"].numpy(),
            gt_inst_classes=item["inst_classes"].numpy(),
            valid_mask=item["valid_mask"].numpy(),
            crowd_mask=item["crowd_mask"].numpy(),
            gt_pixel_target=item["pixel_target"].numpy(),
            oracle_pred_classes=cinfo.get("oracle_classes"),
        )
    return evaluator.summarize()


def main() -> None:
    parser = argparse.ArgumentParser(description="运行四层统一 BDA 实例与像素评测")
    parser.add_argument("--subset-dir", type=Path, required=True, help="数据集子目录，如 .../BRIGHT_Turkey")
    parser.add_argument("--split-csv", type=Path, required=True, help="划分清单 CSV 路径")
    parser.add_argument("--pred-dir", type=Path, required=True, help="模型预测结果目录")
    parser.add_argument("--split", type=str, default="test", help="评测子集名，默认 test")
    parser.add_argument("--num-classes", type=int, default=2, choices=[2, 3], help="损毁类别数（2 或 3）")
    parser.add_argument("--output-json", type=Path, required=True, help="评测报告输出 JSON 路径")
    args = parser.parse_args()

    ds_all = UnifiedBDADataset(args.subset_dir, args.split_csv, split=args.split, only_pure_gt=False, normalize=False)
    results = {"all_split": run_eval(ds_all, args.pred_dir, args.num_classes)}

    # 若包含非纯官方/人工样本（如 BRIGHT_Turkey 的 gba_preseg），自动追加纯官方+人工口径
    pure_flags = [int(r.get("is_pure_gt", "1")) for r in ds_all.records]
    if any(f == 0 for f in pure_flags):
        ds_pure = UnifiedBDADataset(args.subset_dir, args.split_csv, split=args.split, only_pure_gt=True, normalize=False)
        results["official_or_manual_only"] = run_eval(ds_pure, args.pred_dir, args.num_classes)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

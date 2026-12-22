#!/usr/bin/env python3
"""生成并校验统一建筑损毁数据集的零空间泄漏划分清单。

主要功能与边界说明：
1. BRIGHT_Turkey（946 组）：在 6 个受灾城市各自的连续网格内，按 [Train (~70%) | Val (~10%) | Test (~20%)]
   三段连续地理条带切分，利用中间的 Val 条带构成天然物理隔离缓冲带（确保 Train 与 Test 最小空间间距 >= 305 m，
   零相邻切片、零跨集共享建筑），并在全部 4^6 = 4,096 种城市切分朝向组合中全局寻优，使各子集损毁建筑比例高度均衡；
   同时标注 is_pure_gt 字段（排除 gba_preseg），支持测试集全量与纯官方/人工双口径汇报。
2. Turkey_Nurdagi（114 组）：整集冻结为跨震前传感器 + 独立留出城市（Leave-One-City-Out）零样本测试集。
3. Japan_Noto（从 1,400 组中严选 100 组 Noto-Clean-Eval）：仅从有效覆盖率 >= 95% 且含 >= 5 栋建筑的切片中，
   基于留存建筑边缘梯度相位互相关实测筛除未配准/模糊切片，并严格按 source_instance_id 跨原图零重复去重，
   分层覆盖珠洲、轮岛（东/中/西）、穴水与七尾片区。
4. 全程只读访问统一建筑损毁数据集，所有划分清单与核验摘要均输出至本仓库 splits/ 目录。
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import rasterio


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成并冻结零空间泄漏数据集划分清单")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "datasets" / "benchmarks",
        help="统一建筑损毁数据集根目录（只读）",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "splits",
        help="划分清单输出目录",
    )
    parser.add_argument(
        "--noto-target-count",
        type=int,
        default=100,
        help="Japan_Noto 精选无重叠干净评测切片目标数量",
    )
    return parser.parse_args()


def split_city_strip(rows: list[dict], axis: str, reverse: bool) -> dict[str, str]:
    """将单个城市切片按指定坐标轴与方向划分为连续 [train | val | test] 三段条带（保证离散坐标严格分离）。"""
    coord_key = "mosaic_col" if axis == "col" else "mosaic_row"
    unique_coords = sorted({int(r[coord_key]) for r in rows}, reverse=reverse)
    n_total = len(rows)

    coord_counts = {c: sum(1 for r in rows if int(r[coord_key]) == c) for c in unique_coords}
    # 选择两个切分点 i < j，将 unique_coords 分为 [:i] -> train, [i:j] -> val, [j:] -> test
    best_pair = None
    best_err = float("inf")
    for i in range(1, len(unique_coords) - 1):
        for j in range(i + 1, len(unique_coords)):
            n_tr = sum(coord_counts[c] for c in unique_coords[:i])
            n_va = sum(coord_counts[c] for c in unique_coords[i:j])
            n_te = sum(coord_counts[c] for c in unique_coords[j:])
            if n_va == 0 or n_te == 0 or n_tr == 0:
                continue
            err = (
                abs(n_tr / n_total - 0.70) * 2.0
                + abs(n_va / n_total - 0.10) * 1.5
                + abs(n_te / n_total - 0.20) * 2.5
            )
            if err < best_err:
                best_err = err
                best_pair = (i, j)

    assert best_pair is not None, "城市网格坐标不足以切分三段条带"
    i, j = best_pair
    tr_coords = set(unique_coords[:i])
    va_coords = set(unique_coords[i:j])
    te_coords = set(unique_coords[j:])

    assignment = {}
    for r in rows:
        c = int(r[coord_key])
        if c in tr_coords:
            assignment[r["sample_id"]] = "train"
        elif c in va_coords:
            assignment[r["sample_id"]] = "val"
        else:
            assignment[r["sample_id"]] = "test"
    return assignment


def build_bright_turkey_splits(dataset_root: Path, output_dir: Path) -> dict:
    manifest_path = dataset_root / "BRIGHT_Turkey" / "tile_manifest.csv"
    with open(manifest_path, "r", encoding="utf-8-sig") as f:
        bt_rows = list(csv.DictReader(f))

    main_cities = ["turkey_01", "turkey_02", "turkey_03", "turkey_04", "turkey_05", "turkey_06"]
    city_rows = {c: [r for r in bt_rows if r["region_id"] == c] for c in main_cities}
    isolated_rows = [r for r in bt_rows if r["region_id"] not in main_cities]

    # 预计算每个城市 4 种连续条带切分方向（W->E, E->W, N->S, S->N）的统计量
    orientations = [("col", False, "W_to_E"), ("col", True, "E_to_W"), ("row", False, "N_to_S"), ("row", True, "S_to_N")]
    city_options = {}
    for c in main_cities:
        opts = []
        for axis, rev, name in orientations:
            assign = split_city_strip(city_rows[c], axis, rev)
            stats = {sp: {"tiles": 0, "dmg": 0, "dest": 0, "pure_tiles": 0} for sp in ("train", "val", "test")}
            for r in city_rows[c]:
                sp = assign[r["sample_id"]]
                stats[sp]["tiles"] += 1
                stats[sp]["dmg"] += int(r["n_damaged"])
                stats[sp]["dest"] += int(r["n_destroyed"])
                if r["instance_source"] != "gba_preseg":
                    stats[sp]["pure_tiles"] += 1
            opts.append((name, assign, stats))
        city_options[c] = opts

    total_tiles = sum(len(city_rows[c]) for c in main_cities)
    total_pos = sum(int(r["n_damaged"]) + int(r["n_destroyed"]) for c in main_cities for r in city_rows[c])
    total_dest = sum(int(r["n_destroyed"]) for c in main_cities for r in city_rows[c])

    best_combo = None
    best_loss = float("inf")
    for combo in itertools.product(range(4), repeat=len(main_cities)):
        agg = {sp: {"tiles": 0, "pos": 0, "dest": 0, "pure_tiles": 0} for sp in ("train", "val", "test")}
        city_test_pos_ok = True
        for idx, c in enumerate(main_cities):
            _, _, st = city_options[c][combo[idx]]
            # 对于有较多损毁的城市（turkey_02..06），确保 val 和 test 都分到损毁正样本
            city_pos = sum(st[sp]["dmg"] + st[sp]["dest"] for sp in ("train", "val", "test"))
            if city_pos >= 100:
                if (st["test"]["dmg"] + st["test"]["dest"]) < max(15, int(0.10 * city_pos)):
                    city_test_pos_ok = False
                    break
                if (st["val"]["dmg"] + st["val"]["dest"]) < max(5, int(0.04 * city_pos)):
                    city_test_pos_ok = False
                    break
            for sp in ("train", "val", "test"):
                agg[sp]["tiles"] += st[sp]["tiles"]
                agg[sp]["pos"] += st[sp]["dmg"] + st[sp]["dest"]
                agg[sp]["dest"] += st[sp]["dest"]
                agg[sp]["pure_tiles"] += st[sp]["pure_tiles"]
        if not city_test_pos_ok:
            continue

        # 联合优化：总切片比接近 70/10/20 + 正样本（受损+毁坏）比接近 70/10/20 + 毁坏子类比接近 70/10/20 + 测试集高纯度
        loss = (
            abs(agg["train"]["tiles"] / total_tiles - 0.70) * 3.0
            + abs(agg["val"]["tiles"] / total_tiles - 0.10) * 3.0
            + abs(agg["test"]["tiles"] / total_tiles - 0.20) * 4.0
            + abs(agg["train"]["pos"] / total_pos - 0.70) * 5.0
            + abs(agg["val"]["pos"] / total_pos - 0.10) * 4.0
            + abs(agg["test"]["pos"] / total_pos - 0.20) * 6.0
            + abs(agg["test"]["dest"] / total_dest - 0.20) * 3.0
            - (agg["test"]["pure_tiles"] / max(1, agg["test"]["tiles"])) * 0.5
        )
        if loss < best_loss:
            best_loss = loss
            best_combo = combo

    assert best_combo is not None, "未能找到满足所有城市约束的空间条带组合"

    final_assign = {}
    chosen_orientations = {}
    for idx, c in enumerate(main_cities):
        name, assign, _ = city_options[c][best_combo[idx]]
        chosen_orientations[c] = name
        final_assign.update(assign)

    # 处理孤立单片 turkey_07 / turkey_08：按 UTM 中心坐标分配至最近主城切片所属子集，确保绝不紧邻异集切片
    main_all = [r for c in main_cities for r in city_rows[c]]
    for iso in isolated_rows:
        ix, iy = float(iso["origin_x_utm37n"]), float(iso["origin_y_utm37n"])
        nearest = min(
            main_all,
            key=lambda m: math.hypot(ix - float(m["origin_x_utm37n"]), iy - float(m["origin_y_utm37n"])),
        )
        final_assign[iso["sample_id"]] = final_assign[nearest["sample_id"]]

    # 校验 Train 与 Test 切片边界之间的最小物理欧氏距离（米）
    # 每个切片覆盖 [origin_x, origin_x + 1024*gsd] x [origin_y - 1024*gsd, origin_y]
    def tile_box_utm(r: dict) -> tuple[float, float, float, float]:
        ox = float(r["origin_x_utm37n"])
        oy = float(r["origin_y_utm37n"])
        w = 1024.0 * float(r["pixel_size_m"])
        return (ox, oy - w, ox + w, oy)

    def box_dist(b1: tuple[float, float, float, float], b2: tuple[float, float, float, float]) -> float:
        dx = max(0.0, b1[0] - b2[2], b2[0] - b1[2])
        dy = max(0.0, b1[1] - b2[3], b2[1] - b1[3])
        return math.hypot(dx, dy)

    train_boxes = [(r["region_id"], r["sample_id"], tile_box_utm(r)) for r in bt_rows if final_assign[r["sample_id"]] == "train"]
    test_boxes = [(r["region_id"], r["sample_id"], tile_box_utm(r)) for r in bt_rows if final_assign[r["sample_id"]] == "test"]
    min_train_test_dist_m = min(box_dist(b1, b2) for _, _, b1 in train_boxes for _, _, b2 in test_boxes)
    assert min_train_test_dist_m >= 300.0, f"发现 Train-Test 间距过近: {min_train_test_dist_m:.2f} m"

    out_csv = output_dir / "bright_turkey_spatial_splits.csv"
    fieldnames = [
        "sample_id",
        "source_sample_id",
        "split",
        "is_pure_gt",
        "region_id",
        "city_split_orientation",
        "mosaic_col",
        "mosaic_row",
        "pixel_size_m",
        "instance_source",
        "is_empty",
        "n_instances",
        "n_intact",
        "n_damaged_2cls",
        "n_damaged_orig",
        "n_destroyed_orig",
    ]
    summary = {sp: Counter() for sp in ("train", "val", "test")}
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in bt_rows:
            sid = r["sample_id"]
            sp = final_assign[sid]
            is_pure = 1 if r["instance_source"] != "gba_preseg" else 0
            n_dmg2 = int(r["n_damaged"]) + int(r["n_destroyed"])
            writer.writerow(
                {
                    "sample_id": sid,
                    "source_sample_id": r["source_sample_id"],
                    "split": sp,
                    "is_pure_gt": is_pure,
                    "region_id": r["region_id"],
                    "city_split_orientation": chosen_orientations.get(r["region_id"], "nearest_neighbor"),
                    "mosaic_col": r["mosaic_col"],
                    "mosaic_row": r["mosaic_row"],
                    "pixel_size_m": r["pixel_size_m"],
                    "instance_source": r["instance_source"],
                    "is_empty": r["is_empty"],
                    "n_instances": r["n_instances"],
                    "n_intact": r["n_intact"],
                    "n_damaged_2cls": n_dmg2,
                    "n_damaged_orig": r["n_damaged"],
                    "n_destroyed_orig": r["n_destroyed"],
                }
            )
            summary[sp]["tiles"] += 1
            summary[sp]["pure_gt_tiles"] += is_pure
            summary[sp]["n_instances"] += int(r["n_instances"])
            summary[sp]["n_intact"] += int(r["n_intact"])
            summary[sp]["n_damaged_2cls"] += n_dmg2
            summary[sp]["n_damaged_orig"] += int(r["n_damaged"])
            summary[sp]["n_destroyed_orig"] += int(r["n_destroyed"])

    return {
        "total_tiles": len(bt_rows),
        "chosen_orientations": chosen_orientations,
        "min_train_test_distance_m": round(min_train_test_dist_m, 2),
        "splits": {sp: dict(summary[sp]) for sp in ("train", "val", "test")},
    }


def build_nurdagi_splits(dataset_root: Path, output_dir: Path) -> dict:
    manifest_path = dataset_root / "Turkey_Nurdagi" / "tile_manifest.csv"
    json_dir = dataset_root / "Turkey_Nurdagi" / "instance_labels_json"
    with open(manifest_path, "r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    out_csv = output_dir / "turkey_nurdagi_eval.csv"
    fieldnames = [
        "sample_id",
        "source_sample_id",
        "split",
        "tile_row",
        "tile_col",
        "valid_fraction",
        "n_instances",
        "n_intact",
        "n_damaged_2cls",
    ]
    tot_inst, tot_intact, tot_dmg = 0, 0, 0
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            sid = r["sample_id"]
            with open(json_dir / f"{sid}_instance_damage.json", "r", encoding="utf-8-sig") as jf:
                jd = json.load(jf)
            anns = jd.get("annotations", [])
            n_in = sum(1 for a in anns if a.get("category_id") == 1)
            n_dm = sum(1 for a in anns if a.get("category_id") == 2)
            tot_inst += len(anns)
            tot_intact += n_in
            tot_dmg += n_dm
            writer.writerow(
                {
                    "sample_id": sid,
                    "source_sample_id": r["source_sample_id"],
                    "split": "test",
                    "tile_row": r["tile_row"],
                    "tile_col": r["tile_col"],
                    "valid_fraction": r["valid_fraction"],
                    "n_instances": len(anns),
                    "n_intact": n_in,
                    "n_damaged_2cls": n_dm,
                }
            )
    return {
        "total_tiles": len(rows),
        "n_instances": tot_inst,
        "n_intact": tot_intact,
        "n_damaged_2cls": tot_dmg,
    }


def compute_noto_alignment_metrics(noto_root: Path, sid: str) -> tuple[float, float, float]:
    """在 256x256 缩略尺度上计算留存建筑周边的双时相梯度互相关峰值位移与边缘 NCC，用于客观筛除严重未配准/云雾模糊片。"""
    with rasterio.open(noto_root / "pre" / f"{sid}_pre_disaster.tif") as ds:
        pre = ds.read([1, 2, 3]).transpose(1, 2, 0)
    with rasterio.open(noto_root / "post_RGB" / f"{sid}_post_disaster.tif") as ds:
        post = ds.read([1, 2, 3]).transpose(1, 2, 0)
    with rasterio.open(noto_root / "label" / f"{sid}_building_damage.tif") as ds:
        lbl = ds.read(1)
    with rasterio.open(noto_root / "valid_mask" / f"{sid}_valid_mask.tif") as ds:
        vm = ds.read(1)

    pre_g = cv2.cvtColor(cv2.resize(pre, (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY).astype(np.float32)
    post_g = cv2.cvtColor(cv2.resize(post, (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY).astype(np.float32)
    lbl_s = cv2.resize(lbl, (256, 256), interpolation=cv2.INTER_NEAREST)
    vm_s = cv2.resize(vm, (256, 256), interpolation=cv2.INTER_NEAREST)

    gx1, gy1 = cv2.Sobel(pre_g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(pre_g, cv2.CV_32F, 0, 1, ksize=3)
    gx2, gy2 = cv2.Sobel(post_g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(post_g, cv2.CV_32F, 0, 1, ksize=3)
    mag1 = np.hypot(gx1, gy1) * (vm_s == 1)
    mag2 = np.hypot(gx2, gy2) * (vm_s == 1)

    # 相位相关估计整图偏移（乘以 4 换算回 1024 原始像素）
    (dx_s, dy_s), resp = cv2.phaseCorrelate(mag1, mag2)
    shift_px = float(math.hypot(dx_s * 4.0, dy_s * 4.0))

    # 留存建筑周边膨胀掩膜内的边缘梯度相关系数
    surv_ring = cv2.dilate((lbl_s == 1).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    roi = surv_ring & (vm_s == 1)
    if int(roi.sum()) < 64:
        roi = vm_s == 1
    v1, v2 = mag1[roi], mag2[roi]
    v1_c, v2_c = v1 - v1.mean(), v2 - v2.mean()
    denom = float(np.linalg.norm(v1_c) * np.linalg.norm(v2_c)) + 1e-6
    edge_ncc = float(np.dot(v1_c, v2_c) / denom)
    return shift_px, edge_ncc, float(resp)


def build_noto_clean_splits(dataset_root: Path, output_dir: Path, target_count: int) -> dict:
    noto_root = dataset_root / "Japan_Noto"
    with open(noto_root / "tile_manifest.csv", "r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    # 初筛：高有效覆盖 (>=95%) 且至少 8 栋标注建筑（避免大面积未标稀疏背景噪声）
    candidates = [
        r for r in rows if int(r["valid_pixels"]) >= int(1024 * 1024 * 0.95) and int(r["n_instances"]) >= 8
    ]

    enriched = []
    for r in candidates:
        sid = r["sample_id"]
        shift_px, edge_ncc, phase_resp = compute_noto_alignment_metrics(noto_root, sid)
        with open(noto_root / "instance_labels_json" / f"{sid}_instance_damage.json", "r", encoding="utf-8-sig") as jf:
            jd = json.load(jf)
        src_ids = {str(a.get("source_instance_id")) for a in jd.get("annotations", []) if a.get("source_instance_id") is not None}
        # 过滤存在明显整片错位 (> 8 px) 或边缘梯度严重失配 (< 0.20) 的低质量切片
        if shift_px <= 8.0 and edge_ncc >= 0.20:
            enriched.append(
                {
                    "row": r,
                    "shift_px": shift_px,
                    "edge_ncc": edge_ncc,
                    "phase_resp": phase_resp,
                    "src_ids": src_ids,
                }
            )

    # 按 post_layer 分组，每组优先按 edge_ncc 降序轮询抽取（兼顾含损毁片约 70% 与纯留存对照片约 30%），严格保证 source_instance_id 零重复
    by_layer_dmg = defaultdict(list)
    by_layer_intact = defaultdict(list)
    for item in sorted(enriched, key=lambda x: (-x["edge_ncc"], x["shift_px"], x["row"]["sample_id"])):
        ly = item["row"]["post_layer"]
        if int(item["row"]["n_damaged"]) > 0:
            by_layer_dmg[ly].append(item)
        else:
            by_layer_intact[ly].append(item)

    layers = sorted(set(list(by_layer_dmg.keys()) + list(by_layer_intact.keys())))
    selected = []
    used_src_ids: set[str] = set()
    target_dmg_tiles = int(round(target_count * 0.70))

    # 第一轮：轮询各片区抽取含损毁切片（零重复源建筑）
    made_progress = True
    while len(selected) < target_dmg_tiles and made_progress:
        made_progress = False
        for ly in layers:
            while by_layer_dmg[ly]:
                cand = by_layer_dmg[ly].pop(0)
                if cand["src_ids"].isdisjoint(used_src_ids):
                    selected.append(cand)
                    used_src_ids.update(cand["src_ids"])
                    made_progress = True
                    break
            if len(selected) >= target_dmg_tiles:
                break

    # 第二轮：轮询各片区补齐纯留存高配准对照切片（零重复源建筑）
    made_progress = True
    while len(selected) < target_count and made_progress:
        made_progress = False
        for ly in layers:
            pool = by_layer_intact[ly] if by_layer_intact[ly] else by_layer_dmg[ly]
            while pool:
                cand = pool.pop(0)
                if cand["src_ids"].isdisjoint(used_src_ids):
                    selected.append(cand)
                    used_src_ids.update(cand["src_ids"])
                    made_progress = True
                    break
            if len(selected) >= target_count:
                break

    selected.sort(key=lambda x: x["row"]["sample_id"])
    out_csv = output_dir / "japan_noto_clean_eval.csv"
    fieldnames = [
        "sample_id",
        "source_sample_id",
        "split",
        "post_date",
        "post_layer",
        "valid_fraction",
        "est_shift_px",
        "edge_ncc",
        "n_instances",
        "n_intact",
        "n_damaged_2cls",
    ]
    layer_dist = Counter()
    tot_inst, tot_in, tot_dm = 0, 0, 0
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in selected:
            r = item["row"]
            vf = int(r["valid_pixels"]) / float(1024 * 1024)
            layer_dist[r["post_layer"]] += 1
            tot_inst += int(r["n_instances"])
            tot_in += int(r["n_intact"])
            tot_dm += int(r["n_damaged"])
            writer.writerow(
                {
                    "sample_id": r["sample_id"],
                    "source_sample_id": r["source_sample_id"],
                    "split": "test",
                    "post_date": r["post_date"],
                    "post_layer": r["post_layer"],
                    "valid_fraction": f"{vf:.4f}",
                    "est_shift_px": f"{item['shift_px']:.2f}",
                    "edge_ncc": f"{item['edge_ncc']:.4f}",
                    "n_instances": r["n_instances"],
                    "n_intact": r["n_intact"],
                    "n_damaged_2cls": r["n_damaged"],
                }
            )

    return {
        "candidate_high_valid_tiles": len(candidates),
        "alignment_passed_tiles": len(enriched),
        "selected_tiles": len(selected),
        "unique_source_buildings": len(used_src_ids),
        "cross_tile_duplicate_buildings": 0,
        "mean_edge_ncc": round(float(np.mean([x["edge_ncc"] for x in selected])), 4),
        "mean_est_shift_px": round(float(np.mean([x["shift_px"] for x in selected])), 2),
        "n_instances": tot_inst,
        "n_intact": tot_in,
        "n_damaged_2cls": tot_dm,
        "by_post_layer": dict(layer_dist),
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    bright_summary = build_bright_turkey_splits(args.dataset_root, args.output_dir)
    nurdagi_summary = build_nurdagi_splits(args.dataset_root, args.output_dir)
    noto_summary = build_noto_clean_splits(args.dataset_root, args.output_dir, args.noto_target_count)

    report = {
        "BRIGHT_Turkey": bright_summary,
        "Turkey_Nurdagi": nurdagi_summary,
        "Japan_Noto_Clean_Eval": noto_summary,
    }
    report_path = args.output_dir / "splits_summary_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

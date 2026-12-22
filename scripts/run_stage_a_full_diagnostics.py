#!/usr/bin/env python3
"""阶段 A 极速版全量诊断脚本（匹配只算一次 + 向量化投票，4090D 全跑 8 模型 + 两项反事实仅需 ~3 分钟）。"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.optimize
from sklearn.metrics import average_precision_score, roc_auc_score
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.unified_bda_dataset import UnifiedBDADataset
from src.metrics.four_tier_evaluator import FourTierBDAEvaluator, compute_pairwise_iou_sparse
from src.models.prism_bda import MambaBDABaseline, PRISMBDAModel

NOTO_CLOUD_19 = {
    "noto_00000253", "noto_00000278", "noto_00000477", "noto_00000488", "noto_00000592",
    "noto_00000616", "noto_00000641", "noto_00000712", "noto_00000992", "noto_00001008",
    "noto_00001012", "noto_00001024", "noto_00001048", "noto_00001101", "noto_00001129",
    "noto_00001228", "noto_00001233", "noto_00001236", "noto_00001245",
}


def build_v1_model(tag: str, ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    if tag == "MambaBDA_Tiny":
        m = MambaBDABaseline(num_damage_classes=2, vmamba_ckpt_path=None)
    elif tag == "PRISM_Swin":
        m = PRISMBDAModel(backbone_name="swin_tiny", pretrained=False)
    elif tag == "PRISM_ConvNeXtV2":
        m = PRISMBDAModel(backbone_name="convnextv2_tiny", pretrained=False)
    elif tag == "Abl_wo_Watershed":
        m = PRISMBDAModel(backbone_name="vmamba_tiny", pretrained=False, use_watershed=False)
    elif tag == "Abl_wo_Parallax":
        m = PRISMBDAModel(backbone_name="vmamba_tiny", pretrained=False, use_parallax=False)
    elif tag == "Abl_wo_ExtRing":
        m = PRISMBDAModel(backbone_name="vmamba_tiny", pretrained=False, use_exterior_ring=False)
    else:
        m = PRISMBDAModel(backbone_name="vmamba_tiny", pretrained=False)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m.load_state_dict(ck["model"])
    return m.to(device).eval()


def fast_match_tile(pred_inst: np.ndarray, gt_inst: np.ndarray, valid_mask: np.ndarray, crowd_mask: np.ndarray) -> dict[str, Any]:
    """与 FourTierBDAEvaluator 100% 一致的单次匈牙利实例匹配（独立于分类阈值）。"""
    pm = np.where(valid_mask == 1, pred_inst, 0)
    gm = np.where(valid_mask == 1, gt_inst, 0)
    num_p = int(pm.max())
    num_g = int(gm.max())

    # 标记落在 crowd_mask 的预测忽略实例
    p_areas = np.bincount(pm.ravel(), minlength=num_p + 1)
    p_crowd = np.bincount(pm[crowd_mask == 1].ravel(), minlength=num_p + 1) if np.any(crowd_mask == 1) else np.zeros(num_p + 1, dtype=np.int64)
    p_valid = (p_areas[1:] > 0) & ((p_crowd[1:] / np.maximum(1, p_areas[1:])) < 0.5)
    g_areas = np.bincount(gm.ravel(), minlength=num_g + 1)
    g_valid = g_areas[1:] > 0

    matched_pairs: list[tuple[int, int, float]] = []
    matched_p_set: set[int] = set()
    matched_g_set: set[int] = set()
    if num_p > 0 and num_g > 0:
        iou_mat = compute_pairwise_iou_sparse(pm, gm, num_p, num_g)
        r_ind, c_ind = scipy.optimize.linear_sum_assignment(-iou_mat)
        for pi, gi in zip(r_ind.tolist(), c_ind.tolist()):
            if p_valid[pi] and g_valid[gi] and iou_mat[pi, gi] >= 0.50:
                matched_pairs.append((pi, gi, float(iou_mat[pi, gi])))
                matched_p_set.add(pi)
                matched_g_set.add(gi)

    unmatched_p = [pi for pi in range(num_p) if p_valid[pi] and pi not in matched_p_set]
    unmatched_g = [gi for gi in range(num_g) if g_valid[gi] and gi not in matched_g_set]
    return {
        "matched_pairs": matched_pairs,
        "unmatched_p": unmatched_p,
        "unmatched_g": unmatched_g,
        "tp_loc": len(matched_pairs),
        "fp_loc": len(unmatched_p),
        "fn_loc": len(unmatched_g),
        "iou_sum": sum(x[2] for x in matched_pairs),
    }


def fast_eval_threshold(cached: list[dict[str, Any]], thr: float, exclude_sids: set[str] | None = None) -> dict[str, Any]:
    """基于已缓存的匈牙利匹配，在 0.001 秒内精确计算任意阈值下的全部四层实例指标 + AUC！"""
    tp_loc = fp_loc = fn_loc = 0
    iou_sum = 0.0
    tp_c = [0, 0]
    fp_c = [0, 0]
    fn_c = [0, 0]
    m_tp_d = m_fp_d = m_fn_d = 0
    y_o, p_o = [], []

    for row in cached:
        if exclude_sids and row["sample_id"] in exclude_sids:
            continue
        mt = row["match"]
        tp_loc += mt["tp_loc"]
        fp_loc += mt["fp_loc"]
        fn_loc += mt["fn_loc"]
        iou_sum += mt["iou_sum"]

        p_probs = row["pred_inst_dmg_probs"]
        o_probs = row["oracle_pred_dmg_probs"]
        gt_cls = row["gt_inst_classes"]  # 1=intact, 2=damaged

        for pi, gi, _ in mt["matched_pairs"]:
            pc = 1 if p_probs[pi] >= thr else 0
            gc = 1 if gt_cls[gi] == 2 else 0
            if pc == gc:
                tp_c[gc] += 1
            else:
                fp_c[pc] += 1
                fn_c[gc] += 1
            if gc == 1 and pc == 1:
                m_tp_d += 1
            elif gc == 0 and pc == 1:
                m_fp_d += 1
            elif gc == 1 and pc == 0:
                m_fn_d += 1

        for pi in mt["unmatched_p"]:
            pc = 1 if p_probs[pi] >= thr else 0
            fp_c[pc] += 1
        for gi in mt["unmatched_g"]:
            gc = 1 if gt_cls[gi] == 2 else 0
            fn_c[gc] += 1

        if len(gt_cls) == len(o_probs) and len(gt_cls) > 0:
            y_o.extend((gt_cls == 2).astype(int).tolist())
            p_o.extend(o_probs)

    loc_f1 = (2 * tp_loc / max(1, 2 * tp_loc + fp_loc + fn_loc)) * 100.0
    sq = (iou_sum / max(1, tp_loc)) * 100.0
    pq = loc_f1 * sq / 100.0
    f1_0 = (2 * tp_c[0] / max(1, 2 * tp_c[0] + fp_c[0] + fn_c[0])) * 100.0
    f1_1 = (2 * tp_c[1] / max(1, 2 * tp_c[1] + fp_c[1] + fn_c[1])) * 100.0
    prec_1 = (tp_c[1] / max(1, tp_c[1] + fp_c[1])) * 100.0
    rec_1 = (tp_c[1] / max(1, tp_c[1] + fn_c[1])) * 100.0
    harm_f1 = (2 * f1_0 * f1_1 / (f1_0 + f1_1)) if (f1_0 + f1_1) > 0 else 0.0
    inst_xv2 = 0.3 * loc_f1 + 0.7 * harm_f1
    l3_dmg_f1 = (2 * m_tp_d / max(1, 2 * m_tp_d + m_fp_d + m_fn_d)) * 100.0

    y_arr = np.asarray(y_o, dtype=np.int64)
    p_arr = np.asarray(p_o, dtype=np.float32)
    auc = float(roc_auc_score(y_arr, p_arr)) * 100.0 if (y_arr.sum() > 0 and (y_arr == 0).sum() > 0) else 0.0
    ap = float(average_precision_score(y_arr, p_arr)) * 100.0 if y_arr.sum() > 0 else 0.0
    o_pred = (p_arr >= thr).astype(np.int64)
    o_tp = int(((o_pred == 1) & (y_arr == 1)).sum())
    o_fp = int(((o_pred == 1) & (y_arr == 0)).sum())
    o_fn = int(((o_pred == 0) & (y_arr == 1)).sum())
    l2_dmg_f1 = (2 * o_tp / max(1, 2 * o_tp + o_fp + o_fn)) * 100.0

    return {
        "thr": thr,
        "l1_loc_f1": round(loc_f1, 2),
        "l1_pq": round(pq, 2),
        "l2_roc_auc": round(auc, 2),
        "l2_pr_auc": round(ap, 2),
        "l2_dmg_f1": round(l2_dmg_f1, 2),
        "l3_dmg_f1": round(l3_dmg_f1, 2),
        "l4_dmg_prec": round(prec_1, 2),
        "l4_dmg_rec": round(rec_1, 2),
        "l4_dmg_f1": round(f1_1, 2),
        "l4_harm_f1": round(harm_f1, 2),
        "l4_inst_xview2": round(inst_xv2, 2),
    }


@torch.no_grad()
def run_cached_preds(model: torch.nn.Module, ds: UnifiedBDADataset, device: torch.device, save_masks: bool = False) -> list[dict[str, Any]]:
    outs = []
    for i in range(len(ds)):
        item = ds[i]
        pre = item["pre_image"].unsqueeze(0).to(device, non_blocking=True)
        post = item["post_image"].unsqueeze(0).to(device, non_blocking=True)
        gt_inst = item["inst_map"].numpy()
        vm = item["valid_mask"].numpy()
        cm = item["crowd_mask"].numpy()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred = model.predict_tile(pre, post, gt_inst_map=gt_inst, dmg_threshold=0.50)
        mt = fast_match_tile(pred["pred_inst_map"], gt_inst, vm, cm)
        row: dict[str, Any] = {
            "sample_id": item["sample_id"],
            "match": mt,
            "pred_inst_dmg_probs": pred["pred_inst_dmg_probs"],
            "oracle_pred_dmg_probs": pred["oracle_pred_dmg_probs"],
            "gt_inst_classes": item["inst_classes"].numpy(),
        }
        if save_masks:
            row["pred_inst_map"] = pred["pred_inst_map"]
        outs.append(row)
    return outs


def main() -> None:
    device = torch.device("cuda")
    ds_root = REPO_ROOT / "datasets" / "benchmarks"
    splits_dir = REPO_ROOT / "splits"
    out_root = REPO_ROOT / "outputs"

    ds_val = UnifiedBDADataset(ds_root / "BRIGHT_Turkey", splits_dir / "bright_turkey_spatial_splits.csv", split="val")
    ds_bt = UnifiedBDADataset(ds_root / "BRIGHT_Turkey", splits_dir / "bright_turkey_spatial_splits.csv", split="test")
    ds_nd = UnifiedBDADataset(ds_root / "Turkey_Nurdagi", splits_dir / "turkey_nurdagi_eval.csv", split="test")
    ds_nt = UnifiedBDADataset(ds_root / "Japan_Noto", splits_dir / "japan_noto_clean_eval.csv", split="test")

    model_specs = [
        ("MambaBDA_Tiny", out_root / "exp01_vmamba_flagship_vs_mambabda/mambabda_tiny/best_val.pt"),
        ("PRISM_Swin", out_root / "exp02_cross_backbone_and_ablations/prism_swin_tiny/best_val.pt"),
        ("PRISM_ConvNeXtV2", out_root / "exp02_cross_backbone_and_ablations/prism_convnextv2_tiny/best_val.pt"),
        ("PRISM_VMamba_IN", out_root / "exp01_vmamba_flagship_vs_mambabda/prism_vmamba_tiny/best_val.pt"),
        ("PRISM_VMamba_xBD", out_root / "exp03_xbd_pretraining/prism_vmamba_tiny_xbdpre/best_val.pt"),
        ("Abl_wo_Watershed", out_root / "exp02_cross_backbone_and_ablations/ablation_wo_watershed/best_val.pt"),
        ("Abl_wo_Parallax", out_root / "exp02_cross_backbone_and_ablations/ablation_wo_parallax/best_val.pt"),
        ("Abl_wo_ExtRing", out_root / "exp02_cross_backbone_and_ablations/ablation_wo_exterior_ring/best_val.pt"),
    ]

    report: dict[str, Any] = {"all_8_models_valcal_and_auc": {}, "counterfactuals": {}}
    saved_prism_masks: dict[str, list[np.ndarray]] = {}
    saved_prism_matches: dict[str, list[dict[str, Any]]] = {}

    for tag, ckpt in model_specs:
        if not ckpt.exists():
            continue
        t0 = time.time()
        m = build_v1_model(tag, ckpt, device)
        save_m = (tag == "PRISM_VMamba_IN")
        val_c = run_cached_preds(m, ds_val, device)
        best_thr, best_xv2 = 0.50, -1.0
        for thr in [round(x, 2) for x in np.linspace(0.10, 0.80, 15)]:
            res_v = fast_eval_threshold(val_c, thr)
            if res_v["l4_inst_xview2"] > best_xv2:
                best_xv2 = res_v["l4_inst_xview2"]
                best_thr = thr

        bt_c = run_cached_preds(m, ds_bt, device, save_masks=save_m)
        nd_c = run_cached_preds(m, ds_nd, device, save_masks=save_m)
        nt_c = run_cached_preds(m, ds_nt, device, save_masks=save_m)
        if save_m:
            saved_prism_masks["BRIGHT_Turkey_193"] = [r.pop("pred_inst_map") for r in bt_c]
            saved_prism_masks["Turkey_Nurdagi_114"] = [r.pop("pred_inst_map") for r in nd_c]
            saved_prism_masks["Japan_Noto_100"] = [r.pop("pred_inst_map") for r in nt_c]
            saved_prism_matches["BRIGHT_Turkey_193"] = [r["match"] for r in bt_c]
            saved_prism_matches["Turkey_Nurdagi_114"] = [r["match"] for r in nd_c]
            saved_prism_matches["Japan_Noto_100"] = [r["match"] for r in nt_c]

        report["all_8_models_valcal_and_auc"][tag] = {
            "val_best_l4_thr": best_thr,
            "BRIGHT_Turkey_193": {"thr_0.50": fast_eval_threshold(bt_c, 0.50), "val_cal": fast_eval_threshold(bt_c, best_thr)},
            "Turkey_Nurdagi_114": {"thr_0.50": fast_eval_threshold(nd_c, 0.50), "val_cal": fast_eval_threshold(nd_c, best_thr)},
            "Japan_Noto_Raw100": {"thr_0.50": fast_eval_threshold(nt_c, 0.50), "val_cal": fast_eval_threshold(nt_c, best_thr)},
            "Japan_Noto_Clear81": {"thr_0.50": fast_eval_threshold(nt_c, 0.50, NOTO_CLOUD_19), "val_cal": fast_eval_threshold(nt_c, best_thr, NOTO_CLOUD_19)},
        }
        r_bt = report["all_8_models_valcal_and_auc"][tag]["BRIGHT_Turkey_193"]
        r_nd = report["all_8_models_valcal_and_auc"][tag]["Turkey_Nurdagi_114"]
        r_nt = report["all_8_models_valcal_and_auc"][tag]["Japan_Noto_Clear81"]
        print(
            f"[{tag:<17}] ({time.time()-t0:4.1f}s) val_thr={best_thr:.2f} | "
            f"BRIGHT xV2: {r_bt['thr_0.50']['l4_inst_xview2']:.2f}->{r_bt['val_cal']['l4_inst_xview2']:.2f} (AUC {r_bt['thr_0.50']['l2_roc_auc']:.2f}) | "
            f"Nurdagi xV2: {r_nd['thr_0.50']['l4_inst_xview2']:.2f}->{r_nd['val_cal']['l4_inst_xview2']:.2f} | "
            f"Noto81 DmgF1: {r_nt['thr_0.50']['l4_dmg_f1']:.2f}->{r_nt['val_cal']['l4_dmg_f1']:.2f} (AUC {r_nt['thr_0.50']['l2_roc_auc']:.2f})",
            flush=True,
        )
        del m
        torch.cuda.empty_cache()

    # 受控反事实 #1: MambaBDA 像素预测 + PRISM 接触缝分水岭掩膜 (np.bincount 极速投票)
    # 受控反事实 #2: Abl_wo_ExtRing 在完全相同的 PRISM 预测掩膜上分类 (彻底剔除 Layer-3 幸存者偏差)
    datasets_map = [("BRIGHT_Turkey_193", ds_bt), ("Turkey_Nurdagi_114", ds_nd), ("Japan_Noto_100", ds_nt)]
    mb = build_v1_model("MambaBDA_Tiny", out_root / "exp01_vmamba_flagship_vs_mambabda/mambabda_tiny/best_val.pt", device)
    cf1 = {}
    for cname, ds in datasets_map:
        rows = []
        masks = saved_prism_masks[cname]
        matches = saved_prism_matches[cname]
        for i in range(len(ds)):
            item = ds[i]
            pre = item["pre_image"].unsqueeze(0).to(device)
            post = item["post_image"].unsqueeze(0).to(device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = mb.predict_tile(pre, post, gt_inst_map=item["inst_map"].numpy())
            fg_cls = pred["raw_fg_cls_probs"]
            pm = masks[i]
            k_num = int(pm.max())
            if k_num > 0:
                flat = pm.ravel()
                cnt = np.bincount(flat, minlength=k_num + 1)[1:].astype(np.float64)
                s0 = np.bincount(flat, weights=fg_cls[0].ravel(), minlength=k_num + 1)[1:]
                s1 = np.bincount(flat, weights=fg_cls[1].ravel(), minlength=k_num + 1)[1:]
                p_ds = (s1 / np.maximum(1e-8, s0 + s1)).tolist()
            else:
                p_ds = []
            rows.append({
                "sample_id": item["sample_id"],
                "match": matches[i],
                "pred_inst_dmg_probs": p_ds,
                "oracle_pred_dmg_probs": pred["oracle_pred_dmg_probs"],
                "gt_inst_classes": item["inst_classes"].numpy(),
            })
        cf1[cname] = fast_eval_threshold(rows, 0.50)
    report["counterfactuals"]["MambaBDA_Pixels_on_PRISM_Watershed_Masks"] = cf1
    del mb
    torch.cuda.empty_cache()

    er = build_v1_model("Abl_wo_ExtRing", out_root / "exp02_cross_backbone_and_ablations/ablation_wo_exterior_ring/best_val.pt", device)
    cf2 = {}
    for cname, ds in datasets_map:
        rows = []
        masks = saved_prism_masks[cname]
        matches = saved_prism_matches[cname]
        for i in range(len(ds)):
            item = ds[i]
            pre = item["pre_image"].unsqueeze(0).to(device)
            post = item["post_image"].unsqueeze(0).to(device)
            pm = masks[i]
            k_num = int(pm.max())
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                fp, fq = er.encode_bitemporal(pre, post)
                if k_num > 0:
                    lg, _ = er.instance_head.forward_single_tile(fp[0].float(), fq[0].float(), pm)
                    p_ds = torch.softmax(lg.float(), dim=-1)[:, 1].cpu().tolist()
                else:
                    p_ds = []
                gt_m = item["inst_map"].numpy()
                if int(gt_m.max()) > 0:
                    olg, _ = er.instance_head.forward_single_tile(fp[0].float(), fq[0].float(), gt_m)
                    o_ds = torch.softmax(olg.float(), dim=-1)[:, 1].cpu().tolist()
                else:
                    o_ds = []
            rows.append({
                "sample_id": item["sample_id"],
                "match": matches[i],
                "pred_inst_dmg_probs": p_ds,
                "oracle_pred_dmg_probs": o_ds,
                "gt_inst_classes": item["inst_classes"].numpy(),
            })
        cf2[cname] = fast_eval_threshold(rows, 0.50)
    report["counterfactuals"]["Abl_wo_ExtRing_on_Same_PRISM_Masks"] = cf2
    del er

    out_path = out_root / "stage_a_full_diagnostics.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== COUNTERFACTUALS ON EXACT SAME PRISM_VMamba_IN WATERSHED MASKS ===", flush=True)
    for cname in ["BRIGHT_Turkey_193", "Turkey_Nurdagi_114", "Japan_Noto_100"]:
        p_ref = report["all_8_models_valcal_and_auc"]["PRISM_VMamba_IN"][cname if cname != "Japan_Noto_100" else "Japan_Noto_Raw100"]["thr_0.50"]
        c_mb = cf1[cname]
        c_er = cf2[cname]
        print(f"  [{cname}] PRISM_Full: L3_Dmg={p_ref['l3_dmg_f1']} L4_Dmg={p_ref['l4_dmg_f1']} xV2={p_ref['l4_inst_xview2']} | MambaBDA+PRISM_Masks: L3_Dmg={c_mb['l3_dmg_f1']} L4_Dmg={c_mb['l4_dmg_f1']} xV2={c_mb['l4_inst_xview2']} | Abl_wo_ExtRing_SameMasks: L3_Dmg={c_er['l3_dmg_f1']} L4_Dmg={c_er['l4_dmg_f1']} xV2={c_er['l4_inst_xview2']}", flush=True)
    print(f"[ALL DONE] Saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""P0 Zero-Training-Cost Audits on V2 Checkpoints & Dataset Splits (RTX 4090 D, ~2-3 min).

Audits performed:
1. [F-01] Zero-training alpha=0 counterfactual on PRISM-BDA V2 Full (all 3 seeds: 42, 123, 2024)
   - Measures exact L2/L3/L4 impact and per-building probability deltas when zeroing ctx_alpha.
2. [Table 4 V2] Same-mask counterfactuals & Japan_Noto Cloud Sensitivity (Raw-100 vs Clear-81)
   on V2 Full (all 3 seeds), plus MambaBDA pixels voted on V2 Full watershed masks (CF1-V2)
   and V2 Full foreground decoded with plain Connected Components vs Watershed (CF1b-V2).
3. [F-02 / Fig. 5c] True single-factor Logit Adjustment calibration distributions:
   v2_01_imagenet_base (tau=0.0) vs v2_02_imagenet_la05 (tau=0.5, 3 seeds) vs v2_04 (seed 42).
4. [AUD-01/02/10] Exact Table 1 dataset & split count reconciliation from UnifiedBDADataset,
   split CSVs, Clear-81 subset, and xBD_Pre.
5. Key compatibility check between stage0_xbd_loc_vmamba_tiny/best_xbd_loc.pt and MambaBDABaseline.
"""

from __future__ import annotations

import csv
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
from src.data.xbd_pre_dataset import XBDPreLocalizationDataset
from src.metrics.four_tier_evaluator import FourTierBDAEvaluator, compute_pairwise_iou_sparse
from src.models.prism_bda import MambaBDABaseline, PRISMBDAModel
from src.models.watershed_utils import extract_watershed_instances

NOTO_CLOUD_19 = {
    "noto_00000253", "noto_00000278", "noto_00000477", "noto_00000488", "noto_00000592",
    "noto_00000616", "noto_00000641", "noto_00000712", "noto_00000992", "noto_00001008",
    "noto_00001012", "noto_00001024", "noto_00001048", "noto_00001101", "noto_00001129",
    "noto_00001228", "noto_00001233", "noto_00001236", "noto_00001245",
}


def load_v2_model(ckpt_path: Path, device: torch.device, la_tau: float = 0.5) -> PRISMBDAModel:
    m = PRISMBDAModel(
        backbone_name="vmamba_tiny",
        num_damage_classes=2,
        pretrained=False,
        use_watershed=True,
        use_parallax=False,
        use_exterior_ring=True,
        gated_exterior_ring=True,
        la_tau=la_tau,
    )
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m.load_state_dict(ck["model"])
    return m.to(device).eval()


def fast_match_tile(pred_inst: np.ndarray, gt_inst: np.ndarray, valid_mask: np.ndarray, crowd_mask: np.ndarray) -> dict[str, Any]:
    pm = np.where(valid_mask == 1, pred_inst, 0)
    gm = np.where(valid_mask == 1, gt_inst, 0)
    num_p = int(pm.max())
    num_g = int(gm.max())

    ignored_pred = np.zeros(num_p, dtype=bool)
    if num_p > 0 and crowd_mask.any():
        flat_p = pm.ravel()
        p_area = np.bincount(flat_p, minlength=num_p + 1)[1:]
        p_crowd = np.bincount(flat_p, weights=(crowd_mask > 0).astype(np.float64).ravel(), minlength=num_p + 1)[1:]
        ignored_pred = (p_crowd / np.maximum(1.0, p_area)) > 0.50

    matched_pairs: list[tuple[int, int]] = []
    if num_p > 0 and num_g > 0:
        iou_mat = compute_pairwise_iou_sparse(pm, gm, num_p, num_g)
        valid_p_idx = np.nonzero(~ignored_pred)[0]
        if len(valid_p_idx) > 0:
            sub = iou_mat[valid_p_idx]
            r_ind, c_ind = scipy.optimize.linear_sum_assignment(1.0 - sub)
            for r, c in zip(r_ind, c_ind):
                if sub[r, c] >= 0.50:
                    matched_pairs.append((int(valid_p_idx[r]), int(c)))

    gt_present = set(np.unique(gm).tolist()) - {0}
    valid_gt_idx = [g - 1 for g in sorted(gt_present)]
    return {
        "num_p": num_p,
        "num_g": len(valid_gt_idx),
        "valid_gt_idx": valid_gt_idx,
        "ignored_pred": ignored_pred,
        "matched_pairs": matched_pairs,
    }


def eval_rows(rows: list[dict[str, Any]], thr: float = 0.50, exclude_ids: set[str] | None = None) -> dict[str, Any]:
    tp_loc = fp_loc = fn_loc = 0
    l2_gt, l2_pr, l2_prob = [], [], []
    l3_gt, l3_pr = [], []
    e2e_tp = {1: 0, 2: 0}
    e2e_fp = {1: 0, 2: 0}
    e2e_fn = {1: 0, 2: 0}

    for r in rows:
        if exclude_ids and r["sample_id"] in exclude_ids:
            continue
        m = r["match"]
        gt_cls = r["gt_inst_classes"]
        pred_probs = r["pred_inst_dmg_probs"]
        ora_probs = r["oracle_pred_dmg_probs"]
        pred_cls = [2 if p >= thr else 1 for p in pred_probs]
        ora_cls = [2 if p >= thr else 1 for p in ora_probs]

        pairs = m["matched_pairs"]
        mp_set = {p for p, _ in pairs}
        mg_set = {g for _, g in pairs}

        tp_loc += len(pairs)
        fp_loc += int((~m["ignored_pred"]).sum()) - len(pairs)
        fn_loc += m["num_g"] - len(pairs)

        for g in m["valid_gt_idx"]:
            l2_gt.append(int(gt_cls[g]))
            l2_pr.append(int(ora_cls[g]))
            l2_prob.append(float(ora_probs[g]))

        for p_i, g_i in pairs:
            gc = int(gt_cls[g_i])
            pc = int(pred_cls[p_i])
            l3_gt.append(gc)
            l3_pr.append(pc)
            if pc == gc:
                e2e_tp[gc] += 1
            else:
                e2e_fp[pc] += 1
                e2e_fn[gc] += 1

        for p_i in range(m["num_p"]):
            if m["ignored_pred"][p_i] or p_i in mp_set:
                continue
            e2e_fp[int(pred_cls[p_i])] += 1

        for g_i in m["valid_gt_idx"]:
            if g_i in mg_set:
                continue
            e2e_fn[int(gt_cls[g_i])] += 1

    def f1(tp: int, fp: int, fn: int) -> float:
        return (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0

    def pr_rc(tp: int, fp: int, fn: int) -> tuple[float, float]:
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        return p, r

    loc_f1 = f1(tp_loc, fp_loc, fn_loc)
    l2_tp = sum(1 for g, p in zip(l2_gt, l2_pr) if g == 2 and p == 2)
    l2_fp = sum(1 for g, p in zip(l2_gt, l2_pr) if g == 1 and p == 2)
    l2_fn = sum(1 for g, p in zip(l2_gt, l2_pr) if g == 2 and p == 1)
    l2_f1 = f1(l2_tp, l2_fp, l2_fn)

    l3_tp = sum(1 for g, p in zip(l3_gt, l3_pr) if g == 2 and p == 2)
    l3_fp = sum(1 for g, p in zip(l3_gt, l3_pr) if g == 1 and p == 2)
    l3_fn = sum(1 for g, p in zip(l3_gt, l3_pr) if g == 2 and p == 1)
    l3_f1 = f1(l3_tp, l3_fp, l3_fn)

    f1_1 = f1(e2e_tp[1], e2e_fp[1], e2e_fn[1])
    f1_2 = f1(e2e_tp[2], e2e_fp[2], e2e_fn[2])
    harm = (2.0 / ((1.0 / max(1e-8, f1_1)) + (1.0 / max(1e-8, f1_2)))) if (f1_1 > 0 and f1_2 > 0) else 0.0
    inst_xv2 = 0.30 * loc_f1 + 0.70 * harm

    y_bin = [1 if g == 2 else 0 for g in l2_gt]
    roc_auc = float(roc_auc_score(y_bin, l2_prob)) if (sum(y_bin) > 0 and sum(y_bin) < len(y_bin)) else 0.0
    pr_auc = float(average_precision_score(y_bin, l2_prob)) if sum(y_bin) > 0 else 0.0
    dmg_p, dmg_r = pr_rc(e2e_tp[2], e2e_fp[2], e2e_fn[2])

    return {
        "n_gt_buildings": len(l2_gt),
        "n_gt_damaged": int(sum(y_bin)),
        "loc_f1": round(loc_f1 * 100.0, 2),
        "l2_dmg_f1": round(l2_f1 * 100.0, 2),
        "l2_roc_auc": round(roc_auc * 100.0, 2),
        "l2_pr_auc": round(pr_auc * 100.0, 2),
        "l3_dmg_f1": round(l3_f1 * 100.0, 2),
        "e2e_dmg_f1": round(f1_2 * 100.0, 2),
        "e2e_dmg_prec": round(dmg_p * 100.0, 2),
        "e2e_dmg_rec": round(dmg_r * 100.0, 2),
        "e2e_dmg_tp": int(e2e_tp[2]),
        "e2e_dmg_fp": int(e2e_fp[2]),
        "e2e_dmg_fn": int(e2e_fn[2]),
        "e2e_harm_f1": round(harm * 100.0, 2),
        "inst_xview2": round(inst_xv2 * 100.0, 2),
    }


@torch.no_grad()
def run_v2_with_optional_zero_alpha(
    model: PRISMBDAModel,
    ds: UnifiedBDADataset,
    device: torch.device,
    zero_alpha_also: bool = False,
    save_masks: bool = False,
    cc_only_also: bool = False,
) -> dict[str, Any]:
    rows_norm: list[dict[str, Any]] = []
    rows_zero: list[dict[str, Any]] = []
    rows_cc: list[dict[str, Any]] = []
    saved_masks: list[np.ndarray] = []
    saved_matches: list[dict[str, Any]] = []
    ora_prob_deltas_all: list[float] = []
    ora_prob_deltas_dmg: list[float] = []
    ora_prob_deltas_int: list[float] = []

    orig_alpha = model.instance_head.ctx_alpha.detach().clone() if zero_alpha_also else None

    for i in range(len(ds)):
        item = ds[i]
        pre = item["pre_image"].unsqueeze(0).to(device, non_blocking=True)
        post = item["post_image"].unsqueeze(0).to(device, non_blocking=True)
        gt_inst = item["inst_map"].numpy()
        vm = item["valid_mask"].numpy()
        cm = item["crowd_mask"].numpy()
        gt_cls = item["inst_classes"].numpy()

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            f_pre, f_post = model.encode_bitemporal(pre, post)
            fg_logits, bnd_logits = model.watershed_head(f_pre, out_hw=pre.shape[-2:])

        fg_prob = torch.sigmoid(fg_logits.float())[0].cpu().numpy()
        bnd_prob = torch.sigmoid(bnd_logits.float())[0].cpu().numpy()
        pred_inst = extract_watershed_instances(fg_prob, bnd_prob, fg_thr=0.50, seed_thr=0.60, min_area_px=16)
        match = fast_match_tile(pred_inst, gt_inst, vm, cm)

        fp0, fq0 = f_pre[0].float(), f_post[0].float()

        def _classify(inst_map: np.ndarray) -> list[float]:
            if int(inst_map.max()) == 0:
                return []
            lg, _ = model.instance_head.forward_single_tile(fp0, fq0, inst_map)
            return torch.softmax(lg.float(), dim=-1)[:, 1].cpu().tolist()

        p_norm = _classify(pred_inst)
        o_norm = _classify(gt_inst)
        rows_norm.append({
            "sample_id": item["sample_id"],
            "match": match,
            "pred_inst_dmg_probs": p_norm,
            "oracle_pred_dmg_probs": o_norm,
            "gt_inst_classes": gt_cls,
        })
        if save_masks:
            saved_masks.append(pred_inst)
            saved_matches.append(match)

        if cc_only_also:
            pred_cc = extract_watershed_instances(fg_prob, None, fg_thr=0.50, seed_thr=0.60, min_area_px=16)
            match_cc = fast_match_tile(pred_cc, gt_inst, vm, cm)
            p_cc = _classify(pred_cc)
            rows_cc.append({
                "sample_id": item["sample_id"],
                "match": match_cc,
                "pred_inst_dmg_probs": p_cc,
                "oracle_pred_dmg_probs": o_norm,
                "gt_inst_classes": gt_cls,
            })

        if zero_alpha_also and orig_alpha is not None:
            model.instance_head.ctx_alpha.data.zero_()
            p_zero = _classify(pred_inst)
            o_zero = _classify(gt_inst)
            model.instance_head.ctx_alpha.data.copy_(orig_alpha)
            rows_zero.append({
                "sample_id": item["sample_id"],
                "match": match,
                "pred_inst_dmg_probs": p_zero,
                "oracle_pred_dmg_probs": o_zero,
                "gt_inst_classes": gt_cls,
            })
            for g in match["valid_gt_idx"]:
                d = abs(float(o_norm[g]) - float(o_zero[g]))
                ora_prob_deltas_all.append(d)
                if int(gt_cls[g]) == 2:
                    ora_prob_deltas_dmg.append(d)
                else:
                    ora_prob_deltas_int.append(d)

    out: dict[str, Any] = {"rows_norm": rows_norm}
    if zero_alpha_also:
        out["rows_zero"] = rows_zero
        out["prob_deltas"] = {
            "all_mean": round(float(np.mean(ora_prob_deltas_all)) if ora_prob_deltas_all else 0.0, 6),
            "all_max": round(float(np.max(ora_prob_deltas_all)) if ora_prob_deltas_all else 0.0, 6),
            "dmg_mean": round(float(np.mean(ora_prob_deltas_dmg)) if ora_prob_deltas_dmg else 0.0, 6),
            "dmg_max": round(float(np.max(ora_prob_deltas_dmg)) if ora_prob_deltas_dmg else 0.0, 6),
            "intact_mean": round(float(np.mean(ora_prob_deltas_int)) if ora_prob_deltas_int else 0.0, 6),
        }
    if save_masks:
        out["saved_masks"] = saved_masks
        out["saved_matches"] = saved_matches
    if cc_only_also:
        out["rows_cc"] = rows_cc
    return out


def audit_dataset_counts(ds_root: Path, splits_dir: Path, xbd_root: Path) -> dict[str, Any]:
    res: dict[str, Any] = {}
    csv_files = {
        "bright_turkey_spatial_splits": splits_dir / "bright_turkey_spatial_splits.csv",
        "turkey_nurdagi_eval": splits_dir / "turkey_nurdagi_eval.csv",
        "japan_noto_clean_eval": splits_dir / "japan_noto_clean_eval.csv",
    }
    csv_summary: dict[str, Any] = {}
    for name, path in csv_files.items():
        by_split: dict[str, dict[str, int]] = {}
        with open(path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                sp = row.get("split", "test")
                st = by_split.setdefault(sp, {"tiles": 0, "n_buildings_csv": 0, "n_intact_csv": 0, "n_damaged_csv": 0})
                st["tiles"] += 1
                st["n_buildings_csv"] += int(row.get("n_instances", row.get("n_buildings", 0)) or 0)
                st["n_intact_csv"] += int(row.get("n_intact", 0) or 0)
                st["n_damaged_csv"] += int(row.get("n_damaged_2cls", row.get("n_damaged", 0)) or 0)
        csv_summary[name] = by_split
    res["csv_raw_counts"] = csv_summary

    ds_specs = [
        ("BRIGHT_Train", ds_root / "BRIGHT_Turkey", splits_dir / "bright_turkey_spatial_splits.csv", "train", False),
        ("BRIGHT_Val", ds_root / "BRIGHT_Turkey", splits_dir / "bright_turkey_spatial_splits.csv", "val", False),
        ("BRIGHT_Test_All193", ds_root / "BRIGHT_Turkey", splits_dir / "bright_turkey_spatial_splits.csv", "test", False),
        ("BRIGHT_Test_Pure175", ds_root / "BRIGHT_Turkey", splits_dir / "bright_turkey_spatial_splits.csv", "test", True),
        ("Turkey_Nurdagi_114", ds_root / "Turkey_Nurdagi", splits_dir / "turkey_nurdagi_eval.csv", "test", False),
        ("Japan_Noto_Raw100", ds_root / "Japan_Noto", splits_dir / "japan_noto_clean_eval.csv", "test", False),
    ]
    eval_counts: dict[str, Any] = {}
    for tag, ddir, cpath, sp, pure in ds_specs:
        ds = UnifiedBDADataset(ddir, cpath, split=sp, only_pure_gt=pure)
        tot_b = tot_int = tot_dmg = 0
        clr_tiles = clr_b = clr_int = clr_dmg = 0
        for i in range(len(ds)):
            item = ds[i]
            gm = np.where(item["valid_mask"].numpy() == 1, item["inst_map"].numpy(), 0)
            cls_arr = item["inst_classes"].numpy()
            valid_ids = [g - 1 for g in (set(np.unique(gm).tolist()) - {0})]
            b_cnt = len(valid_ids)
            d_cnt = sum(1 for g in valid_ids if int(cls_arr[g]) == 2)
            i_cnt = sum(1 for g in valid_ids if int(cls_arr[g]) == 1)
            tot_b += b_cnt
            tot_int += i_cnt
            tot_dmg += d_cnt
            if tag == "Japan_Noto_Raw100" and item["sample_id"] not in NOTO_CLOUD_19:
                clr_tiles += 1
                clr_b += b_cnt
                clr_int += i_cnt
                clr_dmg += d_cnt
        eval_counts[tag] = {
            "tiles": len(ds),
            "valid_buildings": tot_b,
            "valid_intact": tot_int,
            "valid_damaged": tot_dmg,
            "damage_ratio_pct": round(100.0 * tot_dmg / max(1, tot_b), 2),
        }
        if tag == "Japan_Noto_Raw100":
            eval_counts["Japan_Noto_Clear81"] = {
                "tiles": clr_tiles,
                "valid_buildings": clr_b,
                "valid_intact": clr_int,
                "valid_damaged": clr_dmg,
                "damage_ratio_pct": round(100.0 * clr_dmg / max(1, clr_b), 2),
            }
    res["valid_eval_counts"] = eval_counts

    if xbd_root.exists():
        xbd_tr = XBDPreLocalizationDataset(xbd_root, splits=("train", "tier3"), augment=False)
        xbd_va = XBDPreLocalizationDataset(xbd_root, splits=("hold",), augment=False)
        res["xbd_pre_counts"] = {
            "train_plus_tier3_tiles": len(xbd_tr),
            "hold_val_tiles": len(xbd_va),
        }
    return res


def check_mambabda_stage0_compat(stage0_ckpt: Path) -> dict[str, Any]:
    ck = torch.load(stage0_ckpt, map_location="cpu", weights_only=False)
    sd = ck["model"]
    mb = MambaBDABaseline(num_damage_classes=2, vmamba_ckpt_path=None)
    enc_sd = mb.model.encoder.state_dict()
    mapped = {}
    for k, v in sd.items():
        if k.startswith("backbone.net."):
            sub_k = k[len("backbone.net."):]
            if sub_k in enc_sd and enc_sd[sub_k].shape == v.shape:
                mapped[sub_k] = v
    missing = [k for k in enc_sd.keys() if k not in mapped]
    return {
        "encoder_total_keys": len(enc_sd),
        "matched_from_stage0": len(mapped),
        "missing_in_encoder": missing[:20],
        "missing_count": len(missing),
    }


def main() -> None:
    t_start = time.time()
    device = torch.device("cuda")
    ds_root = REPO_ROOT / "datasets" / "benchmarks"
    splits_dir = REPO_ROOT / "splits"
    out_root = REPO_ROOT / "outputs"
    xbd_root = REPO_ROOT / "datasets" / "xBD_Pre"
    save_dir = out_root / "exp06_p0_revision_audits"
    save_dir.mkdir(parents=True, exist_ok=True)

    print("[Step 0] Checking MambaBDA <-> Stage-0 xBD-Pre encoder compatibility...", flush=True)
    stage0_ckpt = out_root / "exp03_xbd_pretraining/stage0_xbd_loc_vmamba_tiny/best_xbd_loc.pt"
    mb_compat = check_mambabda_stage0_compat(stage0_ckpt)
    print(json.dumps(mb_compat, indent=2), flush=True)

    print("[Step 1] Auditing exact dataset & split counts (Table 1 reconciliation)...", flush=True)
    ds_audit = audit_dataset_counts(ds_root, splits_dir, xbd_root)
    print(json.dumps(ds_audit["valid_eval_counts"], indent=2), flush=True)

    ds_bt = UnifiedBDADataset(ds_root / "BRIGHT_Turkey", splits_dir / "bright_turkey_spatial_splits.csv", split="test")
    ds_nd = UnifiedBDADataset(ds_root / "Turkey_Nurdagi", splits_dir / "turkey_nurdagi_eval.csv", split="test")
    ds_nt = UnifiedBDADataset(ds_root / "Japan_Noto", splits_dir / "japan_noto_clean_eval.csv", split="test")
    cohorts = [("BRIGHT_Turkey_193", ds_bt), ("Turkey_Nurdagi_114", ds_nd), ("Japan_Noto_100", ds_nt)]

    v2_04_specs = [
        ("seed42", out_root / "exp04_prism_v2_orthogonal/v2_04_xbdpre_la05_replay035/best_val.pt"),
        ("seed123", out_root / "exp05_stage_c_final_baselines_and_seeds/v2_04_xbdpre_la05_replay035_seed123/best_val.pt"),
        ("seed2024", out_root / "exp05_stage_c_final_baselines_and_seeds/v2_04_xbdpre_la05_replay035_seed2024/best_val.pt"),
    ]

    print("[Step 2] Running [F-01] alpha=0 counterfactual + [Table 4] V2 CF1b & Noto Cloud on v2_04 (3 seeds)...", flush=True)
    alpha_audit: dict[str, Any] = {}
    cloud_audit_v2: dict[str, Any] = {}
    cf1b_ws_vs_cc_v2: dict[str, Any] = {}
    v2_s42_masks: dict[str, list[np.ndarray]] = {}
    v2_s42_matches: dict[str, list[dict[str, Any]]] = {}
    cal_export: dict[str, Any] = {}

    for seed_tag, ckpt in v2_04_specs:
        m = load_v2_model(ckpt, device, la_tau=0.5)
        a_vec = m.instance_head.ctx_alpha.detach().float().cpu().numpy()
        alpha_stats = {
            "abs_mean": round(float(np.abs(a_vec).mean()), 6),
            "abs_max": round(float(np.abs(a_vec).max()), 6),
            "mean": round(float(a_vec.mean()), 6),
            "std": round(float(a_vec.std()), 6),
            "frac_gt_0p01": round(float((np.abs(a_vec) > 0.01).mean()), 4),
        }
        seed_res: dict[str, Any] = {"ctx_alpha_stats": alpha_stats, "cohorts": {}}
        for cname, ds in cohorts:
            r = run_v2_with_optional_zero_alpha(
                m, ds, device,
                zero_alpha_also=True,
                save_masks=(seed_tag == "seed42"),
                cc_only_also=(seed_tag == "seed42"),
            )
            e_norm = eval_rows(r["rows_norm"], 0.50)
            e_zero = eval_rows(r["rows_zero"], 0.50)
            seed_res["cohorts"][cname] = {
                "normal": e_norm,
                "alpha_zero": e_zero,
                "delta_normal_minus_zero": {
                    "l2_dmg_f1": round(e_norm["l2_dmg_f1"] - e_zero["l2_dmg_f1"], 2),
                    "l2_roc_auc": round(e_norm["l2_roc_auc"] - e_zero["l2_roc_auc"], 2),
                    "e2e_dmg_f1": round(e_norm["e2e_dmg_f1"] - e_zero["e2e_dmg_f1"], 2),
                    "inst_xview2": round(e_norm["inst_xview2"] - e_zero["inst_xview2"], 2),
                },
                "prob_deltas": r["prob_deltas"],
            }
            if cname == "Japan_Noto_100":
                cloud_audit_v2[seed_tag] = {
                    "Raw100": e_norm,
                    "Clear81": eval_rows(r["rows_norm"], 0.50, exclude_ids=NOTO_CLOUD_19),
                }
            if seed_tag == "seed42":
                v2_s42_masks[cname] = r["saved_masks"]
                v2_s42_matches[cname] = r["saved_matches"]
                cf1b_ws_vs_cc_v2[cname] = {
                    "v2_04_watershed": e_norm,
                    "v2_04_cc_same_fg": eval_rows(r["rows_cc"], 0.50),
                }
                # Save calibration distribution for v2_04 seed42
                probs_all, y_all = [], []
                for row in r["rows_norm"]:
                    for g in row["match"]["valid_gt_idx"]:
                        probs_all.append(round(float(row["oracle_pred_dmg_probs"][g]), 5))
                        y_all.append(1 if int(row["gt_inst_classes"][g]) == 2 else 0)
                cal_export.setdefault("v2_04_seed42", {})[cname] = {"probs": probs_all, "y": y_all}

        alpha_audit[seed_tag] = seed_res
        print(f"  [v2_04 {seed_tag}] alpha abs_mean={alpha_stats['abs_mean']:.5f} | BRIGHT delta_xV2={seed_res['cohorts']['BRIGHT_Turkey_193']['delta_normal_minus_zero']['inst_xview2']:+.2f} | Nurdagi delta_xV2={seed_res['cohorts']['Turkey_Nurdagi_114']['delta_normal_minus_zero']['inst_xview2']:+.2f} | Noto delta_xV2={seed_res['cohorts']['Japan_Noto_100']['delta_normal_minus_zero']['inst_xview2']:+.2f}", flush=True)
        del m
        torch.cuda.empty_cache()

    print("[Step 3] Running [Table 4] CF1-V2 (MambaBDA dense pixels voted on V2 Full seed42 masks)...", flush=True)
    mb = MambaBDABaseline(num_damage_classes=2, vmamba_ckpt_path=None)
    mb_ck = torch.load(out_root / "exp01_vmamba_flagship_vs_mambabda/mambabda_tiny/best_val.pt", map_location="cpu", weights_only=False)
    mb.load_state_dict(mb_ck["model"])
    mb = mb.to(device).eval()
    cf1_mb_on_v2: dict[str, Any] = {}
    for cname, ds in cohorts:
        rows = []
        masks = v2_s42_masks[cname]
        matches = v2_s42_matches[cname]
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
        cf1_mb_on_v2[cname] = eval_rows(rows, 0.50)
    del mb
    torch.cuda.empty_cache()

    print("[Step 4] Exporting TRUE single-factor LA calibration distributions (v2_01 vs v2_02 3 seeds)...", flush=True)
    la_specs = [
        ("v2_01_imagenet_base_seed42", 0.0, out_root / "exp04_prism_v2_orthogonal/v2_01_imagenet_base/best_val.pt"),
        ("v2_02_imagenet_la05_seed42", 0.5, out_root / "exp04_prism_v2_orthogonal/v2_02_imagenet_la05/best_val.pt"),
        ("v2_02_imagenet_la05_seed123", 0.5, out_root / "exp05_stage_c_final_baselines_and_seeds/v2_02_imagenet_la05_seed123/best_val.pt"),
        ("v2_02_imagenet_la05_seed2024", 0.5, out_root / "exp05_stage_c_final_baselines_and_seeds/v2_02_imagenet_la05_seed2024/best_val.pt"),
    ]
    la_summary: dict[str, Any] = {}
    for tag, tau, ckpt in la_specs:
        m = load_v2_model(ckpt, device, la_tau=tau)
        la_summary[tag] = {}
        for cname, ds in cohorts:
            r = run_v2_with_optional_zero_alpha(m, ds, device, zero_alpha_also=False)
            la_summary[tag][cname] = eval_rows(r["rows_norm"], 0.50)
            probs_all, y_all = [], []
            for row in r["rows_norm"]:
                for g in row["match"]["valid_gt_idx"]:
                    probs_all.append(round(float(row["oracle_pred_dmg_probs"][g]), 5))
                    y_all.append(1 if int(row["gt_inst_classes"][g]) == 2 else 0)
            cal_export.setdefault(tag, {})[cname] = {"probs": probs_all, "y": y_all}
        del m
        torch.cuda.empty_cache()

    summary_out = {
        "elapsed_sec": round(time.time() - t_start, 1),
        "mambabda_stage0_compat": mb_compat,
        "table1_dataset_audit": ds_audit,
        "f01_v2_04_alpha_zero_counterfactual": alpha_audit,
        "table4_v2_noto_cloud_3seeds": cloud_audit_v2,
        "table4_v2_cf1_mambabda_on_v2_masks": cf1_mb_on_v2,
        "table4_v2_cf1b_watershed_vs_cc_same_fg": cf1b_ws_vs_cc_v2,
        "f02_single_factor_la_eval_summary": la_summary,
    }
    (save_dir / "p0_zero_train_audits.json").write_text(json.dumps(summary_out, indent=2, ensure_ascii=False), encoding="utf-8")
    (save_dir / "v2_single_factor_la_calibration.json").write_text(json.dumps(cal_export, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE in {time.time() - t_start:.1f}s] Saved to {save_dir}", flush=True)


if __name__ == "__main__":
    main()

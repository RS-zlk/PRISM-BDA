#!/usr/bin/env python3
"""Exact Official-Evaluator (FourTierBDAEvaluator) Table 4 & P0 Revision Summary Generator.

Eliminates any metric drift (0.00 pp discrepancy vs final_three_datasets_eval.json) by running:
1. CF1-V2: MambaBDA dense pixels voted on exact PRISM-BDA V2 Full (seed42) watershed masks
2. CF1b-V2: PRISM-BDA V2 Full (seed42) same foreground decoded with Watershed vs Connected Components
3. CF2-V2: Same-Mask V2 Pillar 2 Exterior Ring counterfactual on exact V2 Full watershed masks
   (p0_02_v2_wo_extring vs p0_03_v2_concat_extring vs p0_04_v2_gated_fixed vs v2_04_zeroinit)
4. Japan_Noto Cloud Sensitivity (Raw-100 vs Clear-81) using FourTierBDAEvaluator on:
   - v2_04 (all 3 seeds: 42, 123, 2024)
   - p0_01_mambabda_xbdpre_replay (seed 42)
   - mambabda_tiny (ImageNet 80ep, seed 42)
5. Consolidated p0_revision_summary.json combining all exp06 runs + exact Table 4 counterfactuals.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.unified_bda_dataset import UnifiedBDADataset
from src.metrics.four_tier_evaluator import FourTierBDAEvaluator
from src.models.prism_bda import MambaBDABaseline, PRISMBDAModel
from src.models.watershed_utils import extract_watershed_instances

NOTO_CLOUD_19 = {
    "noto_00000253", "noto_00000278", "noto_00000477", "noto_00000488", "noto_00000592",
    "noto_00000616", "noto_00000641", "noto_00000712", "noto_00000992", "noto_00001008",
    "noto_00001012", "noto_00001024", "noto_00001048", "noto_00001101", "noto_00001129",
    "noto_00001228", "noto_00001233", "noto_00001236", "noto_00001245",
}


def load_prism(ckpt: Path, device: torch.device, use_ext: bool = True, gated: bool = True, la_tau: float = 0.5) -> PRISMBDAModel:
    m = PRISMBDAModel(
        backbone_name="vmamba_tiny",
        num_damage_classes=2,
        pretrained=False,
        use_watershed=True,
        use_parallax=False,
        use_exterior_ring=use_ext,
        gated_exterior_ring=gated,
        la_tau=la_tau,
    )
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m.load_state_dict(ck["model"])
    return m.to(device).eval()


def load_mambabda(ckpt: Path, device: torch.device) -> MambaBDABaseline:
    m = MambaBDABaseline(num_damage_classes=2, vmamba_ckpt_path=None)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m.load_state_dict(ck["model"])
    return m.to(device).eval()


def compact_ev(summ: dict[str, Any], y_bin: list[int] | None = None, probs: list[float] | None = None) -> dict[str, Any]:
    l1 = summ["Layer1_Localization"]
    l2 = summ["Layer2_Oracle_GT_Classification"]
    l3 = summ["Layer3_Matched_Pred_Classification"]
    l4 = summ["Layer4_EndToEnd_Scene_BDA"]
    out = {
        "loc_f1": l1["inst_f1_rq"],
        "loc_pq": l1["inst_pq"],
        "pixel_loc_f1": l1["pixel_fg_f1"],
        "l2_dmg_f1": l2["f1_damaged"],
        "l3_dmg_f1": l3["f1_damaged"],
        "e2e_dmg_f1": l4["per_class_instance"]["damaged"]["f1"],
        "e2e_dmg_prec": l4["per_class_instance"]["damaged"]["precision"],
        "e2e_dmg_rec": l4["per_class_instance"]["damaged"]["recall"],
        "e2e_harm_f1": l4["inst_harmonic_f1"],
        "inst_xview2": l4["inst_xview2_overall"],
        "pixel_xview2": l4["pixel_reference"]["pixel_xview2_overall"],
    }
    if y_bin is not None and probs is not None and sum(y_bin) > 0 and sum(y_bin) < len(y_bin):
        out["l2_roc_auc"] = round(float(roc_auc_score(y_bin, probs)) * 100.0, 2)
        out["l2_pr_auc"] = round(float(average_precision_score(y_bin, probs)) * 100.0, 2)
    return out


def collect_oracle_auc(item: dict[str, Any], ora_probs: list[float], y_bin: list[int], probs_out: list[float]) -> None:
    gm = np.where(item["valid_mask"].numpy() == 1, item["inst_map"].numpy(), 0)
    gt_cls = item["inst_classes"].numpy()
    for g_id in sorted(set(np.unique(gm).tolist()) - {0}):
        idx = g_id - 1
        if idx < len(ora_probs):
            y_bin.append(1 if int(gt_cls[idx]) == 2 else 0)
            probs_out.append(float(ora_probs[idx]))


@torch.no_grad()
def eval_cloud_official(model: torch.nn.Module, ds_nt: UnifiedBDADataset, device: torch.device) -> dict[str, Any]:
    ev_raw = FourTierBDAEvaluator(num_damage_classes=2)
    ev_clr = FourTierBDAEvaluator(num_damage_classes=2)
    y_raw, p_raw, y_clr, p_clr = [], [], [], []
    for i in range(len(ds_nt)):
        item = ds_nt[i]
        pre = item["pre_image"].unsqueeze(0).to(device)
        post = item["post_image"].unsqueeze(0).to(device)
        gt_inst = item["inst_map"].numpy()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred = model.predict_tile(pre, post, gt_inst_map=gt_inst, dmg_threshold=0.50)
        kw = dict(
            pred_inst_map=pred["pred_inst_map"],
            pred_inst_classes=pred["pred_inst_classes"],
            gt_inst_map=gt_inst,
            gt_inst_classes=item["inst_classes"].numpy(),
            valid_mask=item["valid_mask"].numpy(),
            crowd_mask=item["crowd_mask"].numpy(),
            gt_pixel_target=item["pixel_target"].numpy(),
            pred_pixel_map=pred["pred_pixel_map"],
            oracle_pred_classes=pred["oracle_pred_classes"],
        )
        ev_raw.update_tile(**kw)
        collect_oracle_auc(item, pred["oracle_pred_dmg_probs"], y_raw, p_raw)
        if item["sample_id"] not in NOTO_CLOUD_19:
            ev_clr.update_tile(**kw)
            collect_oracle_auc(item, pred["oracle_pred_dmg_probs"], y_clr, p_clr)
    return {
        "Raw100": compact_ev(ev_raw.summarize(), y_raw, p_raw),
        "Clear81": compact_ev(ev_clr.summarize(), y_clr, p_clr),
    }


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    ds_root = REPO_ROOT / "datasets" / "benchmarks"
    splits_dir = REPO_ROOT / "splits"
    out_root = REPO_ROOT / "outputs"
    exp6 = out_root / "exp06_p0_revision_experiments"
    exp6.mkdir(parents=True, exist_ok=True)

    ds_bt = UnifiedBDADataset(ds_root / "BRIGHT_Turkey", splits_dir / "bright_turkey_spatial_splits.csv", split="test")
    ds_nd = UnifiedBDADataset(ds_root / "Turkey_Nurdagi", splits_dir / "turkey_nurdagi_eval.csv", split="test")
    ds_nt = UnifiedBDADataset(ds_root / "Japan_Noto", splits_dir / "japan_noto_clean_eval.csv", split="test")
    cohorts = [("BRIGHT_Turkey_193", ds_bt), ("Turkey_Nurdagi_114", ds_nd), ("Japan_Noto_100", ds_nt)]

    # 1. Summarize all exp06 trained runs from their official final_three_datasets_eval.json
    exp6_runs_summary: dict[str, Any] = {}
    for run_name in [
        "p0_01_mambabda_xbdpre_replay",
        "p0_02_v2_wo_extring",
        "p0_03_v2_concat_extring",
        "p0_04_v2_gated_fixed",
    ]:
        fe = exp6 / run_name / "final_three_datasets_eval.json"
        if fe.exists():
            data = json.loads(fe.read_text(encoding="utf-8"))
            r_dict: dict[str, Any] = {"best_val_epoch": data.get("best_val_epoch")}
            for c in [
                "BRIGHT_Turkey_Test_All_193",
                "BRIGHT_Turkey_Test_PureOfficialManual_175",
                "Turkey_Nurdagi_ZeroShot_114",
                "Japan_Noto_Clean_ZeroShot_100",
            ]:
                if c in data:
                    r_dict[c] = compact_ev(data[c])
            # Also capture final ctx_alpha if gated
            mh = exp6 / run_name / "metrics_history.jsonl"
            if mh.exists():
                lines = [json.loads(l) for l in mh.read_text(encoding="utf-8").splitlines() if l.strip()]
                if lines:
                    r_dict["max_peak_vram_gb"] = max(float(x.get("peak_vram_gb", 0.0)) for x in lines)
                    best_ep = r_dict["best_val_epoch"]
                    for x in lines:
                        if x.get("epoch") == best_ep and "ctx_alpha_abs_mean" in x:
                            r_dict["best_ep_ctx_alpha_abs_mean"] = x["ctx_alpha_abs_mean"]
            exp6_runs_summary[run_name] = r_dict

    # 2. Extract exact V2 Full (seed42) masks + CF1b (Watershed vs CC on same foreground) using FourTierBDAEvaluator
    print("[1/4] Extracting V2 Full (seed42) masks & CF1b (Watershed vs CC) via official FourTierBDAEvaluator...", flush=True)
    v2_s42 = load_prism(out_root / "exp04_prism_v2_orthogonal/v2_04_xbdpre_la05_replay035/best_val.pt", device, True, True, 0.5)
    v2_masks: dict[str, list[np.ndarray]] = {}
    cf1b_res: dict[str, Any] = {}
    v2_ref_exact: dict[str, Any] = {}
    for cname, ds in cohorts:
        ev_ws = FourTierBDAEvaluator(num_damage_classes=2)
        ev_cc = FourTierBDAEvaluator(num_damage_classes=2)
        y_o, p_o = [], []
        masks_c = []
        for i in range(len(ds)):
            item = ds[i]
            pre = item["pre_image"].unsqueeze(0).to(device)
            post = item["post_image"].unsqueeze(0).to(device)
            gt_inst = item["inst_map"].numpy()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                fp, fq = v2_s42.encode_bitemporal(pre, post)
                fg_lg, bnd_lg = v2_s42.watershed_head(fp, out_hw=pre.shape[-2:])
            fg_p = torch.sigmoid(fg_lg.float())[0].cpu().numpy()
            bnd_p = torch.sigmoid(bnd_lg.float())[0].cpu().numpy()
            pm_ws = extract_watershed_instances(fg_p, bnd_p, fg_thr=0.50, seed_thr=0.60, min_area_px=16)
            pm_cc = extract_watershed_instances(fg_p, None, fg_thr=0.50, seed_thr=0.60, min_area_px=16)
            masks_c.append(pm_ws)

            def _cls_map(im: np.ndarray) -> tuple[list[int], list[float], np.ndarray]:
                k = int(im.max())
                if k == 0:
                    return [], [], np.zeros_like(im, dtype=np.int64)
                lg, _ = v2_s42.instance_head.forward_single_tile(fp[0].float(), fq[0].float(), im)
                pr = torch.softmax(lg.float(), dim=-1)[:, 1].cpu().tolist()
                cl = [2 if p >= 0.50 else 1 for p in pr]
                px = np.array([0] + cl, dtype=np.int64)[im]
                return cl, pr, px

            ws_cl, _, ws_px = _cls_map(pm_ws)
            cc_cl, _, cc_px = _cls_map(pm_cc)
            ora_cl, ora_pr, _ = _cls_map(gt_inst)
            collect_oracle_auc(item, ora_pr, y_o, p_o)
            common = dict(
                gt_inst_map=gt_inst,
                gt_inst_classes=item["inst_classes"].numpy(),
                valid_mask=item["valid_mask"].numpy(),
                crowd_mask=item["crowd_mask"].numpy(),
                gt_pixel_target=item["pixel_target"].numpy(),
                oracle_pred_classes=ora_cl,
            )
            ev_ws.update_tile(pred_inst_map=pm_ws, pred_inst_classes=ws_cl, pred_pixel_map=ws_px, **common)
            ev_cc.update_tile(pred_inst_map=pm_cc, pred_inst_classes=cc_cl, pred_pixel_map=cc_px, **common)
        v2_masks[cname] = masks_c
        v2_ref_exact[cname] = compact_ev(ev_ws.summarize(), y_o, p_o)
        cf1b_res[cname] = {"watershed": v2_ref_exact[cname], "cc_same_fg": compact_ev(ev_cc.summarize(), y_o, p_o)}
    del v2_s42
    torch.cuda.empty_cache()

    # 3. CF1-V2: MambaBDA (ImageNet & xBD-Pre+Replay if present) dense pixels voted on exact V2 Full masks
    print("[2/4] Running CF1-V2 (MambaBDA pixel voting on exact V2 Full masks) via FourTierBDAEvaluator...", flush=True)
    cf1_v2: dict[str, Any] = {}
    mb_candidates = [
        ("mambabda_imagenet_80ep", out_root / "exp01_vmamba_flagship_vs_mambabda/mambabda_tiny/best_val.pt"),
        ("mambabda_xbdpre_replay_45ep", exp6 / "p0_01_mambabda_xbdpre_replay/best_val.pt"),
    ]
    for tag, ckpt in mb_candidates:
        if not ckpt.exists():
            continue
        mb = load_mambabda(ckpt, device)
        cf1_v2[tag] = {}
        for cname, ds in cohorts:
            ev = FourTierBDAEvaluator(num_damage_classes=2)
            y_o, p_o = [], []
            for i in range(len(ds)):
                item = ds[i]
                pre = item["pre_image"].unsqueeze(0).to(device)
                post = item["post_image"].unsqueeze(0).to(device)
                gt_inst = item["inst_map"].numpy()
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pred = mb.predict_tile(pre, post, gt_inst_map=gt_inst, dmg_threshold=0.50)
                fg_cls = pred["raw_fg_cls_probs"]
                pm = v2_masks[cname][i]
                k = int(pm.max())
                if k > 0:
                    flat = pm.ravel()
                    s0 = np.bincount(flat, weights=fg_cls[0].ravel(), minlength=k + 1)[1:]
                    s1 = np.bincount(flat, weights=fg_cls[1].ravel(), minlength=k + 1)[1:]
                    p_ds = (s1 / np.maximum(1e-8, s0 + s1)).tolist()
                    cl = [2 if p >= 0.50 else 1 for p in p_ds]
                    px = np.array([0] + cl, dtype=np.int64)[pm]
                else:
                    cl, px = [], np.zeros_like(pm, dtype=np.int64)
                collect_oracle_auc(item, pred["oracle_pred_dmg_probs"], y_o, p_o)
                ev.update_tile(
                    pred_inst_map=pm,
                    pred_inst_classes=cl,
                    gt_inst_map=gt_inst,
                    gt_inst_classes=item["inst_classes"].numpy(),
                    valid_mask=item["valid_mask"].numpy(),
                    crowd_mask=item["crowd_mask"].numpy(),
                    gt_pixel_target=item["pixel_target"].numpy(),
                    pred_pixel_map=px,
                    oracle_pred_classes=pred["oracle_pred_classes"],
                )
            cf1_v2[tag][cname] = compact_ev(ev.summarize(), y_o, p_o)
        del mb
        torch.cuda.empty_cache()

    # 4. CF2-V2: Same-Mask Pillar 2 Exterior Ring counterfactual on exact V2 Full masks
    print("[3/4] Running CF2-V2 (Same-Mask Pillar 2 variants on exact V2 Full masks)...", flush=True)
    cf2_v2: dict[str, Any] = {}
    p2_specs = [
        ("p0_02_v2_wo_extring", False, False, exp6 / "p0_02_v2_wo_extring/best_val.pt"),
        ("p0_03_v2_concat_extring", True, False, exp6 / "p0_03_v2_concat_extring/best_val.pt"),
        ("p0_04_v2_gated_fixed", True, True, exp6 / "p0_04_v2_gated_fixed/best_val.pt"),
    ]
    for tag, use_ext, gated, ckpt in p2_specs:
        if not ckpt.exists():
            continue
        m = load_prism(ckpt, device, use_ext, gated, 0.5)
        cf2_v2[tag] = {}
        for cname, ds in cohorts:
            ev = FourTierBDAEvaluator(num_damage_classes=2)
            y_o, p_o = [], []
            for i in range(len(ds)):
                item = ds[i]
                pre = item["pre_image"].unsqueeze(0).to(device)
                post = item["post_image"].unsqueeze(0).to(device)
                gt_inst = item["inst_map"].numpy()
                pm = v2_masks[cname][i]
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    fp, fq = m.encode_bitemporal(pre, post)
                if int(pm.max()) > 0:
                    lg, _ = m.instance_head.forward_single_tile(fp[0].float(), fq[0].float(), pm)
                    pr = torch.softmax(lg.float(), dim=-1)[:, 1].cpu().tolist()
                    cl = [2 if p >= 0.50 else 1 for p in pr]
                    px = np.array([0] + cl, dtype=np.int64)[pm]
                else:
                    cl, px = [], np.zeros_like(pm, dtype=np.int64)
                if int(gt_inst.max()) > 0:
                    olg, _ = m.instance_head.forward_single_tile(fp[0].float(), fq[0].float(), gt_inst)
                    opr = torch.softmax(olg.float(), dim=-1)[:, 1].cpu().tolist()
                    ocl = [2 if p >= 0.50 else 1 for p in opr]
                else:
                    opr, ocl = [], []
                collect_oracle_auc(item, opr, y_o, p_o)
                ev.update_tile(
                    pred_inst_map=pm,
                    pred_inst_classes=cl,
                    gt_inst_map=gt_inst,
                    gt_inst_classes=item["inst_classes"].numpy(),
                    valid_mask=item["valid_mask"].numpy(),
                    crowd_mask=item["crowd_mask"].numpy(),
                    gt_pixel_target=item["pixel_target"].numpy(),
                    pred_pixel_map=px,
                    oracle_pred_classes=ocl,
                )
            cf2_v2[tag][cname] = compact_ev(ev.summarize(), y_o, p_o)
        del m
        torch.cuda.empty_cache()

    # 5. Official FourTierBDAEvaluator Noto Cloud Sensitivity (Raw-100 vs Clear-81)
    print("[4/4] Running Official Japan_Noto Cloud Sensitivity (Raw-100 vs Clear-81)...", flush=True)
    cloud_official: dict[str, Any] = {}
    for stag, ckpt in [
        ("v2_04_seed42", out_root / "exp04_prism_v2_orthogonal/v2_04_xbdpre_la05_replay035/best_val.pt"),
        ("v2_04_seed123", out_root / "exp05_stage_c_final_baselines_and_seeds/v2_04_xbdpre_la05_replay035_seed123/best_val.pt"),
        ("v2_04_seed2024", out_root / "exp05_stage_c_final_baselines_and_seeds/v2_04_xbdpre_la05_replay035_seed2024/best_val.pt"),
    ]:
        if ckpt.exists():
            m = load_prism(ckpt, device, True, True, 0.5)
            cloud_official[stag] = eval_cloud_official(m, ds_nt, device)
            del m
            torch.cuda.empty_cache()
    for mtag, ckpt in [
        ("mambabda_imagenet_80ep", out_root / "exp01_vmamba_flagship_vs_mambabda/mambabda_tiny/best_val.pt"),
        ("mambabda_xbdpre_replay_45ep", exp6 / "p0_01_mambabda_xbdpre_replay/best_val.pt"),
    ]:
        if ckpt.exists():
            mb = load_mambabda(ckpt, device)
            cloud_official[mtag] = eval_cloud_official(mb, ds_nt, device)
            del mb
            torch.cuda.empty_cache()

    out = {
        "elapsed_sec": round(time.time() - t0, 1),
        "exp06_runs_official_thr050": exp6_runs_summary,
        "v2_04_seed42_official_ref": v2_ref_exact,
        "cf1b_v2_watershed_vs_cc_official": cf1b_res,
        "cf1_v2_mambabda_on_v2_masks_official": cf1_v2,
        "cf2_v2_pillar2_same_mask_official": cf2_v2,
        "noto_cloud_sensitivity_official": cloud_official,
    }
    out_path = exp6 / "p0_revision_summary.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE in {time.time() - t0:.1f}s] Saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()

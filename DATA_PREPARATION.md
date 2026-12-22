# Data Preparation Guide

**No raw satellite/aerial imagery or third-party annotations are distributed in this repository.** All source datasets are publicly available from their original providers under their respective licenses. This repository provides the frozen zero-leakage spatial split manifests (`splits/*.csv`) and the unified data loaders (`src/data/`).

---

## 1. Public Data Sources

1. **xBD (Pre-Disaster Localization Pretraining & Replay — `xBD-Pre`)**
   - Source: Gupta et al. (2019), *Creating xBD: A Dataset for Assessing Building Damage from Satellite Imagery* ([xView2 / xBD](https://xview2.org/)).
   - **Important**: Only `*_pre_disaster.png` images and `*_pre_disaster.json` building polygon labels (`features.xy` WKT polygons) from `train`, `tier3`, and `hold` are used. No post-disaster images or damage labels from xBD are read.

2. **BRIGHT-Opt (2023 Turkey Earthquake — In-Domain Training/Validation/Test)**
   - Source: Pre-event optical imagery and building-level damage annotations from **BRIGHT** (Chen et al., 2025, *BRIGHT: A globally distributed multimodal building damage assessment dataset with very-high-resolution for all-weather disaster response*, [GitHub / Hugging Face](https://github.com/ChenHongruixuan/BRIGHT)), paired with post-event optical imagery from **Vantor Open Data (formerly Maxar Open Data)** across six cities (`Gaziantep`, `Osmaniye`, `Adiyaman`, `Kahramanmaras`, `Antakya`, `Islahiye`).
   - Spatial split manifest: `splits/bright_turkey_spatial_splits.csv` (946 tiles: 661 train, 92 validation-buffer, 193 test; minimum train–test separation 312.49 m).

3. **Nurdagi (2023 Turkey Earthquake — Cross-City, Cross-Source Zero-Shot Test)**
   - Source: Independently assembled 114-tile test benchmark pairing pre-event **Google Earth** imagery with post-event WorldView-2 imagery from the **Vantor Open Data Program (formerly Maxar Open Data Program)** ([AWS Open Data Registry](https://registry.opendata.aws/maxar-open-data/) / [Vantor Open Data](https://www.vantor.com/)).
   - Evaluation manifest: `splits/turkey_nurdagi_eval.csv` (114 tiles, 4,149 valid buildings).

4. **Noto (2024 Noto Peninsula Earthquake, Japan — Cross-Country Aerial Zero-Shot Test)**
   - Source: Building footprints and damage labels from **Vescovo et al. (2025)** paired with pre-event aerial orthophotos from Japan's **G-Spatial Information Center** and post-event aerial orthophotos from the **Geospatial Information Authority of Japan (GSI)**.
   - Evaluation manifest: `splits/japan_noto_clean_eval.csv` (100 deduplicated tiles with verified co-registration, 9,414 valid buildings).

---

## 2. Expected Directory Structure

Place prepared datasets under `./datasets/` (or pass `--dataset-root` / `--xbd-root` on the command line):

```text
datasets/
├── xBD_Pre/
│   ├── train/
│   │   ├── images/*_pre_disaster.png
│   │   └── labels/*_pre_disaster.json
│   ├── tier3/
│   │   ├── images/*_pre_disaster.png
│   │   └── labels/*_pre_disaster.json
│   └── hold/
│       ├── images/*_pre_disaster.png
│       └── labels/*_pre_disaster.json
└── benchmarks/
    ├── BRIGHT_Turkey/
    │   ├── pre/{sample_id}_pre_disaster.tif            # 1024x1024 uint8 RGB GeoTIFF
    │   ├── post_RGB/{sample_id}_post_disaster.tif      # 1024x1024 uint8 RGB GeoTIFF
    │   ├── valid_mask/{sample_id}_valid_mask.tif       # 1024x1024 uint8 binary valid mask (1 = valid)
    │   ├── label/{sample_id}_building_damage.tif       # 1024x1024 uint8 pixel target (0=bg, 1=intact, 2=damaged)
    │   └── instance_labels_json/{sample_id}_instance_damage.json
    ├── Turkey_Nurdagi/
    │   └── (same 5 subdirectories as BRIGHT_Turkey)
    └── Japan_Noto/
        └── (same 5 subdirectories as BRIGHT_Turkey)
```

### Instance JSON Format (`instance_labels_json/{sample_id}_instance_damage.json`)

Each JSON file follows standard COCO-style polygon annotations in pixel coordinates:

```json
{
  "annotations": [
    {
      "segmentation": [[x1, y1, x2, y2, ...]],
      "category_id": 1,
      "iscrowd": 0
    }
  ]
}
```

- `category_id`: `1` = intact building, `2` = damaged/destroyed building (binary collapse/damage scheme).
- `iscrowd`: `1` marks ignored crowd/ambiguous regions excluded from contact-seam penalties and evaluation matching.
- Instances with fewer than `16` valid pixels (after intersecting with `valid_mask == 1`) are automatically filtered by `UnifiedBDADataset`.

---

## 3. Verifying Your Data Setup

Once datasets are organized, run the pipeline verification test:

```bash
python tests/verify_pipeline_and_hardware.py
```

To regenerate and verify the spatial split manifests from scratch:

```bash
python scripts/generate_spatial_splits.py \
  --dataset-root datasets/benchmarks \
  --output-dir splits
```

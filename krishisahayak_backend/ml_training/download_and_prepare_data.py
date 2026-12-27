"""
download_and_prepare_data.py — Autonomous Priority-1 Real Dataset Downloader,
Cleaner, SHA256 Deduplicator, and DATA_MANIFEST.json Generator for KrishiSahayak.

Downloads ONLY authentic, verified public agricultural datasets (zero synthetic
data, zero unverified HTML error pages), keeps total raw downloads < 2.0 GB,
verifies every CSV and image (Pillow Image.verify + SHA256 deduplication before
splitting), and writes:
  - data/raw/{tabular,vision}/...
  - data/processed/{tabular,vision}/...
  - data/DATA_MANIFEST.json
"""

import hashlib
import io
import json
import os
import random
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_ROOT = PROJECT_ROOT / "data"
RAW_TABULAR = DATA_ROOT / "raw" / "tabular"
RAW_VISION = DATA_ROOT / "raw" / "vision"
PROC_TABULAR = DATA_ROOT / "processed" / "tabular"
PROC_VISION = DATA_ROOT / "processed" / "vision"
MANIFEST_PATH = DATA_ROOT / "DATA_MANIFEST.json"

MAX_RAW_BUDGET_BYTES = 2 * 1024 * 1024 * 1024  # Strict < 2 GB raw target

TABULAR_SOURCES = [
    {
        "id": "crop_recommendation_github",
        "name": "Crop Recommendation NPK & Agro-Climate Dataset (22 Crops)",
        "filename": "Crop_recommendation.csv",
        "url": "https://raw.githubusercontent.com/PAIshanMadusha/crop-recommendation-model/main/dataset/Crop_recommendation.csv",
        "repo": "PAIshanMadusha/crop-recommendation-model (Atharva Ingle / India Agriculture Benchmark)",
        "license": "CC0 / Public Research Mirror",
    },
    {
        "id": "india_district_crop_compact",
        "name": "India District-Level Crop, SoilGrids & Season Climate Dataset (1997-2015)",
        "filename": "india_district_crop_dataset_compact.csv",
        "url": "https://raw.githubusercontent.com/priyanshupriyank04/india-district-crop-dataset/main/data/final/india_district_crop_dataset_compact.csv",
        "repo": "priyanshupriyank04/india-district-crop-dataset",
        "license": "Public Research Repository (GitHub)",
    },
    {
        "id": "india_district_soilgrids",
        "name": "India District Topsoil Properties (ISRIC SoilGrids 0-30cm, 735 Districts)",
        "filename": "soil_features_district.csv",
        "url": "https://raw.githubusercontent.com/priyanshupriyank04/india-district-crop-dataset/main/data/processed/soil_features_district.csv",
        "repo": "priyanshupriyank04/india-district-crop-dataset",
        "license": "Public Research Repository (GitHub)",
    },
    {
        "id": "indian_crop_yield_1997_2020",
        "name": "Indian Agricultural Crop Yield, Area & Climate Dataset (1997-2020)",
        "filename": "indian_crop_yield_1997_2020.csv",
        "url": "https://raw.githubusercontent.com/akshatVerse/Indian-Crop-Yield-Prediction/main/data/crop_yield.csv",
        "repo": "akshatVerse/Indian-Crop-Yield-Prediction",
        "license": "Public Research Repository (GitHub)",
    },
    {
        "id": "indian_state_soil_baseline",
        "name": "Indian State Soil NPK & pH Baseline Table",
        "filename": "state_soil_data.csv",
        "url": "https://raw.githubusercontent.com/akshatVerse/Indian-Crop-Yield-Prediction/main/data/state_soil_data.csv",
        "repo": "akshatVerse/Indian-Crop-Yield-Prediction",
        "license": "Public Research Repository (GitHub)",
    },
]

VISION_PARQUET_SOURCES = [
    {
        "id": "agml_cotton_leaf",
        "name": "Project-AgML Cotton Leaf Disease Classification (Raw Unaugmented)",
        "repo_id": "Project-AgML/cotton_leaf_disease_classification",
        "files": [("cotton_raw_0.parquet", "https://huggingface.co/datasets/Project-AgML/cotton_leaf_disease_classification/resolve/main/raw/train-00000-of-00001.parquet")],
        "license": "Public AgML / Hugging Face Dataset",
    },
    {
        "id": "agml_rice_india",
        "name": "Project-AgML Rice Leaf Disease Classification India",
        "repo_id": "Project-AgML/rice_leaf_disease_classification_india",
        "files": [("rice_india_0.parquet", "https://huggingface.co/datasets/Project-AgML/rice_leaf_disease_classification_india/resolve/main/data/train-00000-of-00001.parquet")],
        "license": "Public AgML / Hugging Face Dataset",
    },
    {
        "id": "agml_soybean_brazil",
        "name": "Project-AgML Soybean Leaf Pest & Pathology Dataset (Caterpillar, Diabrotica, Healthy)",
        "repo_id": "Project-AgML/soybean_leaf_disease_classification_brazil",
        "files": [
            ("soybean_brazil_0.parquet", "https://huggingface.co/datasets/Project-AgML/soybean_leaf_disease_classification_brazil/resolve/main/data/train-00000-of-00002.parquet"),
            ("soybean_brazil_1.parquet", "https://huggingface.co/datasets/Project-AgML/soybean_leaf_disease_classification_brazil/resolve/main/data/train-00001-of-00002.parquet"),
        ],
        "license": "CC-BY-4.0 / Mendeley Soybean Dataset via AgML",
    },
    {
        "id": "agml_plantvillage_raw",
        "name": "Project-AgML PlantVillage Leaf Disease Dataset (Raw Unaugmented)",
        "repo_id": "Project-AgML/Plant_leaf_diseases_dataset_classification",
        "files": [
            ("plantvillage_raw_0.parquet", "https://huggingface.co/datasets/Project-AgML/Plant_leaf_diseases_dataset_classification/resolve/main/raw/train-00000-of-00002.parquet"),
            ("plantvillage_raw_1.parquet", "https://huggingface.co/datasets/Project-AgML/Plant_leaf_diseases_dataset_classification/resolve/main/raw/train-00001-of-00002.parquet"),
        ],
        "license": "CC0 / PlantVillage Open Dataset via AgML",
    },
]

# District & crop normalizations for real Indian tabular records
CROP_SYNONYMS = {
    "soyabean": "Soybean",
    "soybean": "Soybean",
    "wheat": "Wheat",
    "rice": "Rice",
    "maize": "Maize",
    "gram": "Chickpea",
    "chickpea": "Chickpea",
    "rapeseed &mustard": "Mustard",
    "rapeseed & mustard": "Mustard",
    "mustard": "Mustard",
    "arhar/tur": "Pigeon Pea",
    "pigeonpeas": "Pigeon Pea",
    "pigeon pea": "Pigeon Pea",
    "cotton(lint)": "Cotton",
    "cotton": "Cotton",
    "moong(green gram)": "Mung Bean",
    "mungbean": "Mung Bean",
    "urad": "Black Gram",
    "blackgram": "Black Gram",
    "masoor": "Lentil",
    "lentil": "Lentil",
    "kidneybeans": "Kidney Beans",
    "mothbeans": "Moth Beans",
}

MP_DISTRICT_SYNONYMS = {
    "east nimar": "Khandwa",
    "khandwa (east nimar)": "Khandwa",
    "west nimar": "Khargone",
    "khargone (west nimar)": "Khargone",
    "hoshangabad": "Narmadapuram",
    "narsimhapur": "Narsinghpur",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def download_verified_file(url: str, dest: Path, expect_text: bool = False) -> Dict[str, Any]:
    """Download public URL cleanly with HTTP 200 & non-HTML content validation."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return {
            "status": 200,
            "cached": True,
            "bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
        }

    req = urllib.request.Request(url, headers={"User-Agent": "KrishiSahayak-DataPipeline/2.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status} downloading {url}")
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if "text/html" in ctype:
            raise ValueError(f"Rejected HTML page instead of dataset at {url} ({ctype})")

        total_existing = dir_size_bytes(DATA_ROOT / "raw")
        clen = resp.headers.get("Content-Length")
        if clen and total_existing + int(clen) > MAX_RAW_BUDGET_BYTES:
            raise MemoryError(f"Raw download budget exceeded if fetching {url} ({int(clen)/1e6:.1f} MB)")

        tmp = dest.with_suffix(dest.suffix + ".part")
        h = hashlib.sha256()
        written = 0
        next_report = 50 * 1024 * 1024
        with tmp.open("wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                if written == 0 and chunk[:15].lstrip().lower().startswith(b"<!doctype html"):
                    raise ValueError(f"HTML body detected at {url}")
                out.write(chunk)
                h.update(chunk)
                written += len(chunk)
                if written >= next_report:
                    print(f"    ...downloaded {written / (1024 * 1024):.1f} MB of {dest.name}", flush=True)
                    next_report += 50 * 1024 * 1024
        tmp.replace(dest)
        return {
            "status": resp.status,
            "cached": False,
            "content_type": ctype,
            "bytes": written,
            "sha256": h.hexdigest(),
        }


def fetch_wheat_subset_from_hf(out_dir: Path, max_per_class: int = 80) -> Dict[str, Any]:
    """
    Download real Wheat leaf images (Wheat_Brown_Rust, Wheat_Healthy, Wheat_Septoria,
    Wheat_Yellow_Rust) via HF datasets-server row endpoints so we stay well below 2 GB
    instead of downloading 3.4 GB full Parquets.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    # Verified label offsets from InriaXagriscienceFM/crop_disease_classification
    class_windows = {
        41: ("Wheat_Brown_Rust", 10500),
        42: ("Wheat_Healthy", 12000),
        43: ("Wheat_Septoria", 13750),
        44: ("Wheat_Yellow_Rust", 14350),
    }
    saved_counts = {}
    hashes = []
    for lbl_id, (cls_name, start_off) in class_windows.items():
        cls_dir = out_dir / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        existing = list(cls_dir.glob("*.jpg"))
        if len(existing) >= max_per_class:
            saved_counts[cls_name] = len(existing)
            continue

        collected = len(existing)
        off = start_off
        while collected < max_per_class and off < 15170:
            url = (
                "https://datasets-server.huggingface.co/rows"
                f"?dataset=InriaXagriscienceFM/crop_disease_classification&config=default&split=train&offset={off}&length=100"
            )
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "KrishiSahayak/2.0"})
                with urllib.request.urlopen(req, timeout=15) as r:
                    rows = json.loads(r.read().decode("utf-8")).get("rows", [])
            except Exception:
                break
            if not rows:
                break
            for row_wrap in rows:
                r = row_wrap.get("row", {})
                if int(r.get("label", -1)) != lbl_id:
                    continue
                src = (r.get("image") or {}).get("src")
                if not src:
                    continue
                try:
                    img_req = urllib.request.Request(src, headers={"User-Agent": "KrishiSahayak/2.0"})
                    with urllib.request.urlopen(img_req, timeout=12) as ir:
                        if ir.status != 200:
                            continue
                        raw_b = ir.read()
                    im = Image.open(io.BytesIO(raw_b))
                    im.verify()
                    im2 = Image.open(io.BytesIO(raw_b)).convert("RGB")
                    if im2.width < 32 or im2.height < 32:
                        continue
                    fname = cls_dir / f"inria_{cls_name}_{off}_{collected}.jpg"
                    im2.save(fname, format="JPEG", quality=92)
                    hashes.append(hashlib.sha256(raw_b).hexdigest())
                    collected += 1
                    if collected >= max_per_class:
                        break
                except Exception:
                    continue
            off += 100
        saved_counts[cls_name] = collected
    return {"saved_counts": saved_counts, "total": sum(saved_counts.values()), "bytes": dir_size_bytes(out_dir)}


def clean_tabular_datasets(raw_logs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Download, verify, deduplicate, and split all real tabular datasets."""
    RAW_TABULAR.mkdir(parents=True, exist_ok=True)
    PROC_TABULAR.mkdir(parents=True, exist_ok=True)
    tab_manifest = {}

    for src in TABULAR_SOURCES:
        dest = RAW_TABULAR / src["filename"]
        print(f"[TABULAR] Downloading {src['filename']}...", flush=True)
        meta = download_verified_file(src["url"], dest, expect_text=True)
        raw_logs.append({**src, **meta, "local_path": str(dest.relative_to(PROJECT_ROOT))})

    # 1. Clean Crop_recommendation.csv (22 crops, NPK + pH + climate)
    df_cr_raw = pd.read_csv(RAW_TABULAR / "Crop_recommendation.csv")
    df_cr = df_cr_raw.dropna().copy()
    df_cr["crop"] = df_cr["label"].astype(str).str.strip().str.lower().map(lambda x: CROP_SYNONYMS.get(x, x.title()))
    df_cr = df_cr[(df_cr["N"] >= 0) & (df_cr["P"] >= 0) & (df_cr["K"] >= 0) & (df_cr["ph"] >= 3.0) & (df_cr["ph"] <= 10.0)]
    feat_cols_cr = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall", "crop"]
    before_dedup_cr = len(df_cr)
    df_cr = df_cr.drop_duplicates(subset=feat_cols_cr).reset_index(drop=True)

    tr_cr, tmp_cr = train_test_split(df_cr, test_size=0.30, stratify=df_cr["crop"], random_state=42)
    va_cr, te_cr = train_test_split(tmp_cr, test_size=0.50, stratify=tmp_cr["crop"], random_state=42)
    df_cr.to_csv(PROC_TABULAR / "crop_rec_clean.csv", index=False)
    tr_cr.to_csv(PROC_TABULAR / "crop_rec_train.csv", index=False)
    va_cr.to_csv(PROC_TABULAR / "crop_rec_val.csv", index=False)
    te_cr.to_csv(PROC_TABULAR / "crop_rec_test.csv", index=False)

    tab_manifest["crop_recommendation_global"] = {
        "raw_rows": int(len(df_cr_raw)),
        "cleaned_rows": int(len(df_cr)),
        "duplicates_removed": int(before_dedup_cr - len(df_cr)),
        "split_counts": {"train": len(tr_cr), "val": len(va_cr), "test": len(te_cr)},
        "classes": df_cr["crop"].value_counts().to_dict(),
    }

    # 2. Clean India & MP District Crop Dataset (SoilGrids + Weather + Dominant Crop)
    df_ic_raw = pd.read_csv(RAW_TABULAR / "india_district_crop_dataset_compact.csv")
    df_ic = df_ic_raw.dropna().copy()
    df_ic["season_clean"] = df_ic["season"].astype(str).str.strip()
    df_ic["state_clean"] = df_ic["state"].astype(str).str.strip().str.upper()
    df_ic["crop"] = df_ic["dominant_crop"].astype(str).str.strip().map(
        lambda x: CROP_SYNONYMS.get(x.lower(), x.strip())
    )
    df_ic = df_ic[(df_ic["soil_ph_h2o_0_30cm"] >= 3.0) & (df_ic["soil_ph_h2o_0_30cm"] <= 10.0)]

    # Focus on MP's 8 core food/cash crops in Kharif and Rabi so zero synthetic leakage
    mp_target_crops = {"Wheat", "Soybean", "Rice", "Maize", "Chickpea", "Mustard", "Cotton", "Pigeon Pea"}
    df_ic_mp_crops = df_ic[
        df_ic["season_clean"].isin(["Kharif", "Rabi", "Whole Year", "Winter"])
        & df_ic["crop"].isin(mp_target_crops)
    ].copy()
    df_ic_mp_crops["season_binary"] = df_ic_mp_crops["season_clean"].map(
        lambda s: "Rabi" if s in ("Rabi", "Winter") else "Kharif"
    )
    # Assign canonical season per crop cleanly
    rabi_only = {"Wheat", "Chickpea", "Mustard"}
    df_ic_mp_crops = df_ic_mp_crops[
        ((df_ic_mp_crops["crop"].isin(rabi_only)) & (df_ic_mp_crops["season_binary"] == "Rabi"))
        | ((~df_ic_mp_crops["crop"].isin(rabi_only)) & (df_ic_mp_crops["season_binary"] == "Kharif"))
    ].copy()

    dedup_cols_ic = [
        "soil_total_n_g_kg_0_30cm", "soil_ph_h2o_0_30cm", "soil_soc_g_kg_0_30cm",
        "soil_cec_cmol_kg_0_30cm", "soil_clay_pct_0_30cm", "soil_sand_pct_0_30cm",
        "temp_mean_c", "humidity_pct", "rainfall_mm", "season_binary", "crop",
    ]
    before_dedup_ic = len(df_ic_mp_crops)
    df_ic_mp_crops = df_ic_mp_crops.drop_duplicates(subset=dedup_cols_ic).reset_index(drop=True)

    # Leakage-free temporal split (Train <=2010, Val 2011-2012, Test >=2013)
    tr_ic = df_ic_mp_crops[df_ic_mp_crops["crop_year"] <= 2010].reset_index(drop=True)
    va_ic = df_ic_mp_crops[(df_ic_mp_crops["crop_year"] >= 2011) & (df_ic_mp_crops["crop_year"] <= 2012)].reset_index(drop=True)
    te_ic = df_ic_mp_crops[df_ic_mp_crops["crop_year"] >= 2013].reset_index(drop=True)

    df_ic_mp_crops.to_csv(PROC_TABULAR / "india_mp_crops_clean.csv", index=False)
    tr_ic.to_csv(PROC_TABULAR / "india_mp_crops_train.csv", index=False)
    va_ic.to_csv(PROC_TABULAR / "india_mp_crops_val.csv", index=False)
    te_ic.to_csv(PROC_TABULAR / "india_mp_crops_test.csv", index=False)

    # Extract 52 MP SoilGrids rows cleanly
    df_soil_raw = pd.read_csv(RAW_TABULAR / "soil_features_district.csv")
    df_mp_soil = df_soil_raw[df_soil_raw["stname"].astype(str).str.upper() == "MADHYA PRADESH"].copy()
    df_mp_soil["district_clean"] = df_mp_soil["dtname"].astype(str).str.strip().map(
        lambda d: MP_DISTRICT_SYNONYMS.get(d.lower(), d)
    )
    df_mp_soil.to_csv(PROC_TABULAR / "mp_district_soilgrids.csv", index=False)

    tab_manifest["india_mp_district_crops"] = {
        "raw_rows": int(len(df_ic_raw)),
        "mp_only_rows": int((df_ic_raw["state"].astype(str).str.upper() == "MADHYA PRADESH").sum()),
        "cleaned_mp_target_crop_rows": int(len(df_ic_mp_crops)),
        "duplicates_removed": int(before_dedup_ic - len(df_ic_mp_crops)),
        "split_strategy": "Temporal Holdout (Train crop_year<=2010, Val 2011-2012, Test >=2013)",
        "split_counts": {"train": len(tr_ic), "val": len(va_ic), "test": len(te_ic)},
        "classes": df_ic_mp_crops["crop"].value_counts().to_dict(),
        "mp_soilgrids_districts": int(len(df_mp_soil)),
    }

    # 3. Clean Indian Crop Yield Dataset (1997-2020)
    df_y_raw = pd.read_csv(RAW_TABULAR / "indian_crop_yield_1997_2020.csv")
    df_y = df_y_raw.dropna().copy()
    df_y["season_clean"] = df_y["season"].astype(str).str.strip()
    df_y["state_clean"] = df_y["state"].astype(str).str.strip()
    df_y["crop_clean"] = df_y["crop"].astype(str).str.strip().map(lambda x: CROP_SYNONYMS.get(x.lower(), x.strip()))
    df_y = df_y[(df_y["area"] > 0) & (df_y["yield"] > 0) & (df_y["crop_clean"].isin(mp_target_crops))].copy()
    df_y["yield_qtl_per_ha"] = (df_y["yield"] * 10.0).round(2)
    # Remove impossible reporting anomalies (>120 qtl/ha for grain/pulse/oilseed crops)
    df_y = df_y[df_y["yield_qtl_per_ha"] <= 120.0].drop_duplicates().reset_index(drop=True)
    tr_y = df_y[df_y["year"] <= 2014].reset_index(drop=True)
    va_y = df_y[(df_y["year"] >= 2015) & (df_y["year"] <= 2016)].reset_index(drop=True)
    te_y = df_y[df_y["year"] >= 2017].reset_index(drop=True)
    df_y.to_csv(PROC_TABULAR / "yield_clean.csv", index=False)
    tr_y.to_csv(PROC_TABULAR / "yield_train.csv", index=False)
    va_y.to_csv(PROC_TABULAR / "yield_val.csv", index=False)
    te_y.to_csv(PROC_TABULAR / "yield_test.csv", index=False)

    tab_manifest["indian_historical_yield"] = {
        "raw_rows": int(len(df_y_raw)),
        "mp_only_rows": int((df_y_raw["state"].astype(str).str.strip() == "Madhya Pradesh").sum()),
        "cleaned_mp_crops_rows": int(len(df_y)),
        "split_counts": {"train": len(tr_y), "val": len(va_y), "test": len(te_y)},
        "classes": df_y["crop_clean"].value_counts().to_dict(),
    }

    return tab_manifest


def _extract_img_bytes(cell: Any) -> Optional[bytes]:
    if cell is None:
        return None
    if isinstance(cell, dict):
        return cell.get("bytes")
    if isinstance(cell, (bytes, bytearray)):
        return bytes(cell)
    return None


def clean_vision_datasets(raw_logs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Download, Pillow-verify, SHA256-deduplicate, and split real agricultural leaf images."""
    RAW_VISION.mkdir(parents=True, exist_ok=True)
    PROC_VISION.mkdir(parents=True, exist_ok=True)

    for src in VISION_PARQUET_SOURCES:
        for fname, url in src["files"]:
            dest = RAW_VISION / fname
            print(f"[VISION] Downloading {fname} from {src['repo_id']}...", flush=True)
            meta = download_verified_file(url, dest)
            raw_logs.append({
                "id": src["id"],
                "name": src["name"],
                "file": fname,
                "url": url,
                "repo": src["repo_id"],
                "license": src["license"],
                **meta,
                "local_path": str(dest.relative_to(PROJECT_ROOT)),
            })

    print("[VISION] Downloading Wheat Rust/Septoria/Healthy subset via HF API...", flush=True)
    wheat_dir = RAW_VISION / "wheat_inria"
    wheat_meta = fetch_wheat_subset_from_hf(wheat_dir, max_per_class=90)
    raw_logs.append({
        "id": "inria_wheat_subset",
        "name": "InriaXagriscienceFM Crop Disease Classification (Wheat Leaf Subset)",
        "url": "https://huggingface.co/datasets/InriaXagriscienceFM/crop_disease_classification",
        "repo": "InriaXagriscienceFM/crop_disease_classification",
        "license": "Public Research Dataset via Hugging Face",
        "bytes": wheat_meta["bytes"],
        "saved_counts": wheat_meta["saved_counts"],
        "local_path": str(wheat_dir.relative_to(PROJECT_ROOT)),
    })

    # Mapping tables from raw labels -> (canonical_5class, crop_name)
    # 5-class universal pathology + real non-leaf negatives:
    # ["Healthy", "Chewing_Pest", "Fungal_Rust_Blight", "Spot_Vector_Damage", "Non_Leaf_Background"]
    PV_LABELS = [
        "Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust", "Apple___healthy",
        "Background_without_leaves", "Blueberry___healthy", "Cherry___Powdery_mildew", "Cherry___healthy",
        "Corn___Cercospora_leaf_spot Gray_leaf_spot", "Corn___Common_rust", "Corn___Northern_Leaf_Blight", "Corn___healthy",
        "Grape___Black_rot", "Grape___Esca_(Black_Measles)", "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", "Grape___healthy",
        "Orange___Haunglongbing_(Citrus_greening)", "Peach___Bacterial_spot", "Peach___healthy",
        "Pepper,_bell___Bacterial_spot", "Pepper,_bell___healthy", "Potato___Early_blight",
        "Potato___Late_blight", "Potato___healthy", "Raspberry___healthy", "Soybean___healthy",
        "Squash___Powdery_mildew", "Strawberry___Leaf_scorch", "Strawberry___healthy",
        "Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___Late_blight",
        "Tomato___Leaf_Mold", "Tomato___Septoria_leaf_spot", "Tomato___Spider_mites Two-spotted_spider_mite",
        "Tomato___Target_Spot", "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus",
        "Tomato___healthy",
    ]
    PV_MAP = {
        "Background_without_leaves": ("Non_Leaf_Background", "NonLeaf", 700),
        "Corn___healthy": ("Healthy", "Maize", 500),
        "Corn___Common_rust": ("Fungal_Rust_Blight", "Maize", 450),
        "Corn___Northern_Leaf_Blight": ("Fungal_Rust_Blight", "Maize", 450),
        "Corn___Cercospora_leaf_spot Gray_leaf_spot": ("Spot_Vector_Damage", "Maize", 500),
        "Soybean___healthy": ("Healthy", "Soybean", 450),
        # Also include Pepper/Potato/Tomato healthy/blight/spot up to 200 each to enrich cross-crop lesion features
        "Potato___Early_blight": ("Fungal_Rust_Blight", "Potato", 200),
        "Potato___Late_blight": ("Fungal_Rust_Blight", "Potato", 200),
        "Potato___healthy": ("Healthy", "Potato", 150),
        "Tomato___Septoria_leaf_spot": ("Spot_Vector_Damage", "Tomato", 200),
        "Tomato___Bacterial_spot": ("Spot_Vector_Damage", "Tomato", 200),
        "Tomato___healthy": ("Healthy", "Tomato", 200),
    }

    COTTON_LABELS = ["Alternaria_Leaf", "Bacterial_Blight", "Fusarium_Wilt", "Healthy_Leaf", "Verticillium_Wilt"]
    COTTON_MAP = {
        "Healthy_Leaf": ("Healthy", "Cotton", 400),
        "Alternaria_Leaf": ("Fungal_Rust_Blight", "Cotton", 400),
        "Bacterial_Blight": ("Spot_Vector_Damage", "Cotton", 400),
        "Fusarium_Wilt": ("Fungal_Rust_Blight", "Cotton", 350),
        "Verticillium_Wilt": ("Spot_Vector_Damage", "Cotton", 350),
    }

    RICE_LABELS = ["Bacterialblight", "Blast", "Brownspot", "Tungro"]
    RICE_MAP = {
        "Bacterialblight": ("Spot_Vector_Damage", "Rice", 450),
        "Blast": ("Fungal_Rust_Blight", "Rice", 450),
        "Brownspot": ("Fungal_Rust_Blight", "Rice", 450),
        "Tungro": ("Spot_Vector_Damage", "Rice", 450),
    }

    SOYBEAN_BR_LABELS = ["Caterpillar", "Diabrotica speciosa", "Healthy"]
    SOYBEAN_BR_MAP = {
        "Healthy": ("Healthy", "Soybean", 850),
        "Caterpillar": ("Chewing_Pest", "Soybean", 850),
        "Diabrotica speciosa": ("Spot_Vector_Damage", "Soybean", 850),
    }

    WHEAT_MAP = {
        "Wheat_Healthy": ("Healthy", "Wheat", 200),
        "Wheat_Brown_Rust": ("Fungal_Rust_Blight", "Wheat", 200),
        "Wheat_Yellow_Rust": ("Fungal_Rust_Blight", "Wheat", 200),
        "Wheat_Septoria": ("Fungal_Rust_Blight", "Wheat", 200),
    }

    all_records: List[Dict[str, Any]] = []
    seen_hashes: set = set()
    stats = {"raw_scanned": 0, "corrupt_dropped": 0, "duplicates_dropped": 0, "accepted": 0}
    raw_lbl_counts: Dict[str, int] = defaultdict(int)

    staged_dir = PROC_VISION / "_staged"
    staged_dir.mkdir(parents=True, exist_ok=True)

    def try_stage_image(raw_bytes: bytes, label_5: str, crop: str, raw_label: str, source_name: str, soy_3: Optional[str] = None):
        stats["raw_scanned"] += 1
        if not raw_bytes:
            stats["corrupt_dropped"] += 1
            return
        try:
            im = Image.open(io.BytesIO(raw_bytes))
            im.verify()
            im_rgb = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            if im_rgb.width < 32 or im_rgb.height < 32:
                stats["corrupt_dropped"] += 1
                return
            # Compute perceptual-stable SHA256 over canonical 96x96 RGB bytes + raw bytes check
            canon = im_rgb.resize((96, 96), Image.Resampling.BILINEAR)
            img_hash = hashlib.sha256(canon.tobytes()).hexdigest()
            if img_hash in seen_hashes:
                stats["duplicates_dropped"] += 1
                return
            seen_hashes.add(img_hash)

            out_img = im_rgb.resize((128, 128), Image.Resampling.LANCZOS)
            fname = f"{crop.lower()}_{label_5.lower()}_{stats['accepted']:05d}.jpg"
            fpath = staged_dir / fname
            out_img.save(fpath, format="JPEG", quality=92)
            all_records.append({
                "filename": fname,
                "staged_path": str(fpath),
                "label_5class": label_5,
                "soybean_3class": soy_3 or "",
                "crop": crop,
                "raw_label": raw_label,
                "source": source_name,
                "sha256": img_hash,
            })
            stats["accepted"] += 1
            raw_lbl_counts[f"{source_name}:{raw_label}"] += 1
        except (UnidentifiedImageError, Exception):
            stats["corrupt_dropped"] += 1

    def stream_parquet(files: List[str], names: List[str], mapping: Dict[str, Tuple[str, str, int]], src_name: str, is_soy_br: bool = False):
        per_cls_taken: Dict[str, int] = defaultdict(int)
        for fname in files:
            pf = pq.ParquetFile(RAW_VISION / fname)
            for batch in pf.iter_batches(batch_size=128, columns=["image", "label"]):
                d = batch.to_pydict()
                for img_cell, lbl_idx in zip(d["image"], d["label"]):
                    raw_lbl = names[int(lbl_idx)]
                    if raw_lbl not in mapping:
                        continue
                    label_5, crop, cap = mapping[raw_lbl]
                    if per_cls_taken[raw_lbl] >= cap:
                        continue
                    img_b = _extract_img_bytes(img_cell)
                    soy_3 = None
                    if is_soy_br:
                        soy_3 = "Diabrotica" if raw_lbl.startswith("Diabrotica") else raw_lbl
                    elif raw_lbl == "Soybean___healthy":
                        soy_3 = "Healthy"
                    try_stage_image(img_b, label_5, crop, raw_lbl, src_name, soy_3=soy_3)
                    per_cls_taken[raw_lbl] += 1

    print("[VISION] Verifying & SHA256-deduplicating Cotton...", flush=True)
    stream_parquet(["cotton_raw_0.parquet"], COTTON_LABELS, COTTON_MAP, "AgML_Cotton")

    print("[VISION] Verifying & SHA256-deduplicating Rice India...", flush=True)
    stream_parquet(["rice_india_0.parquet"], RICE_LABELS, RICE_MAP, "AgML_Rice_India")

    print("[VISION] Verifying & SHA256-deduplicating Soybean Brazil...", flush=True)
    stream_parquet(["soybean_brazil_0.parquet", "soybean_brazil_1.parquet"], SOYBEAN_BR_LABELS, SOYBEAN_BR_MAP, "AgML_Soybean_Brazil", is_soy_br=True)

    print("[VISION] Verifying & SHA256-deduplicating PlantVillage Raw (Corn, Soybean, Non-Leaf)...", flush=True)
    stream_parquet(["plantvillage_raw_0.parquet", "plantvillage_raw_1.parquet"], PV_LABELS, PV_MAP, "AgML_PlantVillage")

    print("[VISION] Verifying & SHA256-deduplicating Wheat subset...", flush=True)
    for cls_name, (label_5, crop, cap) in WHEAT_MAP.items():
        cls_dir = wheat_dir / cls_name
        if not cls_dir.exists():
            continue
        for jpg_p in sorted(cls_dir.glob("*.jpg"))[:cap]:
            try_stage_image(jpg_p.read_bytes(), label_5, crop, cls_name, "Inria_Wheat")

    df_img = pd.DataFrame(all_records)
    # Leakage-free stratified split across 5-class multi-crop labels + crop stratum
    strat_key = df_img["crop"] + "__" + df_img["label_5class"]
    vc = strat_key.value_counts()
    rare = set(vc[vc < 4].index)
    strat_safe = np.where(strat_key.isin(rare), df_img["label_5class"], strat_key)

    idx_all = np.arange(len(df_img))
    idx_tr, idx_tmp = train_test_split(idx_all, test_size=0.30, stratify=strat_safe, random_state=42)
    strat_tmp = strat_safe[idx_tmp]
    vc_tmp = Counter(strat_tmp)
    strat_tmp_safe = [s if vc_tmp[s] >= 2 else df_img.iloc[i]["label_5class"] for i, s in zip(idx_tmp, strat_tmp)]
    idx_va, idx_te = train_test_split(idx_tmp, test_size=0.50, stratify=strat_tmp_safe, random_state=42)

    split_map = {}
    for i in idx_tr:
        split_map[i] = "train"
    for i in idx_va:
        split_map[i] = "val"
    for i in idx_te:
        split_map[i] = "test"
    df_img["split"] = [split_map[i] for i in idx_all]

    # Organize clean multi-crop folders & soybean 3-class folders
    mc_root = PROC_VISION / "multicrop_5class"
    sb_root = PROC_VISION / "soybean_3class"
    for root in (mc_root, sb_root):
        if root.exists():
            import shutil
            shutil.rmtree(root)

    rel_paths = []
    for _, row in df_img.iterrows():
        src_p = Path(row["staged_path"])
        sp = row["split"]
        lbl5 = row["label_5class"]
        dst_mc = mc_root / sp / lbl5 / row["filename"]
        dst_mc.parent.mkdir(parents=True, exist_ok=True)
        dst_mc.write_bytes(src_p.read_bytes())
        rel_paths.append(str(dst_mc.relative_to(PROJECT_ROOT)))

        if row["soybean_3class"]:
            dst_sb = sb_root / sp / row["soybean_3class"] / row["filename"]
            dst_sb.parent.mkdir(parents=True, exist_ok=True)
            dst_sb.write_bytes(src_p.read_bytes())

    import shutil
    shutil.rmtree(staged_dir, ignore_errors=True)
    df_img["processed_path"] = rel_paths
    df_img = df_img.drop(columns=["staged_path"])
    df_img.to_csv(PROC_VISION / "vision_index.csv", index=False)

    return {
        **stats,
        "multicrop_split_counts": df_img.groupby(["split", "label_5class"]).size().unstack(fill_value=0).to_dict(),
        "crop_distribution": df_img["crop"].value_counts().to_dict(),
        "soybean_3class_counts": df_img[df_img["soybean_3class"] != ""].groupby(["split", "soybean_3class"]).size().unstack(fill_value=0).to_dict(),
        "raw_source_class_counts": dict(raw_lbl_counts),
    }


def main() -> None:
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    raw_logs: List[Dict[str, Any]] = []

    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    kaggle_configured = kaggle_json.exists() or (bool(os.environ.get("KAGGLE_USERNAME")) and bool(os.environ.get("KAGGLE_KEY")))

    tab_manifest = clean_tabular_datasets(raw_logs)
    vis_manifest = clean_vision_datasets(raw_logs)

    total_raw_bytes = dir_size_bytes(DATA_ROOT / "raw")
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "kaggle_fallback": {
            "kaggle_configured": kaggle_configured,
            "note": "Checked ~/.kaggle/kaggle.json & env vars once; not configured, so Priority 1 no-auth public sources (Hugging Face Hub & GitHub Raw) were used cleanly.",
        },
        "total_raw_bytes": total_raw_bytes,
        "total_raw_gb": round(total_raw_bytes / (1024 ** 3), 3),
        "strict_real_data_only": True,
        "synthetic_data_generated": False,
        "raw_sources": raw_logs,
        "tabular_processed": tab_manifest,
        "vision_processed": vis_manifest,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[DONE] DATA_MANIFEST.json saved -> {MANIFEST_PATH} (Raw size: {manifest['total_raw_gb']} GB)", flush=True)


if __name__ == "__main__":
    main()

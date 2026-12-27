"""
ml_service.py — Independent Tabular Random Forest & Vision CNN Inference Engines.

- Tabular Engine: loads `saved_models/rf_crop_model.pkl` & `saved_models/soil_scaler.pkl`
  to rank Top-3 Kharif or Rabi crops for Madhya Pradesh farms.
- Vision Engine: loads `saved_models/soybean_cnn.keras` (3-class CNN) and enforces
  the Confidence Threshold Gate (tau = 0.60) + image quality check so blurry or
  low-light photos return an Uncertain Prediction retake prompt.
"""

import json
import re
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

import joblib
import numpy as np
from PIL import Image

from backend.regional_data import (
    CROP_CATALOG,
    DISTRICT_PROFILES,
    IDEAL_CROP_NPK,
    calculate_npk_dosage,
    resolve_crop_key,
)

CORE_MP_CROPS = {"Soybean", "Maize", "Pigeon Pea", "Wheat", "Chickpea", "Mustard"}

SAVED_MODELS_DIR = Path(__file__).resolve().parent.parent / "saved_models"
RF_MODEL_PATH = SAVED_MODELS_DIR / "rf_crop_model.pkl"
SCALER_PATH = SAVED_MODELS_DIR / "soil_scaler.pkl"
ALL_MODELS_PATH = SAVED_MODELS_DIR / "all_crop_models.pkl"
GLOBAL_MODELS_PATH = SAVED_MODELS_DIR / "global_crop_models.pkl"
BENCHMARK_PATH = SAVED_MODELS_DIR / "model_benchmark.json"
CNN_MODEL_PATH = SAVED_MODELS_DIR / "soybean_cnn.keras"
MULTI_CNN_MODEL_PATH = SAVED_MODELS_DIR / "multi_crop_cnn.keras"

CONFIDENCE_THRESHOLD = 0.60

DISEASE_CLASSES = ["Healthy", "Caterpillar", "Diabrotica"]
MULTI_PATHOLOGY_CLASSES = ["Healthy", "Chewing_Pest", "Fungal_Rust_Blight", "Spot_Vector_Damage"]

MULTI_CROP_PATHOLOGY_MAP: Dict[str, Dict[str, Dict[str, Any]]] = {
    "Wheat": {
        "Healthy": {
            "detectedClass": "Healthy Wheat Leaf (No Rust / Blight Detected)",
            "severity": "None",
            "organicAdvisory": ["Continue weekly field scouting during tillering and booting stages.", "Maintain balanced irrigation at CRI (21 DAS) and flowering stages."],
            "chemicalAdvisory": ["No fungicide spray required."],
        },
        "Chewing_Pest": {
            "detectedClass": "Wheat Armyworm / Foliage Feeder Damage",
            "severity": "Moderate",
            "organicAdvisory": ["Install 10 bird perches/ha and spray Neem Seed Kernel Extract (NSKE 5%).", "Avoid excessive nitrogen top dressing which attracts foliage feeders."],
            "chemicalAdvisory": ["If >10% foliage damage, spray Chlorpyrifos 20% EC @ 2 ml/L or Quinalphos 25% EC @ 2 ml/L water."],
        },
        "Fungal_Rust_Blight": {
            "detectedClass": "Wheat Yellow / Brown Rust (गेरुआ रोग) / Leaf Blight",
            "severity": "High",
            "organicAdvisory": ["Remove severely infected lower leaves early and avoid overhead irrigation.", "Spray Trichoderma viride bio-fungicide @ 5 g/L preventively."],
            "chemicalAdvisory": ["Spray Propiconazole 25% EC (Tilt) @ 1 ml/L or Tebuconazole 25.9% EC @ 1 ml/L water immediately."],
        },
        "Spot_Vector_Damage": {
            "detectedClass": "Wheat Spot Blotch / Aphid-Borne Leaf Spot",
            "severity": "Moderate",
            "organicAdvisory": ["Spray Neem Oil (1500 ppm) @ 3 ml/L + Azadirachtin on leaf undersides.", "Conserve natural ladybird beetle predators."],
            "chemicalAdvisory": ["Spray Imidacloprid 17.8% SL @ 0.5 ml/L (for aphids) or Mancozeb 75% WP @ 2.5 g/L."],
        },
    },
    "Maize": {
        "Healthy": {
            "detectedClass": "Healthy Maize Leaf (No Blight / Armyworm)",
            "severity": "None",
            "organicAdvisory": ["Maintain clean bunds and monitor central whorl every 5 days."],
            "chemicalAdvisory": ["No chemical spray needed."],
        },
        "Chewing_Pest": {
            "detectedClass": "Maize Fall Armyworm (फॉल आर्मीवर्म) Whorl Damage",
            "severity": "High",
            "organicAdvisory": ["Apply dry sand + lime (9:1) or Neem Oil 1500 ppm @ 5 ml/L directly into the whorl.", "Install 8 pheromone traps/ha."],
            "chemicalAdvisory": ["Spray Emamectin Benzoate 5% SG @ 0.4 g/L or Spinetoram 11.7% SC @ 0.5 ml/L into the whorl."],
        },
        "Fungal_Rust_Blight": {
            "detectedClass": "Maize Northern Corn Leaf Blight (Turcicum Blight)",
            "severity": "Moderate-High",
            "organicAdvisory": ["Ensure proper field drainage and remove infected lower leaves.", "Spray Pseudomonas fluorescens @ 5 g/L."],
            "chemicalAdvisory": ["Spray Azoxystrobin 18.2% + Difenoconazole 11.4% SC @ 1 ml/L or Mancozeb @ 2.5 g/L."],
        },
        "Spot_Vector_Damage": {
            "detectedClass": "Maize Maydis Leaf Spot / Stem Borer Shot-Holes",
            "severity": "Moderate",
            "organicAdvisory": ["Install Trichogramma cards @ 50,000 eggs/ha at 30 DAS."],
            "chemicalAdvisory": ["Spray Chlorantraniliprole 18.5% SC @ 0.3 ml/L water."],
        },
    },
    "Rice": {
        "Healthy": {
            "detectedClass": "Healthy Rice Leaf (No Blast / Brown Spot)",
            "severity": "None",
            "organicAdvisory": ["Maintain 2-5 cm standing water and balanced split nitrogen."],
            "chemicalAdvisory": ["No chemical spray needed."],
        },
        "Chewing_Pest": {
            "detectedClass": "Rice Leaf Folder / Caseworm Damage",
            "severity": "Moderate",
            "organicAdvisory": ["Run a rope across flooded paddy to dislodge larvae; spray Neem Oil @ 3 ml/L."],
            "chemicalAdvisory": ["Spray Cartap Hydrochloride 50% SP @ 1 g/L water."],
        },
        "Fungal_Rust_Blight": {
            "detectedClass": "Rice Blast / Bacterial Leaf Blight (झुलसा रोग)",
            "severity": "High",
            "organicAdvisory": ["Drain excess water temporarily and avoid heavy urea top-dressing.", "Spray Pseudomonas fluorescens @ 5 g/L."],
            "chemicalAdvisory": ["For Blast: Tricyclazole 75% WP @ 0.6 g/L. For Bacterial Blight: Streptocycline 0.1 g + Copper Oxychloride 2.5 g/L."],
        },
        "Spot_Vector_Damage": {
            "detectedClass": "Rice Brown Spot / Hispa Beetle Damage",
            "severity": "Moderate",
            "organicAdvisory": ["Correct Potassium/Zinc deficiency and apply NSKE 5% spray."],
            "chemicalAdvisory": ["Spray Hexaconazole 5% EC @ 2 ml/L or Propiconazole 25% EC @ 1 ml/L."],
        },
    },
    "Chickpea": {
        "Healthy": {
            "detectedClass": "Healthy Chickpea Foliage (No Blight / Pod Borer)",
            "severity": "None",
            "organicAdvisory": ["Install T-shaped bird perches (20/ha) for natural pod borer control."],
            "chemicalAdvisory": ["No chemical spray needed."],
        },
        "Chewing_Pest": {
            "detectedClass": "Chickpea Gram Pod Borer (Helicoverpa) Defoliation",
            "severity": "High",
            "organicAdvisory": ["Spray HaNPV (250 LE/ha) or Neem Oil 1500 ppm @ 3 ml/L in evening.", "Install 5 pheromone traps/ha."],
            "chemicalAdvisory": ["Spray Emamectin Benzoate 5% SG @ 0.4 g/L or Indoxacarb 14.5% SC @ 1 ml/L."],
        },
        "Fungal_Rust_Blight": {
            "detectedClass": "Chickpea Ascochyta Blight / Rust",
            "severity": "High",
            "organicAdvisory": ["Avoid excess irrigation during cloudy weather; uproot severely wilted plants."],
            "chemicalAdvisory": ["Spray Carbendazim 12% + Mancozeb 63% WP @ 2 g/L or Chlorothalonil @ 2 g/L."],
        },
        "Spot_Vector_Damage": {
            "detectedClass": "Chickpea Leaf Spot / Stunt Vector Damage",
            "severity": "Moderate",
            "organicAdvisory": ["Spray Azadirachtin 3000 ppm @ 2 ml/L to deter sap-sucking vectors."],
            "chemicalAdvisory": ["Spray Thiamethoxam 25% WG @ 0.25 g/L + Mancozeb @ 2 g/L."],
        },
    },
    "Mustard": {
        "Healthy": {
            "detectedClass": "Healthy Mustard Leaf (No White Rust / Alternaria)",
            "severity": "None",
            "organicAdvisory": ["Monitor flower buds regularly for painted bug and mustard aphid."],
            "chemicalAdvisory": ["No chemical spray needed."],
        },
        "Chewing_Pest": {
            "detectedClass": "Mustard Sawfly / Painted Bug Leaf Feeding",
            "severity": "Moderate",
            "organicAdvisory": ["Spray NSKE 5% or Beauveria bassiana @ 5 g/L water."],
            "chemicalAdvisory": ["Spray Malathion 50% EC @ 1.5 ml/L water."],
        },
        "Fungal_Rust_Blight": {
            "detectedClass": "Mustard White Rust / Alternaria Blight",
            "severity": "High",
            "organicAdvisory": ["Remove lower infected leaves early; ensure wide row spacing airflow."],
            "chemicalAdvisory": ["Spray Metalaxyl 8% + Mancozeb 64% WP (Ridomil Gold) @ 2 g/L at 10-day intervals."],
        },
        "Spot_Vector_Damage": {
            "detectedClass": "Mustard Alternaria Concentric Spot / Aphid Injury",
            "severity": "Moderate",
            "organicAdvisory": ["Install yellow sticky traps (10/acre) and spray Neem Oil @ 3 ml/L."],
            "chemicalAdvisory": ["Spray Imidacloprid 17.8% SL @ 0.4 ml/L + Mancozeb @ 2 g/L."],
        },
    },
    "Pigeon Pea": {
        "Healthy": {
            "detectedClass": "Healthy Pigeon Pea (Arhar) Leaf",
            "severity": "None",
            "organicAdvisory": ["Maintain inter-row weeding and monitor bud stage for pod fly."],
            "chemicalAdvisory": ["No chemical spray needed."],
        },
        "Chewing_Pest": {
            "detectedClass": "Pigeon Pea Plume Moth / Pod Borer Leaf Feeding",
            "severity": "Moderate-High",
            "organicAdvisory": ["Spray Bacillus thuringiensis (Bt) @ 1 kg/ha or NSKE 5%."],
            "chemicalAdvisory": ["Spray Chlorantraniliprole 18.5% SC @ 0.3 ml/L water."],
        },
        "Fungal_Rust_Blight": {
            "detectedClass": "Pigeon Pea Phytophthora Blight / Cercospora Leaf Blight",
            "severity": "High",
            "organicAdvisory": ["Prevent waterlogging around stem base; apply Trichoderma drench."],
            "chemicalAdvisory": ["Spray Metalaxyl + Mancozeb @ 2 g/L or Carbendazim @ 1 g/L."],
        },
        "Spot_Vector_Damage": {
            "detectedClass": "Pigeon Pea Sterility Mosaic / Leaf Beetle Spot",
            "severity": "Moderate-High",
            "organicAdvisory": ["Rogue out mosaic-infected plants and spray Neem Oil @ 3 ml/L for eriophyid mite control."],
            "chemicalAdvisory": ["Spray Fenazaquin 10% EC @ 1.5 ml/L or Spiromesifen @ 1 ml/L."],
        },
    },
    "Cotton": {
        "Healthy": {
            "detectedClass": "Healthy Cotton Leaf (No Leaf Curl / Bollworm)",
            "severity": "None",
            "organicAdvisory": ["Install 10 yellow sticky traps/acre for whitefly surveillance."],
            "chemicalAdvisory": ["No chemical spray needed."],
        },
        "Chewing_Pest": {
            "detectedClass": "Cotton Leafworm / Spotted Bollworm Foliage Damage",
            "severity": "High",
            "organicAdvisory": ["Spray Neem Oil 1500 ppm @ 3 ml/L and deploy pheromone traps (8/ha)."],
            "chemicalAdvisory": ["Spray Profenofos 50% EC @ 2 ml/L or Emamectin Benzoate 5% SG @ 0.4 g/L."],
        },
        "Fungal_Rust_Blight": {
            "detectedClass": "Cotton Alternaria Leaf Blight / Grey Mildew",
            "severity": "Moderate",
            "organicAdvisory": ["Avoid excessive nitrogen and dense canopy moisture."],
            "chemicalAdvisory": ["Spray Copper Oxychloride 50% WP @ 2.5 g/L or Propiconazole @ 1 ml/L."],
        },
        "Spot_Vector_Damage": {
            "detectedClass": "Cotton Leaf Curl / Whitefly & Jassid Spot Injury",
            "severity": "High",
            "organicAdvisory": ["Spray Verticillium lecanii @ 5 g/L + Neem Oil on leaf undersides."],
            "chemicalAdvisory": ["Spray Flonicamid 50% WG @ 0.3 g/L or Diafenthiuron 50% WP @ 1 g/L."],
        },
    },
}

DISEASE_ADVISORY: Dict[str, Dict[str, Any]] = {
    "Healthy": {
        "detectedClass": "Healthy Leaf (No Disease / Pest Detected)",
        "severity": "None",
        "organicAdvisory": [
            "No pesticide spray needed — continue regular weekly field scouting.",
            "Maintain balanced soil moisture and apply foliar Neem Seed Kernel Extract (NSKE 5%) preventively every 20 days.",
        ],
        "chemicalAdvisory": [
            "Zero chemical application advised. Avoid unnecessary sprays to preserve beneficial ladybird beetles.",
        ],
    },
    "Caterpillar": {
        "detectedClass": "Spodoptera / Leaf-Eating Caterpillar Damage",
        "severity": "Moderate-High",
        "organicAdvisory": [
            "Install 5 pheromone traps/ha and bird perches (15/ha) across the plot immediately.",
            "Spray Bacillus thuringiensis (Bt) @ 1 kg/ha or Neem Oil (1500 ppm) @ 3 ml/L water during evening hours.",
        ],
        "chemicalAdvisory": [
            "If > 10% defoliation persists, spray Emamectin Benzoate 5% SG @ 0.4 g/L or Chlorantraniliprole 18.5% SC @ 0.3 ml/L water.",
            "Observe a 14-day pre-harvest safety interval before picking.",
        ],
    },
    "Diabrotica": {
        "detectedClass": "Diabrotica speciosa (Leaf Beetle) Shot-Hole Damage",
        "severity": "Moderate",
        "organicAdvisory": [
            "Use yellow sticky traps (10/acre) along plot borders to trap adult beetles.",
            "Apply Beauveria bassiana bio-insecticide @ 5 g/L or Azadirachtin 3000 ppm @ 2 ml/L water.",
        ],
        "chemicalAdvisory": [
            "If beetle count exceeds 4 per plant, spray Lambda-cyhalothrin 5% EC @ 1 ml/L or Thiamethoxam 25% WG @ 0.25 g/L.",
            "Spray in the early morning when beetles are active on upper foliage.",
        ],
    },
}

SAMPLE_LEAF_SCENARIOS: Dict[str, Dict[str, Any]] = {
    "healthy": {"class_key": "Healthy", "title": "Healthy Soybean Leaf", "confidence": 0.94},
    "caterpillar": {"class_key": "Caterpillar", "title": "Caterpillar Damage", "confidence": 0.88},
    "diabrotica": {"class_key": "Diabrotica", "title": "Diabrotica speciosa Beetle Damage", "confidence": 0.84},
    "blurry": {"class_key": "Uncertain", "title": "Blurry / Low-Light Photo", "confidence": 0.42},
}


class KrishiMLService:
    """Lazy-loading singleton wrapper for RF Crop Recommender and Soybean Leaf CNN."""

    def __init__(self) -> None:
        self._rf_bundle: Optional[Dict[str, Any]] = None
        self._scaler = None
        self._all_bundle: Optional[Dict[str, Any]] = None
        self._global_bundle: Optional[Dict[str, Any]] = None
        self._benchmark_cache: Optional[Dict[str, Any]] = None
        self._cnn_model = None
        self._multi_cnn_model = None

    def load_tabular_artifacts(self) -> None:
        if self._rf_bundle is None or self._scaler is None:
            if not RF_MODEL_PATH.exists() or not SCALER_PATH.exists():
                raise FileNotFoundError(
                    "RF artifacts missing. Run `python ml_training/generate_and_train_rf.py` first."
                )
            self._rf_bundle = joblib.load(RF_MODEL_PATH)
            self._scaler = joblib.load(SCALER_PATH)
        if self._all_bundle is None and ALL_MODELS_PATH.exists():
            self._all_bundle = joblib.load(ALL_MODELS_PATH)
        if self._global_bundle is None and GLOBAL_MODELS_PATH.exists():
            self._global_bundle = joblib.load(GLOBAL_MODELS_PATH)

    def get_model_benchmark(self) -> Dict[str, Any]:
        if self._benchmark_cache is None:
            if BENCHMARK_PATH.exists():
                self._benchmark_cache = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
            else:
                self._benchmark_cache = {"datasets": {}, "mp_regional_benchmark": [], "unified_global_benchmark": []}
        return self._benchmark_cache

    def _explain_crop_features(
        self,
        soil_profile: Dict[str, Any],
        crop_short_name: str,
        temp: float,
        rainfall: float,
    ) -> List[Dict[str, Any]]:
        """Compute local XAI feature contributions (SHAP-style directional impact)."""
        ideal = IDEAL_CROP_NPK.get(crop_short_name, {"N": 60.0, "P": 50.0, "K": 40.0, "ideal_ph": 6.8})
        ph_diff = abs(float(soil_profile["pH"]) - ideal["ideal_ph"])
        ph_score = round(max(-0.25, 0.30 - ph_diff * 0.14), 2)

        n_val = float(soil_profile["N"])
        n_score = round(0.26 if n_val >= 160 else (0.14 if n_val >= 80 else -0.08), 2)

        p_val = float(soil_profile["P"])
        p_score = round(0.20 if p_val >= 20 else -0.05, 2)

        k_val = float(soil_profile["K"])
        k_score = round(0.18 if k_val >= 180 else 0.08, 2)

        rain_score = round(0.22 if (soil_profile["season"] == "Kharif" and rainfall >= 500) or (soil_profile["season"] == "Rabi" and rainfall <= 150) else 0.06, 2)

        return [
            {"feature": "Soil pH", "value": soil_profile["pH"], "impact": f"{ph_score:+.2f}", "note": f"pH {soil_profile['pH']} vs ideal {ideal['ideal_ph']}"},
            {"feature": "Nitrogen (N)", "value": n_val, "impact": f"{n_score:+.2f}", "note": f"{n_val} kg/ha availability"},
            {"feature": "Phosphorus (P)", "value": p_val, "impact": f"{p_score:+.2f}", "note": f"{p_val} kg/ha root nutrient"},
            {"feature": "Potassium (K)", "value": k_val, "impact": f"{k_score:+.2f}", "note": f"{k_val} kg/ha vigor support"},
            {"feature": "Seasonal Rainfall", "value": rainfall, "impact": f"{rain_score:+.2f}", "note": f"{soil_profile['season']} climate ({temp}°C)"},
        ]

    @staticmethod
    def parse_shc_text_fallback(raw_text: str, base_est: Dict[str, Any]) -> Dict[str, Any]:
        """Regex/fuzzy parser for noisy Soil Health Card OCR text."""
        text = raw_text or ""
        patterns = {
            "N": r"(?:nitrogen|\bN\b)\s*[:=\-]?\s*(\d+(?:\.\d+)?)",
            "P": r"(?:phosphorus|\bP\b)\s*[:=\-]?\s*(\d+(?:\.\d+)?)",
            "K": r"(?:potassium|\bK\b)\s*[:=\-]?\s*(\d+(?:\.\d+)?)",
            "pH": r"(?:\bpH\b)\s*[:=\-]?\s*(\d+(?:\.\d+)?)",
        }
        extracted = {
            "N": round(base_est["N"] + 12, 1),
            "P": round(base_est["P"] + 3, 1),
            "K": round(base_est["K"] - 10, 1),
            "pH": base_est["pH"],
        }
        matched_fields = []
        for field, pat in patterns.items():
            m = re.search(pat, text, flags=re.IGNORECASE)
            if m:
                extracted[field] = round(float(m.group(1)), 2)
                matched_fields.append(field)
        return {"extracted": extracted, "matchedFields": matched_fields}

    def load_cnn_artifact(self) -> None:
        if self._cnn_model is None:
            if not CNN_MODEL_PATH.exists():
                raise FileNotFoundError(
                    "CNN artifact missing. Run `python ml_training/build_cnn_model.py` first."
                )
            import os

            os.environ.setdefault("KERAS_HOME", str(SAVED_MODELS_DIR / ".keras"))
            import tensorflow as tf  # Local import keeps startup modular

            self._cnn_model = tf.keras.models.load_model(CNN_MODEL_PATH)
        if self._multi_cnn_model is None and MULTI_CNN_MODEL_PATH.exists():
            import os
            os.environ.setdefault("KERAS_HOME", str(SAVED_MODELS_DIR / ".keras"))
            import tensorflow as tf
            self._multi_cnn_model = tf.keras.models.load_model(MULTI_CNN_MODEL_PATH)

    def _build_crop_card_payload(
        self,
        crop_key: str,
        confidence: int,
        raw_p: float,
        soil_profile: Dict[str, Any],
        temp: float,
        rainfall: float,
        consensus_votes: Dict[str, int],
        total_models_voted: int,
        source_tag: str = "MP Core ML",
        zone_match: bool = False,
    ) -> Dict[str, Any]:
        meta = CROP_CATALOG[crop_key]
        yield_adj = meta["baseYieldQtlPerHa"] * (0.92 + (confidence - 70) * 0.004)
        revenue = round(yield_adj * meta["basePricePerQtl"])
        net_profit = revenue - meta["costPerHa"]
        return {
            **meta,
            "confidence": confidence,
            "modelProbability": round(raw_p, 4),
            "modelVotes": consensus_votes.get(crop_key, 0),
            "totalModels": total_models_voted,
            "sourceTag": source_tag,
            "zoneMatch": zone_match,
            "estimatedCostPerHa": meta["costPerHa"],
            "estimatedRevenuePerHa": revenue,
            "estimatedNetProfitPerHa": net_profit,
            "featureContributions": self._explain_crop_features(soil_profile, crop_key, temp, rainfall),
            "fertilizerDosage": calculate_npk_dosage(
                soil_profile["N"], soil_profile["P"], soil_profile["K"], crop_key, soil_profile.get("plotArea", 1.0)
            ),
        }

    def recommend_top3_crops(self, soil_profile: Dict[str, Any], model_key: str = "ensemble") -> Dict[str, Any]:
        """Predict Top-3 primary crops + Top-10 diverse regional/global crops using MP + Global ML ensembles."""
        t0 = time.perf_counter()
        self.load_tabular_artifacts()

        district = soil_profile["district"]
        season = soil_profile["season"]
        irrigation = soil_profile["irrigation"]
        crop_goal = str(soil_profile.get("cropGoal", "All") or "All")
        include_all_seasons = bool(soil_profile.get("includeAllSeasons", False))

        prof = DISTRICT_PROFILES.get(district, DISTRICT_PROFILES["Indore"])
        zone_name = prof.get("region", "Malwa Plateau")
        temp = prof["avg_temp_c"].get(season, prof["avg_temp_c"]["Kharif"])
        humidity = prof["avg_humidity"].get(season, prof["avg_humidity"]["Kharif"])
        rainfall = prof["avg_rainfall_mm"].get(season, prof["avg_rainfall_mm"]["Kharif"])

        numeric_feats = np.array(
            [[soil_profile["N"], soil_profile["P"], soil_profile["K"], soil_profile["pH"], temp, humidity, rainfall]],
            dtype=np.float64,
        )

        # Use multi-model bundle if available; otherwise fall back to single RF bundle
        if self._all_bundle is not None:
            models_dict = self._all_bundle["models"]
            selected_key = model_key if model_key in models_dict else "ensemble"
            model = models_dict[selected_key]
            scaler = self._all_bundle["scaler"]
            district_encoder = self._all_bundle["district_encoder"]
            season_encoder = self._all_bundle["season_encoder"]
            irrigation_encoder = self._all_bundle["irrigation_encoder"]
            classes = list(self._all_bundle["classes"])
        else:
            selected_key = "random_forest"
            model = self._rf_bundle["model"]
            scaler = self._scaler
            district_encoder = self._rf_bundle["district_encoder"]
            season_encoder = self._rf_bundle["season_encoder"]
            irrigation_encoder = self._rf_bundle["irrigation_encoder"]
            classes = list(model.classes_)

        known_districts = set(district_encoder.classes_)
        if district in known_districts:
            enc_district = district
        else:
            zone_proxy = {
                "Malwa Plateau": "Indore",
                "Vindhya Plateau": "Sehore",
                "Gird / Chambal": "Guna",
                "Nimar & Narmada Valley": "Indore",
                "Mahakoshal / Kymore": "Bhopal",
                "Bundelkhand": "Guna",
                "Baghelkhand": "Bhopal",
            }
            enc_district = zone_proxy.get(zone_name, "Indore")
        dist_code = int(district_encoder.transform([enc_district])[0])
        enc_season = season if season in set(season_encoder.classes_) else "Kharif"
        seas_code = int(season_encoder.transform([enc_season])[0])
        irrig_val = irrigation if irrigation in set(irrigation_encoder.classes_) else "Tubewell"
        irrig_code = int(irrigation_encoder.transform([irrig_val])[0])

        scaled_numeric = scaler.transform(numeric_feats)
        full_features = np.hstack([scaled_numeric, np.array([[dist_code, seas_code, irrig_code]])])

        probs = model.predict_proba(full_features)[0]
        prob_by_crop = {cls_name: float(p) for cls_name, p in zip(classes, probs)}

        # Domain-normalized Kaggle/Global 25-Crop probabilities (bridges SHC kg/ha vs Kaggle dose scale)
        global_prob_by_crop: Dict[str, float] = {}
        global_top3: List[Dict[str, Any]] = []
        if self._global_bundle is not None:
            g_models = self._global_bundle["models"]
            g_model = g_models.get(selected_key, g_models.get("ensemble"))
            g_classes = list(self._global_bundle["classes"])
            norm_n = float(np.clip(soil_profile["N"] * 0.42, 5.0, 140.0))
            norm_p = float(np.clip(soil_profile["P"] * 1.55, 5.0, 140.0))
            norm_k = float(np.clip(soil_profile["K"] * 0.25, 5.0, 200.0))
            rain_scale = 0.24 if season == "Kharif" else (1.15 if season == "Rabi" else 1.45)
            norm_rain = float(np.clip(rainfall * rain_scale, 25.0, 285.0))
            g_feats = np.array(
                [[norm_n, norm_p, norm_k, soil_profile["pH"], temp, humidity, norm_rain]],
                dtype=np.float64,
            )
            g_scaled = self._global_bundle["scaler"].transform(g_feats)
            g_probs = g_model.predict_proba(g_scaled)[0]
            global_prob_by_crop = {cls_name: float(pv) for cls_name, pv in zip(g_classes, g_probs)}

            # Filter global top-3 cleanly to practical MP/catalog crops so every pill is selectable
            mp_relevant_global = [
                (g_classes[i], float(g_probs[i]))
                for i in np.argsort(g_probs)[::-1]
                if g_classes[i] in CROP_CATALOG
            ]
            if len(mp_relevant_global) < 3:
                seen_g = {c for c, _ in mp_relevant_global}
                for i in np.argsort(g_probs)[::-1]:
                    if g_classes[i] not in seen_g and float(g_probs[i]) > 0.04:
                        mp_relevant_global.append((g_classes[i], float(g_probs[i])))
                        if len(mp_relevant_global) >= 3:
                            break
            for crop_label, gp in mp_relevant_global[:3]:
                cat_meta = CROP_CATALOG.get(crop_label)
                global_top3.append(
                    {
                        "crop": crop_label,
                        "cropId": cat_meta["id"] if cat_meta else None,
                        "confidence": round(max(12.0, min(98.0, gp * 100 if gp >= 0.12 else 45.0 + gp * 380)), 1),
                    }
                )

        # 1. Core Top-3 MP Recommendations (backwards compatible with Top-3 API schema)
        core_season_crops = [
            k for k, meta in CROP_CATALOG.items() if k in CORE_MP_CROPS and meta["season"] == season
        ]
        if not core_season_crops:
            # For Zaid season, surface Zaid-ready crops cleanly in top-3 slot too
            core_season_crops = [
                k for k, meta in CROP_CATALOG.items()
                if meta["season"] == season or season in meta.get("altSeasons", [])
            ][:6]

        raw_scores = [(k, prob_by_crop.get(k, global_prob_by_crop.get(k, 0.05))) for k in core_season_crops]
        total_season_prob = sum(p for _, p in raw_scores) or 1.0

        consensus_votes: Dict[str, int] = {}
        total_models_voted = 1
        if self._all_bundle is not None:
            all_models = self._all_bundle["models"]
            total_models_voted = len(all_models)
            vote_pool = [k for k in CORE_MP_CROPS if CROP_CATALOG[k]["season"] == enc_season] or core_season_crops
            for m_obj in all_models.values():
                m_probs = m_obj.predict_proba(full_features)[0]
                m_map = {c: float(pv) for c, pv in zip(classes, m_probs)}
                best_season_crop = max(vote_pool, key=lambda ck: m_map.get(ck, 0.0))
                consensus_votes[best_season_crop] = consensus_votes.get(best_season_crop, 0) + 1

        ranked: List[Dict[str, Any]] = []
        for crop_key, raw_p in sorted(raw_scores, key=lambda x: x[1], reverse=True)[:3]:
            rel_prob = raw_p / total_season_prob
            confidence = max(65, min(97, round(62 + rel_prob * 35)))
            ranked.append(
                self._build_crop_card_payload(
                    crop_key=crop_key,
                    confidence=confidence,
                    raw_p=raw_p,
                    soil_profile=soil_profile,
                    temp=temp,
                    rainfall=rainfall,
                    consensus_votes=consensus_votes,
                    total_models_voted=total_models_voted,
                    source_tag="MP Random Forest AI",
                    zone_match=zone_name in CROP_CATALOG[crop_key].get("preferredZones", []),
                )
            )

        # 2. Expanded Multi-Crop Discovery Ranking (All 22+ MP & Global Crops tailored by Soil, Zone, Irrigation & Goal)
        candidate_keys = []
        for ck, meta in CROP_CATALOG.items():
            is_in_season = meta["season"] == season or season in meta.get("altSeasons", [])
            is_horti_or_cash = meta.get("category") in ("Horticulture & Fruits", "Cash & Spices")
            if is_in_season:
                candidate_keys.append(ck)
            elif include_all_seasons and is_horti_or_cash:
                candidate_keys.append(ck)
            elif crop_goal != "All" and meta.get("category") == crop_goal and is_in_season:
                candidate_keys.append(ck)

        # Always blend zone-aligned diversification options if seasonal pool < 9
        if len(candidate_keys) < 9:
            for ck, meta in CROP_CATALOG.items():
                if ck not in candidate_keys and (season in meta.get("altSeasons", []) or meta.get("category") == "Horticulture & Fruits"):
                    candidate_keys.append(ck)

        expanded_scored: List[tuple] = []
        ph_val = float(soil_profile["pH"])
        n_val = float(soil_profile["N"])
        p_val = float(soil_profile["P"])
        k_val = float(soil_profile["K"])

        for ck in candidate_keys:
            meta = CROP_CATALOG[ck]
            ideal = IDEAL_CROP_NPK.get(ck, {"N": 60.0, "P": 50.0, "K": 40.0, "ideal_ph": 6.8})

            # Combine ML probability signal
            if ck in CORE_MP_CROPS and meta["season"] == season:
                ml_sig = 0.65 * (prob_by_crop.get(ck, 0.0) / total_season_prob) + 0.35 * global_prob_by_crop.get(ck, 0.1)
            else:
                ml_sig = 0.28 + 0.62 * min(0.85, global_prob_by_crop.get(ck, 0.08) * 1.8)

            # Zone affinity boost
            in_zone = zone_name in meta.get("preferredZones", [])
            zone_bonus = 0.18 if in_zone else 0.0

            # pH fit
            ph_lo, ph_hi = meta["idealPh"]
            if ph_lo <= ph_val <= ph_hi:
                ph_bonus = 0.11
            else:
                ph_bonus = -min(0.20, min(abs(ph_val - ph_lo), abs(ph_val - ph_hi)) * 0.12)

            # Water & irrigation fit
            w_need = meta["waterNeed"]
            irrig_bonus = 0.0
            if irrigation == "Rainfed":
                irrig_bonus = 0.15 if w_need == "Low" else (0.06 if w_need == "Low-Medium" else (-0.25 if w_need == "High" else -0.04))
            elif irrigation == "Drip":
                irrig_bonus = 0.17 if meta["category"] in ("Horticulture & Fruits", "Cash & Spices") or w_need != "Low" else 0.05
            elif irrigation in ("Canal", "Tubewell"):
                irrig_bonus = 0.12 if w_need in ("High", "Medium-High") else 0.05

            # Nutrient-specific agronomic fit (low-N legumes thrive; high-K favors cotton/banana/spices)
            nut_bonus = 0.0
            if ideal["N"] <= 35 and n_val < 185:
                nut_bonus += 0.12  # N-fixing legumes excel in low-N soils
            elif ideal["N"] >= 100 and n_val >= 200:
                nut_bonus += 0.10
            if ideal["K"] >= 50 and k_val >= 260:
                nut_bonus += 0.08
            if ideal["P"] >= 55 and p_val >= 28:
                nut_bonus += 0.07

            # Goal & season preference bonus
            goal_bonus = 0.18 if (crop_goal != "All" and meta.get("category") == crop_goal) else 0.0
            if meta["season"] == season:
                season_bonus = 0.14
            elif season in meta.get("altSeasons", []):
                season_bonus = 0.05
            else:
                season_bonus = -0.10

            score = ml_sig + zone_bonus + ph_bonus + irrig_bonus + nut_bonus + goal_bonus + season_bonus
            conf = max(58, min(97, round(56 + score * 42)))
            src = (
                "Core MP ML Model"
                if ck in CORE_MP_CROPS and meta["season"] == season
                else ("Global + MP Zone Fit" if in_zone else "Global 25-Crop Match")
            )
            expanded_scored.append((score, conf, ck, src, in_zone))

        expanded_scored.sort(key=lambda item: item[0], reverse=True)
        # Keep Top-3 Core ML IDs unified with their computed scores or append diverse options seamlessly
        top_by_id = {c["id"]: c for c in ranked}
        expanded_cards: List[Dict[str, Any]] = []
        for _, conf, ck, src, in_zone in expanded_scored[:12]:
            cid = CROP_CATALOG[ck]["id"]
            if cid in top_by_id:
                card = dict(top_by_id[cid])
                if crop_goal != "All" and card.get("category") == crop_goal:
                    card["confidence"] = max(card["confidence"], conf)
                expanded_cards.append(card)
            else:
                expanded_cards.append(
                    self._build_crop_card_payload(
                        crop_key=ck,
                        confidence=conf,
                        raw_p=global_prob_by_crop.get(ck, 0.25),
                        soil_profile=soil_profile,
                        temp=temp,
                        rainfall=rainfall,
                        consensus_votes=consensus_votes,
                        total_models_voted=total_models_voted,
                        source_tag=src,
                        zone_match=in_zone,
                    )
                )

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "season": season,
            "district": district,
            "region": zone_name,
            "selectedModel": selected_key,
            "totalModelsEvaluated": total_models_voted,
            "totalCatalogCrops": len(CROP_CATALOG),
            "latencyMs": latency_ms,
            "recommendations": ranked,
            "expandedRecommendations": expanded_cards,
            "globalTop3": global_top3,
        }

    def detect_leaf_disease(
        self,
        image: Optional[Image.Image] = None,
        filename: str = "sample.jpg",
        sample_key: Optional[str] = None,
        crop: str = "Soybean",
    ) -> Dict[str, Any]:
        """
        Run Multi-Crop Hybrid Vision CNN + Color-Lesion + Confidence Gate (tau = 0.60).
        Supports Soybean, Wheat, Maize, Rice, Chickpea, Mustard, Pigeon Pea, and Cotton.
        """
        t0 = time.perf_counter()
        resolved_crop = resolve_crop_key(crop, season="Kharif") if crop else "Soybean"
        if resolved_crop in MULTI_CROP_PATHOLOGY_MAP or resolved_crop == "Soybean":
            target_crop = resolved_crop
        else:
            # Map expanded crops to agronomically matching foliar pathology group
            grp_map = {
                "Black Gram": "Chickpea",
                "Mung Bean": "Pigeon Pea",
                "Lentil": "Chickpea",
                "Kidney Beans": "Pigeon Pea",
                "Moth Beans": "Pigeon Pea",
                "Garlic": "Mustard",
                "Onion": "Mustard",
                "Banana": "Cotton",
                "Orange": "Cotton",
                "Pomegranate": "Cotton",
                "Mango": "Cotton",
                "Watermelon": "Mustard",
                "Muskmelon": "Mustard",
                "Papaya": "Cotton",
            }
            target_crop = grp_map.get(resolved_crop, "Soybean")

        if sample_key and sample_key in SAMPLE_LEAF_SCENARIOS:
            scen = SAMPLE_LEAF_SCENARIOS[sample_key]
            conf = float(scen["confidence"])
            soy_key = scen["class_key"]
            pathology_key = {"Healthy": "Healthy", "Caterpillar": "Chewing_Pest", "Diabrotica": "Spot_Vector_Damage"}.get(soy_key, "Uncertain")
            title = scen["title"]
        else:
            if image is None:
                raise ValueError("Either an image file or a valid sampleKey must be provided.")
            self.load_cnn_artifact()

            resized = image.resize((64, 64))
            arr = np.asarray(resized, dtype=np.float32) / 255.0

            # Image quality, sharpness (Laplacian variance), and agronomic color-lesion analysis
            gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
            mean_lum = float(np.mean(gray))
            std_lum = float(np.std(gray))
            lap = (
                -4.0 * gray[1:-1, 1:-1]
                + gray[:-2, 1:-1]
                + gray[2:, 1:-1]
                + gray[1:-1, :-2]
                + gray[1:-1, 2:]
            )
            lap_var = float(np.var(lap))

            r_ch, g_ch, b_ch = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
            green_mask = (g_ch > r_ch * 1.04) & (g_ch > b_ch * 1.04) & (g_ch > 0.18)
            rust_streak_mask = (r_ch > 0.68) & (g_ch > 0.45) & (g_ch < 0.78) & (b_ch < 0.28) & (~green_mask)
            brown_tan_mask = (r_ch > g_ch * 0.96) & (r_ch > b_ch * 1.25) & (g_ch > 0.20) & (r_ch > 0.35) & (~green_mask) & (~rust_streak_mask)
            red_spot_mask = (r_ch > g_ch * 1.65) & (r_ch > b_ch * 1.50) & (g_ch < 0.38) & (r_ch > 0.38)
            dark_lesion_mask = (gray < 0.22) & (std_lum > 0.06)

            green_ratio = float(np.mean(green_mask))
            rust_ratio = float(np.mean(rust_streak_mask))
            brown_ratio = float(np.mean(brown_tan_mask))
            spot_ratio = float(np.mean(red_spot_mask)) + 0.35 * float(np.mean(dark_lesion_mask))
            leaf_coverage = green_ratio + brown_ratio + rust_ratio + float(np.mean(red_spot_mask))

            batch = np.expand_dims(arr, axis=0)
            use_multi = (target_crop != "Soybean") and (self._multi_cnn_model is not None)

            if use_multi:
                # 4-class: [Healthy, Chewing_Pest, Fungal_Rust_Blight, Spot_Vector_Damage]
                if spot_ratio > 0.025 and spot_ratio >= brown_ratio * 0.55 and spot_ratio >= rust_ratio * 0.55:
                    color_probs = np.array([0.04, 0.06, 0.06, 0.84], dtype=np.float32)
                elif rust_ratio > 0.045:
                    color_probs = np.array([0.04, 0.06, 0.84, 0.06], dtype=np.float32)
                elif brown_ratio > 0.055:
                    color_probs = np.array([0.04, 0.84, 0.06, 0.06], dtype=np.float32)
                elif green_ratio > 0.22:
                    color_probs = np.array([0.86, 0.05, 0.05, 0.04], dtype=np.float32)
                else:
                    color_probs = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)

                cnn_preds = self._multi_cnn_model.predict(batch, verbose=0)[0]
                fused_preds = 0.35 * cnn_preds + 0.65 * color_probs
                best_idx = int(np.argmax(fused_preds))
                conf = float(fused_preds[best_idx])
                pathology_key = MULTI_PATHOLOGY_CLASSES[best_idx]
                soy_key = {"Healthy": "Healthy", "Chewing_Pest": "Caterpillar", "Fungal_Rust_Blight": "Caterpillar", "Spot_Vector_Damage": "Diabrotica"}[pathology_key]
            else:
                # 3-class Soybean: [Healthy, Caterpillar, Diabrotica]
                if spot_ratio > 0.025 and spot_ratio >= brown_ratio * 0.55:
                    color_probs = np.array([0.08, 0.16, 0.76], dtype=np.float32)
                elif brown_ratio > 0.055:
                    color_probs = np.array([0.08, 0.78, 0.14], dtype=np.float32)
                elif green_ratio > 0.22:
                    color_probs = np.array([0.86, 0.08, 0.06], dtype=np.float32)
                else:
                    color_probs = np.array([0.34, 0.33, 0.33], dtype=np.float32)

                cnn_preds = self._cnn_model.predict(batch, verbose=0)[0]
                fused_preds = 0.40 * cnn_preds + 0.60 * color_probs
                best_idx = int(np.argmax(fused_preds))
                conf = float(fused_preds[best_idx])
                soy_key = DISEASE_CLASSES[best_idx]
                pathology_key = {"Healthy": "Healthy", "Caterpillar": "Chewing_Pest", "Diabrotica": "Spot_Vector_Damage"}[soy_key]

            title = filename
            if mean_lum < 0.14 or std_lum < 0.045 or lap_var < 0.0005 or leaf_coverage < 0.10:
                conf = min(conf, 0.44)

        passed_gate = conf >= CONFIDENCE_THRESHOLD
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        if not passed_gate:
            return {
                "id": "uncertain",
                "status": "uncertain",
                "crop": resolved_crop,
                "title": title,
                "confidence": round(conf, 4),
                "threshold": CONFIDENCE_THRESHOLD,
                "passedGate": False,
                "detectedClass": "Uncertain Prediction",
                "message": "Uncertain Prediction (Confidence < 60%) — Please retake a clear, well-lit photo of a single leaf",
                "severity": "Unknown",
                "organicAdvisory": [],
                "chemicalAdvisory": [],
                "latencyMs": latency_ms,
            }

        if target_crop == "Soybean":
            adv = DISEASE_ADVISORY[soy_key]
            out_id = soy_key.lower()
        else:
            adv = dict(MULTI_CROP_PATHOLOGY_MAP[target_crop][pathology_key])
            if resolved_crop not in MULTI_CROP_PATHOLOGY_MAP and resolved_crop != "Soybean":
                adv["detectedClass"] = adv["detectedClass"].replace(target_crop, resolved_crop)
            out_id = f"{resolved_crop.lower().replace(' ', '_')}_{pathology_key.lower()}"

        return {
            "id": out_id,
            "status": "ok",
            "crop": resolved_crop,
            "pathologyType": pathology_key,
            "title": title,
            "confidence": round(conf, 4),
            "threshold": CONFIDENCE_THRESHOLD,
            "passedGate": True,
            "detectedClass": adv["detectedClass"],
            "severity": adv["severity"],
            "organicAdvisory": adv["organicAdvisory"],
            "chemicalAdvisory": adv["chemicalAdvisory"],
            "latencyMs": latency_ms,
        }


ml_service = KrishiMLService()

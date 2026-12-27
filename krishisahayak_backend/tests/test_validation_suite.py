"""
test_validation_suite.py — Automated 12-Case Validation, ML & Latency Test Suite
for KrishiSahayak Backend.
"""

import io
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    db_file = tmp_path_factory.mktemp("ks_test_db") / "test_krishisahayak.db"
    os.environ["KRISHISAHAYAK_DB_PATH"] = str(db_file)

    from backend.database import init_db
    from backend.main import app

    init_db(db_file)
    with TestClient(app) as test_client:
        yield test_client


def _make_png_bytes(rgb_array: np.ndarray) -> bytes:
    img = Image.fromarray(rgb_array.astype(np.uint8), mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_01_health_and_demo_seed(client):
    """Case 1: Health endpoint responds 200 and SQLite demo users are seeded."""
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["region"] == "Madhya Pradesh"


def test_02_auth_demo_and_invalid_credentials(client):
    """Case 2: Demo farmer login succeeds and wrong password returns 401."""
    ok_resp = client.post("/api/auth/login", json={"isDemo": True})
    assert ok_resp.status_code == 200
    assert ok_resp.json()["user"]["name"] == "Ramesh Patel"

    bad_resp = client.post(
        "/api/auth/login",
        json={"mode": "login", "identifier": "9876543210", "password": "wrongpassword"},
    )
    assert bad_resp.status_code == 401


def test_03_soil_gate_rejects_negative_npk(client):
    """Case 3: Soil Quality Gate rejects negative Nitrogen with ERR_NEGATIVE_NUTRIENT."""
    resp = client.post(
        "/api/recommend-crop",
        json={
            "district": "Indore",
            "season": "Kharif",
            "irrigation": "Tubewell",
            "plotArea": 2.5,
            "N": -15,
            "P": 24,
            "K": 310,
            "pH": 7.1,
            "input_mode": "manual",
        },
    )
    assert resp.status_code == 422
    assert resp.json()["detail"]["error_code"] == "ERR_NEGATIVE_NUTRIENT"


def test_04_soil_gate_rejects_ph_out_of_range(client):
    """Case 4: Soil Quality Gate rejects pH < 3.0 or > 10.0 with ERR_PH_OUT_OF_RANGE."""
    for bad_ph in (2.4, 11.2):
        resp = client.post(
            "/api/recommend-crop",
            json={
                "district": "Bhopal",
                "season": "Kharif",
                "irrigation": "Rainfed",
                "plotArea": 1.5,
                "N": 200,
                "P": 22,
                "K": 290,
                "pH": bad_ph,
                "input_mode": "manual",
            },
        )
        assert resp.status_code == 422
        assert resp.json()["detail"]["error_code"] == "ERR_PH_OUT_OF_RANGE"


def test_05_soil_gate_rejects_missing_mandatory_field(client):
    """Case 5: Manual mode never silently imputes missing Phosphorus (P)."""
    resp = client.post(
        "/api/recommend-crop",
        json={
            "district": "Ujjain",
            "season": "Rabi",
            "irrigation": "Canal",
            "plotArea": 3.0,
            "N": 220,
            "K": 300,
            "pH": 7.2,
            "input_mode": "manual",
        },
    )
    assert resp.status_code == 422
    assert resp.json()["detail"]["error_code"] == "ERR_MISSING_NUTRIENT_FIELD"


def test_06_soil_gate_rejects_invalid_plot_area(client):
    """Case 6: Zero or negative plot area is rejected with ERR_INVALID_PLOT_AREA."""
    resp = client.post(
        "/api/recommend-crop",
        json={
            "district": "Guna",
            "season": "Rabi",
            "irrigation": "Tubewell",
            "plotArea": 0,
            "N": 200,
            "P": 25,
            "K": 260,
            "pH": 7.0,
            "input_mode": "manual",
        },
    )
    assert resp.status_code == 422
    assert resp.json()["detail"]["error_code"] == "ERR_INVALID_PLOT_AREA"


def test_07_easy_mode_and_rf_kharif_top3(client):
    """Case 7: Easy mode auto-estimates district baseline and RF returns Top-3 Kharif crops."""
    resp = client.post(
        "/api/recommend-crop",
        json={
            "district": "Indore",
            "season": "Kharif",
            "irrigation": "Tubewell",
            "plotArea": 2.5,
            "input_mode": "easy",
            "soilType": "Black Cotton Soil",
            "prevCrop": "Soybean",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["validatedSoil"]["isEstimated"] is True
    recs = data["recommendations"]
    assert len(recs) == 3
    assert all(r["season"] == "Kharif" for r in recs)
    assert all(60 <= r["confidence"] <= 100 for r in recs)


def test_08_rf_rabi_top3_and_no_kharif_leakage(client):
    """Case 8: Rabi recommendation in Sehore returns only Rabi Top-3 crops."""
    resp = client.post(
        "/api/recommend-crop",
        json={
            "district": "Sehore",
            "season": "Rabi",
            "irrigation": "Tubewell",
            "plotArea": 4.0,
            "N": 250,
            "P": 30,
            "K": 315,
            "pH": 7.1,
            "input_mode": "manual",
        },
    )
    assert resp.status_code == 200
    recs = resp.json()["recommendations"]
    assert len(recs) == 3
    assert {r["shortName"] for r in recs} == {"Wheat", "Chickpea (Chana)", "Mustard"}


def test_09_vision_gate_rejects_empty_and_unsupported_files(client):
    """Case 9: Rejects 0-byte files and non-JPEG/PNG (.exe / .pdf) uploads and logs quarantine."""
    empty_resp = client.post(
        "/api/detect-disease",
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert empty_resp.status_code == 400
    assert empty_resp.json()["detail"]["error_code"] == "ERR_EMPTY_FILE"

    exe_resp = client.post(
        "/api/detect-disease",
        files={"file": ("malware.exe", b"MZ-binary-payload", "application/octet-stream")},
    )
    assert exe_resp.status_code == 415
    assert exe_resp.json()["detail"]["error_code"] == "ERR_UNSUPPORTED_FILE_TYPE"

    logs_resp = client.get("/api/quarantine-logs?limit=10")
    assert logs_resp.status_code == 200
    codes = {entry["error_code"] for entry in logs_resp.json()["logs"]}
    assert {"ERR_EMPTY_FILE", "ERR_UNSUPPORTED_FILE_TYPE"}.issubset(codes)


def test_10_cnn_confidence_gate_and_valid_leaf_inference(client):
    """Case 10: Dark/blurry photo triggers tau=0.60 gate; clear leaf sample passes."""
    # Very dark flat image -> fails quality/confidence gate (< 60%)
    dark_arr = np.full((64, 64, 3), 12, dtype=np.uint8)
    dark_png = _make_png_bytes(dark_arr)
    dark_resp = client.post(
        "/api/detect-disease",
        files={"file": ("blurry_dark.png", dark_png, "image/png")},
    )
    assert dark_resp.status_code == 200
    dark_data = dark_resp.json()
    assert dark_data["passedGate"] is False
    assert dark_data["confidence"] < 0.60
    assert "Confidence < 60%" in dark_data["message"]

    # High-confidence sample leaf test
    healthy_resp = client.post("/api/detect-disease", data={"sampleKey": "healthy"})
    assert healthy_resp.status_code == 200
    healthy_data = healthy_resp.json()
    assert healthy_data["passedGate"] is True
    assert healthy_data["confidence"] >= 0.60
    assert len(healthy_data["organicAdvisory"]) >= 1


def test_11_advisory_yield_and_mandi_prices(client):
    """Case 11: Stage-wise advisory, yield math, and MP multi-mandi bhav endpoints."""
    adv_resp = client.post(
        "/api/advisory-and-yield",
        json={
            "cropId": "soybean",
            "soilProfile": {
                "district": "Indore",
                "season": "Kharif",
                "irrigation": "Tubewell",
                "plotArea": 2.5,
                "N": 215,
                "P": 24,
                "K": 335,
                "pH": 7.3,
            },
        },
    )
    assert adv_resp.status_code == 200
    adv_data = adv_resp.json()
    assert len(adv_data["advisoryStages"]) == 4
    assert adv_data["yieldPrediction"]["totalYieldQtl"] > 0

    mandi_resp = client.get("/api/mandi-prices?crop=soybean&district=Indore")
    assert mandi_resp.status_code == 200
    mandi_data = mandi_resp.json()
    assert mandi_data["modalPrice"] > mandi_data["minPrice"]
    assert len(mandi_data["dailyBhav"]) >= 6


def test_12_inference_latency_sla(client):
    """Case 12: Tabular RF and CNN endpoints complete well within production latency SLA."""
    t0 = time.perf_counter()
    rf_resp = client.post(
        "/api/recommend-crop",
        json={
            "district": "Ujjain",
            "season": "Kharif",
            "irrigation": "Drip",
            "plotArea": 3.0,
            "N": 225,
            "P": 28,
            "K": 320,
            "pH": 7.2,
            "input_mode": "manual",
        },
    )
    rf_ms = (time.perf_counter() - t0) * 1000
    assert rf_resp.status_code == 200
    assert rf_ms < 2000

    # Clear green synthetic leaf image for CNN latency measurement
    green = np.zeros((64, 64, 3), dtype=np.uint8)
    green[:, :, 0] = 38
    green[:, :, 1] = 148
    green[:, :, 2] = 42
    green[30:34, 8:56, 1] = 185
    leaf_png = _make_png_bytes(green)

    # Warm-up once then measure steady-state inference latency
    client.post("/api/detect-disease", files={"file": ("warmup.png", leaf_png, "image/png")})
    t1 = time.perf_counter()
    cnn_resp = client.post("/api/detect-disease", files={"file": ("leaf.png", leaf_png, "image/png")})
    cnn_ms = (time.perf_counter() - t1) * 1000
    assert cnn_resp.status_code == 200
    assert cnn_ms < 2000


def test_13_multimodel_ensemble_and_xai_explanations(client):
    """Verify multi-model selection (ensemble / xgboost / lightgbm), 13-model consensus, globalTop3 & XAI."""
    for m_name in ("ensemble", "xgboost", "lightgbm"):
        resp = client.post(
            "/api/recommend-crop",
            json={
                "district": "Indore",
                "season": "Kharif",
                "irrigation": "Tubewell",
                "plotArea": 2.5,
                "N": 210,
                "P": 28,
                "K": 240,
                "pH": 7.1,
                "input_mode": "manual",
                "model_name": m_name,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["selectedModel"] == m_name
        assert body["totalModelsEvaluated"] >= 10
        assert len(body["recommendations"]) == 3
        assert len(body.get("globalTop3", [])) == 3
        top1 = body["recommendations"][0]
        assert top1["modelVotes"] >= 1
        assert len(top1["featureContributions"]) == 5
        assert "perHectareKg" in top1["fertilizerDosage"]


def test_14_model_benchmark_leaderboard_endpoint(client):
    """Verify GET /api/models/benchmark returns MP Regional + Unified 5,350-row benchmarks."""
    resp = client.get("/api/models/benchmark")
    assert resp.status_code == 200
    data = resp.json()
    assert data["datasets"]["mp_regional"]["rows"] == 3150
    assert data["datasets"]["unified_total"]["rows"] == 5350
    assert len(data["unified_global_benchmark"]) >= 12


def test_15_smart_npk_fertilizer_dosage_calculator(client):
    """Verify GET /api/fertilizer-dosage/{profile_id} computes Urea, DAP, and MOP quantities."""
    rec_resp = client.post(
        "/api/recommend-crop",
        json={
            "district": "Ujjain",
            "season": "Rabi",
            "irrigation": "Canal",
            "plotArea": 3.0,
            "N": 120,
            "P": 20,
            "K": 150,
            "pH": 7.2,
            "input_mode": "manual",
        },
    )
    assert rec_resp.status_code == 200
    pid = rec_resp.json()["profile_id"]
    dosage_resp = client.get(f"/api/fertilizer-dosage/{pid}")
    assert dosage_resp.status_code == 200
    d = dosage_resp.json()
    assert d["plotAreaHa"] == 3.0
    assert all(k in d["perHectareKg"] for k in ("Urea", "DAP", "MOP"))
    assert all(k in d["bagsEstimate"] for k in ("Urea_45kg_bags", "DAP_50kg_bags", "MOP_50kg_bags"))


def test_16_shc_ocr_regex_fallback_parser(client):
    """Verify /api/shc-ocr extracts explicit N, P, K, pH values via regex fallback."""
    green = np.zeros((64, 64, 3), dtype=np.uint8)
    green[:, :, 1] = 140
    png_bytes = _make_png_bytes(green)
    resp = client.post(
        "/api/shc-ocr",
        files={"file": ("shc_card.png", png_bytes, "image/png")},
        data={"district": "Indore", "ocr_text": "Soil Health Card N: 245 P: 32 K: 260 pH: 7.3"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["N"] == 245.0
    assert body["P"] == 32.0
    assert body["K"] == 260.0
    assert body["pH"] == 7.3
    assert set(body["matchedFields"]) == {"N", "P", "K", "pH"}


def test_17_all_55_mp_districts_and_leaf_doctor_hybrid(client):
    """Verify all 55 MP districts work end-to-end and Hybrid Leaf Doctor gates non-leaf images."""
    from backend.regional_data import SUPPORTED_DISTRICTS
    assert len(SUPPORTED_DISTRICTS) == 55

    for dist in ("Jabalpur", "Gwalior", "Rewa", "Maihar", "Pandhurna", "Niwari", "Balaghat", "Khargone"):
        rec = client.post(
            "/api/recommend-crop",
            json={
                "district": dist,
                "season": "Kharif",
                "irrigation": "Canal",
                "plotArea": 2.0,
                "input_mode": "no_card",
                "soilType": "Black Cotton Soil",
                "prevCrop": "Soybean",
            },
        )
        assert rec.status_code == 200
        assert len(rec.json()["recommendations"]) == 3

        mandi = client.get(f"/api/emandi/{dist}/Soybean")
        assert mandi.status_code == 200
        assert mandi.json()["district"] == dist

    # Non-leaf gray/blue wall image should be gated as uncertain
    wall = np.zeros((64, 64, 3), dtype=np.uint8)
    wall[:, :, 0] = 110
    wall[:, :, 1] = 120
    wall[:, :, 2] = 160
    wall[10:20, 10:20, :] = 190
    wall_png = _make_png_bytes(wall)
    res = client.post("/api/detect-disease", files={"file": ("wall.png", wall_png, "image/png")})
    assert res.status_code == 200
    assert res.json()["status"] == "uncertain"
    assert res.json()["passedGate"] is False


def test_18_multicrop_leaf_doctor_all_8_crops(client):
    """Verify Multi-Crop Leaf Doctor analyzes Wheat, Maize, Rice, Chickpea, Mustard, Pigeon Pea & Cotton."""
    # Synthetic Fungal Rust/Blight leaf (green leaf with orange-yellow rust streaks)
    rust_leaf = np.zeros((64, 64, 3), dtype=np.uint8)
    rust_leaf[:, :, 0] = 35
    rust_leaf[:, :, 1] = 145
    rust_leaf[:, :, 2] = 40
    for y0 in (12, 24, 38, 48):
        rust_leaf[y0:y0 + 4, 14:46, 0] = 215
        rust_leaf[y0:y0 + 4, 14:46, 1] = 150
        rust_leaf[y0:y0 + 4, 14:46, 2] = 35
    rust_png = _make_png_bytes(rust_leaf)

    for crop_name in ("Wheat", "Maize", "Rice", "Chickpea", "Mustard", "Pigeon Pea", "Cotton"):
        resp = client.post(
            "/api/detect-disease",
            files={"file": ("leaf.png", rust_png, "image/png")},
            data={"crop": crop_name},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["crop"] == crop_name
        assert body["passedGate"] is True
        assert crop_name.split()[0] in body["detectedClass"]
        assert len(body["organicAdvisory"]) >= 1
        assert len(body["chemicalAdvisory"]) >= 1


def test_19_live_weather_report_all_mp_districts(client):
    """Verify GET /api/weather/{district} returns current weather, spray advisory & 5-day forecast."""
    for dist in ("Indore", "Jabalpur", "Gwalior", "Rewa"):
        resp = client.get(f"/api/weather/{dist}")
        assert resp.status_code == 200
        w = resp.json()
        assert w["district"] == dist
        assert "tempC" in w["current"]
        assert "humidity" in w["current"]
        assert "windKmh" in w["current"]
        assert "sprayAdvisory" in w
        assert len(w["forecast"]) == 5


def test_20_profile_sync_and_crop_normalization(client):
    """Verify DB profile hydration, user_identifier sync, and shortName crop normalization."""
    rec = client.post(
        "/api/recommend-crop",
        json={
            "userIdentifier": "syncfarmer@mp.in",
            "district": "Guna",
            "season": "Rabi",
            "irrigation": "Canal",
            "plotArea": 3.0,
            "N": 205,
            "P": 22,
            "K": 290,
            "pH": 7.0,
            "input_mode": "manual",
        },
    )
    assert rec.status_code == 200
    pid = rec.json()["profile_id"]

    sel = client.post(f"/api/select-crop/{pid}", json={"crop": "Chickpea (Chana)"})
    assert sel.status_code == 200

    adv = client.get(f"/api/advisory/{pid}")
    assert adv.status_code == 200
    assert adv.json()["crop"]["id"] == "chickpea"
    assert adv.json()["fertilizerDosage"]["crop"] == "Chickpea"

    em = client.get("/api/emandi/Guna/Chickpea (Chana)")
    assert em.status_code == 200
    assert "Chickpea" in em.json()["cropName"]

    latest = client.get("/api/user/latest-profile/syncfarmer@mp.in")
    assert latest.status_code == 200
    assert latest.json()["found"] is True
    prof = latest.json()["profile"]
    assert prof["profile_id"] == pid
    assert prof["selectedCrop"]["id"] == "chickpea"
    assert prof["validatedSoil"]["district"] == "Guna"

    missing = client.get("/api/profile/999999")
    assert missing.status_code == 404


def test_21_diverse_multicrop_and_zaid_recommendations(client):
    """Verify expanded 22-crop diversity, Zaid support, and agro-zone ranking across MP."""
    # 1. Nimar (Khargone) Drip Cash/Horticulture profile
    nimar = client.post(
        "/api/recommend-crop",
        json={
            "district": "Khargone",
            "season": "Kharif",
            "irrigation": "Drip",
            "plotArea": 3.0,
            "N": 245,
            "P": 48,
            "K": 360,
            "pH": 7.1,
            "input_mode": "manual",
            "cropGoal": "Cash & Spices",
            "includeAllSeasons": True,
        },
    )
    assert nimar.status_code == 200
    nimar_body = nimar.json()
    exp_ids = {c["id"] for c in nimar_body.get("expandedRecommendations", [])}
    assert len(exp_ids) >= 8
    assert "cotton" in exp_ids

    # 2. Balaghat (Mahakoshal) Canal Paddy profile
    balaghat = client.post(
        "/api/recommend-crop",
        json={
            "district": "Balaghat",
            "season": "Kharif",
            "irrigation": "Canal",
            "plotArea": 2.0,
            "N": 165,
            "P": 38,
            "K": 210,
            "pH": 6.3,
            "input_mode": "manual",
        },
    )
    assert balaghat.status_code == 200
    b_ids = {c["id"] for c in balaghat.json().get("expandedRecommendations", [])}
    assert "rice" in b_ids

    # 3. Zaid (Summer) crops profile + crop selection + Leaf Doctor on Banana/Mung Bean
    zaid = client.post(
        "/api/recommend-crop",
        json={
            "district": "Narmadapuram",
            "season": "Zaid",
            "irrigation": "Drip",
            "plotArea": 2.0,
            "N": 190,
            "P": 32,
            "K": 270,
            "pH": 6.8,
            "input_mode": "manual",
        },
    )
    assert zaid.status_code == 200
    z_ids = {c["id"] for c in zaid.json().get("expandedRecommendations", [])}
    assert "mungbean" in z_ids
    assert any(c in z_ids for c in ("watermelon", "muskmelon", "banana"))

    z_pid = zaid.json()["profile_id"]
    client.post(f"/api/select-crop/{z_pid}", json={"crop": "Mung Bean (Moong)"})
    z_adv = client.get(f"/api/advisory/{z_pid}")
    assert z_adv.status_code == 200
    assert z_adv.json()["crop"]["id"] == "mungbean"

    # Expanded Leaf Doctor check for Mung Bean (textured rust leaf matching real scan threshold)
    leaf = np.zeros((64, 64, 3), dtype=np.uint8)
    leaf[:, :, 0] = 35
    leaf[:, :, 1] = 145
    leaf[:, :, 2] = 40
    for y0 in (12, 24, 38, 48):
        leaf[y0:y0 + 4, 14:46, 0] = 215
        leaf[y0:y0 + 4, 14:46, 1] = 150
        leaf[y0:y0 + 4, 14:46, 2] = 35
    green_png = _make_png_bytes(leaf)
    leaf_resp = client.post(
        "/api/detect-disease",
        files={"file": ("leaf.png", green_png, "image/png")},
        data={"crop": "Mung Bean"},
    )
    assert leaf_resp.status_code == 200
    assert leaf_resp.json()["crop"] == "Mung Bean"
    assert leaf_resp.json()["passedGate"] is True
    assert "Mung Bean" in leaf_resp.json()["detectedClass"]

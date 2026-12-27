"""
main.py — FastAPI REST Application & Unified Static Host for KrishiSahayak.

Serves all `/api/...` ML, validation, SQLite, e-Mandi, Marketplace, and Admin
endpoints, and mounts the KrishiSahayak frontend at `/` on http://127.0.0.1:8000.
"""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import Body, FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.database import db_session, hash_password, init_db
from backend.ml_service import ml_service
from backend.regional_data import (
    CROP_CATALOG,
    build_stage_advisory_and_yield,
    calculate_npk_dosage,
    estimate_district_soil_baseline,
    fetch_live_weather,
    get_mandi_prices,
    resolve_crop_key,
)
from backend.validation import (
    QuarantineValidationError,
    validate_image_upload,
    validate_soil_payload,
)

FRONTEND_DIR = Path(__file__).resolve().parent.parent.parent / "krishisahayak" / "Frontent"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize SQLite schema, seed demo users, and pre-warm ML crop models at startup."""
    init_db()
    try:
        ml_service.recommend_top3_crops(
            {"district": "Indore", "season": "Kharif", "irrigation": "Tubewell", "plotArea": 2.5, "N": 210.0, "P": 24.0, "K": 310.0, "pH": 7.1},
            model_key="ensemble",
        )
    except Exception:
        pass
    yield


app = FastAPI(
    title="KrishiSahayak API — Madhya Pradesh Smart Agriculture Portal",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def disable_static_asset_cache(request: Request, call_next):
    """Ensure updated HTML/JS/CSS load immediately without stale browser cache."""
    response = await call_next(request)
    p = request.url.path.lower()
    if not p.startswith("/api/") and (p == "/" or p.endswith((".html", ".js", ".css"))):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
    return response


class AuthRequest(BaseModel):
    mode: str = "login"
    role: str = "farmer"
    identifier: Optional[str] = None
    mobile: Optional[str] = None
    email: Optional[str] = None
    password: Optional[str] = None
    name: Optional[str] = None
    district: str = "Indore"
    isDemo: bool = False


class SelectCropRequest(BaseModel):
    crop: str


class AdvisoryYieldRequest(BaseModel):
    cropId: str
    soilProfile: Dict[str, Any]


class ListingCreateRequest(BaseModel):
    farmer_id: str = "1"
    farmer_name: str = "Ramesh Patel"
    district: str = "Indore"
    crop: str
    quantity_qtl: float
    quality_grade: str = "Grade A"
    asking_price_qtl: float


class BidCreateRequest(BaseModel):
    listing_id: int
    buyer_name: str = "Malwa Agro Traders"
    buyer_location: str = "Indore APMC"
    bid_price_qtl: float
    requested_qty_qtl: float


class FeedbackRequest(BaseModel):
    farmer_id: str = "1"
    district: str = "Indore"
    crop: str
    actual_qty_qtl: float
    final_sale_price_qtl: float
    notes: str = ""


def _quarantine_http_exc(exc: QuarantineValidationError) -> HTTPException:
    return HTTPException(
        status_code=exc.status_code,
        detail={
            "code": exc.error_code,
            "error_code": exc.error_code,
            "request_id": exc.request_id,
            "message": exc.message,
        },
    )


def _fetch_profile_or_404(profile_id: int) -> Dict[str, Any]:
    with db_session() as conn:
        row = conn.execute("SELECT * FROM soil_profiles WHERE id = ?", (profile_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail=f"Soil profile {profile_id} not found.")
    return dict(row)


def _build_hydrated_profile(
    prof: Dict[str, Any],
    include_recommendations: bool = False,
    model_key: str = "ensemble",
) -> Dict[str, Any]:
    soil_payload = {
        "plotArea": float(prof["plot_area"]),
        "district": prof["district"],
        "irrigation": prof["irrigation"],
        "season": prof["season"],
        "N": float(prof["nitrogen"]),
        "P": float(prof["phosphorus"]),
        "K": float(prof["potassium"]),
        "pH": float(prof["ph"]),
        "input_mode": prof.get("input_mode") or "manual",
        "isEstimated": bool(prof.get("is_estimated")),
    }
    raw_selected = prof.get("selected_crop")
    selected_obj = None
    if raw_selected:
        canon_sel = resolve_crop_key(raw_selected, season=soil_payload["season"])
        selected_obj = dict(CROP_CATALOG[canon_sel])

    crop_choice = raw_selected or prof.get("recommended_crop") or (
        "Soybean" if soil_payload["season"] == "Kharif" else "Wheat"
    )
    adv = build_stage_advisory_and_yield(
        crop_key_or_id=crop_choice,
        district=soil_payload["district"],
        season=soil_payload["season"],
        irrigation=soil_payload["irrigation"],
        plot_area=soil_payload["plotArea"],
        N=soil_payload["N"],
        P=soil_payload["P"],
        K=soil_payload["K"],
        pH=soil_payload["pH"],
    )
    fertilizer = calculate_npk_dosage(
        soil_payload["N"],
        soil_payload["P"],
        soil_payload["K"],
        crop_choice,
        soil_payload["plotArea"],
    )

    out: Dict[str, Any] = {
        "profile_id": int(prof["id"]),
        "user_identifier": prof.get("user_identifier"),
        "recommended_crop": prof.get("recommended_crop"),
        "selected_crop": raw_selected,
        "selectedCrop": selected_obj,
        "validatedSoil": soil_payload,
        "advisoryStages": adv["advisoryStages"],
        "yieldPrediction": adv["yieldPrediction"],
        "fertilizerDosage": fertilizer,
        "created_at": prof.get("created_at"),
    }
    if include_recommendations:
        rec = ml_service.recommend_top3_crops(soil_payload, model_key=model_key)
        out["recommendations"] = rec.get("recommendations", [])
        out["expandedRecommendations"] = rec.get("expandedRecommendations", [])
        out["globalTop3"] = rec.get("globalTop3", [])
        out["selectedModel"] = rec.get("selectedModel", model_key)
        out["totalCatalogCrops"] = rec.get("totalCatalogCrops", 22)
        out["region"] = rec.get("region", "")
    return out


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    return {"status": "ok", "service": "KrishiSahayak FastAPI Backend", "region": "Madhya Pradesh"}


@app.post("/api/login")
@app.post("/api/register")
@app.post("/api/auth/login")
@app.post("/api/auth/register")
def auth_endpoint(request: Request, req: AuthRequest) -> Dict[str, Any]:
    """Authenticate or register Farmer, Verified Buyer, or Admin."""
    init_db()

    if req.isDemo:
        with db_session() as conn:
            row = conn.execute(
                "SELECT id, name, identifier, role, district FROM users WHERE identifier = '9876543210'"
            ).fetchone()
        return {
            "success": True,
            "token": "demo-jwt-ramesh-mp-2026",
            "user": {
                "farmer_id": str(row["id"]) if row else "1",
                "name": row["name"] if row else "Ramesh Patel",
                "identifier": "9876543210",
                "role": row["role"] if row else "farmer",
                "district": row["district"] if row else "Indore",
            },
        }

    is_register = req.mode == "register" or request.url.path.endswith("/register")
    identifier = (req.identifier or req.mobile or req.email or "").strip()
    password = req.password or ""
    if not identifier or len(password) < 6:
        raise HTTPException(
            status_code=400,
            detail="Valid mobile/email identifier and password (min 6 chars) are required.",
        )

    pw_hash = hash_password(password)
    with db_session() as conn:
        if is_register:
            name = (req.name or "").strip()
            if len(name) < 2:
                raise HTTPException(status_code=400, detail="Full name is required for registration.")
            existing = conn.execute("SELECT id FROM users WHERE lower(identifier) = lower(?)", (identifier,)).fetchone()
            if existing:
                raise HTTPException(status_code=409, detail="Account with this mobile/email already exists.")
            cur = conn.execute(
                "INSERT INTO users (name, identifier, password_hash, role, district) VALUES (?, ?, ?, ?, ?)",
                (name, identifier, pw_hash, req.role, req.district),
            )
            return {
                "success": True,
                "token": f"ks-jwt-{identifier}",
                "user": {
                    "farmer_id": str(cur.lastrowid),
                    "name": name,
                    "identifier": identifier,
                    "role": req.role,
                    "district": req.district,
                },
            }

        row = conn.execute(
            "SELECT id, name, identifier, password_hash, role, district FROM users WHERE lower(identifier) = lower(?)",
            (identifier,),
        ).fetchone()
        if not row or row["password_hash"] != pw_hash:
            raise HTTPException(status_code=401, detail="Invalid credentials.")

        return {
            "success": True,
            "token": f"ks-jwt-{row['identifier']}",
            "user": {
                "farmer_id": str(row["id"]),
                "name": row["name"],
                "identifier": row["identifier"],
                "role": row["role"],
                "district": row["district"],
            },
        }


@app.post("/api/shc-ocr")
@app.post("/api/soil-ocr")
async def soil_card_ocr(
    file: UploadFile = File(...),
    district: str = Form("Indore"),
    ocr_text: str = Form(""),
) -> Dict[str, Any]:
    """Validate uploaded Soil Health Card photo and parse MP NPK/pH values with regex fallback."""
    init_db()
    raw_bytes = await file.read()
    try:
        _, meta = validate_image_upload(file.filename or "", file.content_type, raw_bytes)
    except QuarantineValidationError as exc:
        raise _quarantine_http_exc(exc) from exc

    est = estimate_district_soil_baseline(district, "Black Cotton Soil", "Soybean")
    parsed = ml_service.parse_shc_text_fallback(ocr_text, est)
    extracted = parsed["extracted"]
    return {
        "success": True,
        "imageMeta": meta,
        "matchedFields": parsed["matchedFields"],
        "extracted": extracted,
        **extracted,
    }


@app.post("/api/recommend-crop")
def recommend_crop(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    """Enforce Soil Quality Gate, persist soil profile, and return Top-3 RF crops."""
    init_db()
    raw_mode = str(payload.get("input_mode", "no_card" if payload.get("isEstimated") else "manual")).lower()

    if raw_mode in ("easy", "no_card") or payload.get("isEstimated"):
        district = str(payload.get("district", "Indore"))
        soil_type = str(payload.get("soilType", "Black Cotton Soil"))
        prev_crop = str(payload.get("prevCrop", "Soybean"))
        est = estimate_district_soil_baseline(district, soil_type, prev_crop)
        payload = {**payload, **est, "input_mode": "no_card", "isEstimated": True}

    try:
        clean = validate_soil_payload(payload)
    except QuarantineValidationError as exc:
        raise _quarantine_http_exc(exc) from exc

    model_key = str(payload.get("model_name", "ensemble"))
    result = ml_service.recommend_top3_crops(clean, model_key=model_key)
    top_rec = result["recommendations"][0] if result["recommendations"] else None
    top_crop = top_rec["shortName"] if top_rec else None
    top_conf = (top_rec["confidence"] / 100.0) if top_rec else 0.0

    user_ident = str(
        payload.get("userIdentifier")
        or payload.get("user_identifier")
        or payload.get("identifier")
        or payload.get("farmer_id")
        or "anonymous"
    ).strip()

    with db_session() as conn:
        cur = conn.execute(
            """
            INSERT INTO soil_profiles (
                user_identifier, district, season, irrigation, plot_area,
                nitrogen, phosphorus, potassium, ph, input_mode, is_estimated, recommended_crop
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_ident,
                clean["district"],
                clean["season"],
                clean["irrigation"],
                clean["plotArea"],
                clean["N"],
                clean["P"],
                clean["K"],
                clean["pH"],
                clean["input_mode"],
                1 if clean["isEstimated"] else 0,
                top_crop,
            ),
        )
        profile_id = cur.lastrowid
        conn.execute(
            """
            INSERT INTO prediction_logs (model_type, profile_id, prediction, confidence, latency_ms)
            VALUES (?, ?, ?, ?, ?)
            """,
            (result.get("selectedModel", "ensemble"), profile_id, top_crop or "Unknown", top_conf, result["latencyMs"]),
        )

    return {**result, "profile_id": profile_id, "user_identifier": user_ident, "validatedSoil": clean}


@app.get("/api/profile/{profile_id}")
def get_saved_profile(
    profile_id: int,
    include_recommendations: bool = Query(True),
    model_name: str = Query("ensemble"),
) -> Dict[str, Any]:
    """Hydrate a saved SQLite Digital Crop Profile with advisory, yield, fertilizer & recommendations."""
    init_db()
    prof = _fetch_profile_or_404(profile_id)
    return _build_hydrated_profile(prof, include_recommendations=include_recommendations, model_key=model_name)


@app.get("/api/user/latest-profile/{identifier}")
def get_user_latest_profile(
    identifier: str,
    include_recommendations: bool = Query(True),
    model_name: str = Query("ensemble"),
) -> Dict[str, Any]:
    """Fetch the latest saved Digital Crop Profile for a user identifier from SQLite."""
    init_db()
    ident = identifier.strip()
    with db_session() as conn:
        row = conn.execute(
            "SELECT * FROM soil_profiles WHERE lower(user_identifier) = lower(?) ORDER BY id DESC LIMIT 1",
            (ident,),
        ).fetchone()
    if not row:
        return {"found": False, "profile": None}
    return {
        "found": True,
        "profile": _build_hydrated_profile(dict(row), include_recommendations=include_recommendations, model_key=model_name),
    }


@app.get("/api/models/benchmark")
def models_benchmark() -> Dict[str, Any]:
    """Return comparative accuracy, F1, and latency benchmarks across all 13 crop models & datasets."""
    return ml_service.get_model_benchmark()


@app.post("/api/select-crop/{profile_id}")
def select_crop_for_profile(profile_id: int, req: SelectCropRequest) -> Dict[str, Any]:
    """Save the farmer's chosen crop onto their persisted Digital Crop Profile."""
    init_db()
    _fetch_profile_or_404(profile_id)
    with db_session() as conn:
        conn.execute(
            "UPDATE soil_profiles SET selected_crop = ? WHERE id = ?",
            (req.crop, profile_id),
        )
    return {"success": True, "profile_id": profile_id, "selected_crop": req.crop}


@app.get("/api/advisory/{profile_id}")
def get_advisory_by_profile(profile_id: int) -> Dict[str, Any]:
    """Fetch stage-wise cultivation schedule, district pest alerts & NPK fertilizer dosage."""
    init_db()
    prof = _fetch_profile_or_404(profile_id)
    crop_choice = prof.get("selected_crop") or prof.get("recommended_crop") or "soybean"
    res = build_stage_advisory_and_yield(
        crop_key_or_id=crop_choice,
        district=prof["district"],
        season=prof["season"],
        irrigation=prof["irrigation"],
        plot_area=float(prof["plot_area"]),
        N=float(prof["nitrogen"]),
        P=float(prof["phosphorus"]),
        K=float(prof["potassium"]),
        pH=float(prof["ph"]),
    )
    res["fertilizerDosage"] = calculate_npk_dosage(
        float(prof["nitrogen"]),
        float(prof["phosphorus"]),
        float(prof["potassium"]),
        crop_choice,
        float(prof["plot_area"]),
    )
    return res


@app.get("/api/fertilizer-dosage/{profile_id}")
def get_fertilizer_dosage(profile_id: int) -> Dict[str, Any]:
    """Compute exact Urea, DAP, and MOP dosage for a saved soil profile & selected crop."""
    init_db()
    prof = _fetch_profile_or_404(profile_id)
    crop_choice = prof.get("selected_crop") or prof.get("recommended_crop") or "Soybean"
    return calculate_npk_dosage(
        float(prof["nitrogen"]),
        float(prof["phosphorus"]),
        float(prof["potassium"]),
        crop_choice,
        float(prof["plot_area"]),
    )


@app.get("/api/yield/{profile_id}")
def get_yield_by_profile(profile_id: int) -> Dict[str, Any]:
    """Fetch yield, quality grade, harvest window, and revenue projection for a saved profile."""
    return get_advisory_by_profile(profile_id)


@app.get("/api/weather/{district}")
def get_district_weather(district: str) -> Dict[str, Any]:
    """Fetch live weather report, spray suitability, and 5-day forecast for any MP district."""
    return fetch_live_weather(district)


@app.post("/api/detect-disease")
async def detect_disease(
    request: Request,
    file: Optional[UploadFile] = File(default=None),
    sampleKey: Optional[str] = Form(default=None),
    crop: str = Form(default="Soybean"),
) -> Dict[str, Any]:
    """
    Validate leaf image file (JPEG/PNG, non-empty) and run Multi-Crop Hybrid CNN
    inference with confidence threshold gate (tau = 0.60) across all 8 MP crops.
    """
    init_db()

    if file is not None:
        raw_bytes = await file.read()
        try:
            img, _ = validate_image_upload(file.filename or "", file.content_type, raw_bytes)
        except QuarantineValidationError as exc:
            raise _quarantine_http_exc(exc) from exc
        result = ml_service.detect_leaf_disease(image=img, filename=file.filename or "leaf.jpg", crop=crop)
    else:
        resolved_sample = sampleKey
        resolved_crop = crop
        if not resolved_sample and "application/json" in request.headers.get("content-type", "").lower():
            try:
                body = await request.json()
                resolved_sample = body.get("sampleKey")
                resolved_crop = body.get("crop", crop)
            except Exception:
                resolved_sample = None

        if resolved_sample:
            result = ml_service.detect_leaf_disease(sample_key=resolved_sample, crop=resolved_crop)
        else:
            raise HTTPException(
                status_code=400,
                detail={"code": "ERR_MISSING_IMAGE", "error_code": "ERR_MISSING_IMAGE", "message": "Upload a JPEG/PNG leaf photo or specify sampleKey."},
            )

    with db_session() as conn:
        conn.execute(
            """
            INSERT INTO disease_predictions (filename, detected_class, confidence, passed_gate, latency_ms)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                result["title"],
                result["detectedClass"],
                result["confidence"],
                1 if result["passedGate"] else 0,
                result["latencyMs"],
            ),
        )
        conn.execute(
            """
            INSERT INTO prediction_logs (model_type, profile_id, prediction, confidence, latency_ms)
            VALUES (?, NULL, ?, ?, ?)
            """,
            ("cnn_vision", result["detectedClass"], result["confidence"], result["latencyMs"]),
        )

    return result


@app.post("/api/advisory-and-yield")
def advisory_and_yield(req: AdvisoryYieldRequest) -> Dict[str, Any]:
    """Return stage-wise cultivation schedule and plot yield/profit projection."""
    sp = req.soilProfile
    return build_stage_advisory_and_yield(
        crop_key_or_id=req.cropId,
        district=str(sp.get("district", "Indore")),
        season=str(sp.get("season", "Kharif")),
        irrigation=str(sp.get("irrigation", "Tubewell")),
        plot_area=float(sp.get("plotArea", 2.5)),
        N=float(sp.get("N", 210.0)),
        P=float(sp.get("P", 24.0)),
        K=float(sp.get("K", 310.0)),
        pH=float(sp.get("pH", 7.1)),
    )


@app.get("/api/emandi/{district}/{crop}")
def emandi_district_crop(district: str, crop: str) -> Dict[str, Any]:
    """Return localized APMC benchmark + MP multi-mandi daily bhav rows."""
    return get_mandi_prices(crop_id=crop, district=district)


@app.get("/api/mandi-prices")
def mandi_prices(
    crop: str = Query("soybean"),
    district: str = Query("Indore"),
) -> Dict[str, Any]:
    """Alias endpoint for localized APMC benchmark + MP multi-mandi daily bhav rows."""
    return get_mandi_prices(crop_id=crop, district=district)


@app.post("/api/marketplace/list")
def create_marketplace_listing(req: ListingCreateRequest) -> Dict[str, Any]:
    """Persist a farmer produce listing and seed initial verified buyer bids."""
    init_db()
    with db_session() as conn:
        cur = conn.execute(
            """
            INSERT INTO marketplace_listings (
                farmer_id, farmer_name, district, crop, quantity_qtl, quality_grade, asking_price_qtl, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'Published')
            """,
            (
                req.farmer_id,
                req.farmer_name,
                req.district,
                req.crop,
                req.quantity_qtl,
                req.quality_grade,
                req.asking_price_qtl,
            ),
        )
        listing_id = cur.lastrowid

        # Seed realistic verified buyer bids against the published listing
        seed_bids = [
            (listing_id, "Malwa Agro Traders Pvt. Ltd.", f"{req.district} APMC Yard", round(req.asking_price_qtl + 40), min(req.quantity_qtl, 35.0)),
            (listing_id, "Narmada FPO Procurement Hub", "Sehore / Bhopal Corridor", round(req.asking_price_qtl - 25), req.quantity_qtl),
        ]
        conn.executemany(
            """
            INSERT INTO marketplace_bids (listing_id, buyer_name, buyer_location, bid_price_qtl, requested_qty_qtl)
            VALUES (?, ?, ?, ?, ?)
            """,
            seed_bids,
        )

    return {"success": True, "listing_id": listing_id, "status": "Published"}


@app.get("/api/marketplace/listings")
def get_marketplace_listings() -> Dict[str, Any]:
    """Return active marketplace listings along with their buyer bids."""
    init_db()
    with db_session() as conn:
        listings = [
            dict(r)
            for r in conn.execute("SELECT * FROM marketplace_listings ORDER BY id DESC LIMIT 20").fetchall()
        ]
        for lst in listings:
            lst["bids"] = [
                dict(b)
                for b in conn.execute(
                    "SELECT * FROM marketplace_bids WHERE listing_id = ? ORDER BY bid_price_qtl DESC",
                    (lst["id"],),
                ).fetchall()
            ]
    return {"listings": listings}


@app.post("/api/marketplace/bid")
def place_marketplace_bid(req: BidCreateRequest) -> Dict[str, Any]:
    """Place a new verified buyer bid on an existing marketplace listing."""
    init_db()
    with db_session() as conn:
        listing = conn.execute("SELECT id FROM marketplace_listings WHERE id = ?", (req.listing_id,)).fetchone()
        if not listing:
            raise HTTPException(status_code=404, detail=f"Listing {req.listing_id} not found.")
        cur = conn.execute(
            """
            INSERT INTO marketplace_bids (listing_id, buyer_name, buyer_location, bid_price_qtl, requested_qty_qtl)
            VALUES (?, ?, ?, ?, ?)
            """,
            (req.listing_id, req.buyer_name, req.buyer_location, req.bid_price_qtl, req.requested_qty_qtl),
        )
        bid_id = cur.lastrowid
    return {"success": True, "bid_id": bid_id, "status": "Active"}


@app.post("/api/marketplace/accept-bid/{bid_id}")
def accept_marketplace_bid(bid_id: int) -> Dict[str, Any]:
    """Accept a buyer bid and lock listing contract status."""
    init_db()
    with db_session() as conn:
        bid = conn.execute("SELECT * FROM marketplace_bids WHERE id = ?", (bid_id,)).fetchone()
        if not bid:
            raise HTTPException(status_code=404, detail=f"Bid {bid_id} not found.")
        conn.execute("UPDATE marketplace_bids SET status = 'Accepted' WHERE id = ?", (bid_id,))
        conn.execute("UPDATE marketplace_listings SET status = 'Bid Accepted' WHERE id = ?", (bid["listing_id"],))
    return {"success": True, "bid_id": bid_id, "listing_id": bid["listing_id"], "status": "Accepted"}


@app.post("/api/feedback")
def submit_harvest_feedback(req: FeedbackRequest) -> Dict[str, Any]:
    """Record post-harvest yield & sale outcome in SQLite."""
    init_db()
    with db_session() as conn:
        cur = conn.execute(
            """
            INSERT INTO harvest_feedback (farmer_id, district, crop, actual_qty_qtl, final_sale_price_qtl, notes)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (req.farmer_id, req.district, req.crop, req.actual_qty_qtl, req.final_sale_price_qtl, req.notes),
        )
        fb_id = cur.lastrowid
    return {"success": True, "feedback_id": fb_id}


@app.get("/api/admin/overview")
def admin_overview() -> Dict[str, Any]:
    """Return live operational metrics, prediction logs, quarantine logs, and harvest feedback."""
    init_db()
    with db_session() as conn:
        metrics = {
            "total_users": conn.execute("SELECT COUNT(*) FROM users").fetchone()[0],
            "total_profiles": conn.execute("SELECT COUNT(*) FROM soil_profiles").fetchone()[0],
            "total_predictions": conn.execute("SELECT COUNT(*) FROM prediction_logs").fetchone()[0],
            "total_quarantined": conn.execute("SELECT COUNT(*) FROM quarantine_logs").fetchone()[0],
            "total_diseases": conn.execute("SELECT COUNT(*) FROM disease_predictions").fetchone()[0],
            "total_listings": conn.execute("SELECT COUNT(*) FROM marketplace_listings").fetchone()[0],
            "total_feedback": conn.execute("SELECT COUNT(*) FROM harvest_feedback").fetchone()[0],
        }
        prediction_logs = [dict(r) for r in conn.execute("SELECT * FROM prediction_logs ORDER BY id DESC LIMIT 25").fetchall()]
        quarantine_logs = [dict(r) for r in conn.execute("SELECT * FROM quarantine_logs ORDER BY id DESC LIMIT 25").fetchall()]
        harvest_feedback = [dict(r) for r in conn.execute("SELECT * FROM harvest_feedback ORDER BY id DESC LIMIT 25").fetchall()]
        recent_profiles = [
            dict(r)
            for r in conn.execute(
                "SELECT id, user_identifier, district, season, plot_area, recommended_crop, selected_crop, created_at FROM soil_profiles ORDER BY id DESC LIMIT 20"
            ).fetchall()
        ]
        disease_predictions = [
            dict(r) for r in conn.execute("SELECT * FROM disease_predictions ORDER BY id DESC LIMIT 20").fetchall()
        ]

    return {
        "metrics": metrics,
        "prediction_logs": prediction_logs,
        "quarantine_logs": quarantine_logs,
        "harvest_feedback": harvest_feedback,
        "recent_profiles": recent_profiles,
        "disease_predictions": disease_predictions,
    }


@app.get("/api/quarantine-logs")
def get_quarantine_logs(limit: int = Query(50, ge=1, le=200)) -> Dict[str, Any]:
    """Return recent input validation rejections recorded by the Quarantine Gate."""
    init_db()
    with db_session() as conn:
        rows = conn.execute(
            "SELECT id, request_id, gate_name, error_code, reason, payload_summary, created_at FROM quarantine_logs ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return {"count": len(rows), "logs": [dict(r) for r in rows]}


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    """Suppress harmless browser /favicon.ico 404 console errors."""
    return Response(status_code=204)


# Mount the Frontend StaticFiles at `/` last so all `/api/...` routes take precedence
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

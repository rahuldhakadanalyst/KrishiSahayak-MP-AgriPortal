"""
validation.py — Input Quality Gate & Quarantine Logger for KrishiSahayak.

Enforces strict agronomic and file-integrity validation before any data reaches
ML models, logging rejected payloads into SQLite `quarantine_logs`.
"""

import io
import json
import uuid
from typing import Any, Dict, Optional, Tuple

from PIL import Image, UnidentifiedImageError

from backend.database import db_session
from backend.regional_data import SUPPORTED_DISTRICTS, SUPPORTED_SEASONS


class QuarantineValidationError(Exception):
    """Raised when an input fails the Input Quality Gate."""

    def __init__(
        self,
        error_code: str,
        message: str,
        status_code: int = 422,
        request_id: Optional[str] = None,
    ):
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.status_code = status_code
        self.request_id = request_id or f"REQ-{uuid.uuid4().hex[:8].upper()}"


def log_quarantine_event(
    gate_name: str,
    error_code: str,
    reason: str,
    payload: Optional[Dict[str, Any]] = None,
    request_id: Optional[str] = None,
) -> str:
    """Persist rejected input metadata to SQLite quarantine_logs and return request_id."""
    req_id = request_id or f"REQ-{uuid.uuid4().hex[:8].upper()}"
    try:
        summary = json.dumps(payload or {}, default=str)[:500]
        with db_session() as conn:
            conn.execute(
                """
                INSERT INTO quarantine_logs (request_id, gate_name, error_code, reason, payload_summary)
                VALUES (?, ?, ?, ?, ?)
                """,
                (req_id, gate_name, error_code, reason, summary),
            )
    except Exception:
        pass
    return req_id


def _reject(gate: str, code: str, msg: str, payload: Dict[str, Any], status_code: int = 422) -> None:
    req_id = log_quarantine_event(gate, code, msg, payload)
    raise QuarantineValidationError(code, msg, status_code=status_code, request_id=req_id)


def validate_soil_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Validate farm & soil profile inputs strictly.
    Supports `manual`, `shc_ocr` (`ocr`), and `no_card` (`easy`) modes.
    Never silently fills missing mandatory fields in manual mode.
    """
    district = str(payload.get("district", "")).strip()
    season = str(payload.get("season", "")).strip()
    irrigation = str(payload.get("irrigation", "")).strip()
    raw_mode = str(payload.get("input_mode", "manual")).strip().lower()
    mode_map = {"easy": "no_card", "no_card": "no_card", "ocr": "shc_ocr", "shc_ocr": "shc_ocr", "manual": "manual"}
    input_mode = mode_map.get(raw_mode, raw_mode)

    if district not in SUPPORTED_DISTRICTS:
        _reject("soil_gate", "ERR_UNSUPPORTED_DISTRICT", f"District '{district}' is outside supported MP districts {SUPPORTED_DISTRICTS}.", payload)

    if season not in SUPPORTED_SEASONS:
        _reject("soil_gate", "ERR_INVALID_SEASON", f"Season '{season}' must be one of {SUPPORTED_SEASONS}.", payload)

    if not irrigation:
        _reject("soil_gate", "ERR_MISSING_IRRIGATION", "Irrigation type is mandatory.", payload)

    raw_plot = payload.get("plotArea", payload.get("plot_area", payload.get("plot_area_ha")))
    if raw_plot is None or str(raw_plot).strip() == "":
        _reject("soil_gate", "ERR_MISSING_PLOT_AREA", "Plot Area cannot be empty.", payload)

    try:
        plot_area = float(raw_plot)
    except (TypeError, ValueError):
        _reject("soil_gate", "ERR_INVALID_PLOT_AREA", "Plot Area must be a valid positive number.", payload)

    if plot_area <= 0 or plot_area > 500:
        _reject("soil_gate", "ERR_INVALID_PLOT_AREA", f"Plot Area ({plot_area} ha) must be > 0 and <= 500 hectares.", payload)

    if input_mode != "no_card":
        for key in ("N", "P", "K", "pH"):
            val = payload.get(key)
            if val is None or str(val).strip() == "":
                _reject("soil_gate", "ERR_MISSING_NUTRIENT_FIELD", f"Mandatory soil field '{key}' is missing.", payload)

        try:
            N = float(payload["N"])
            P = float(payload["P"])
            K = float(payload["K"])
            pH = float(payload["pH"])
        except (TypeError, ValueError):
            _reject("soil_gate", "ERR_NON_NUMERIC_INPUT", "Soil N, P, K, and pH values must be numeric.", payload)

        if N < 0 or P < 0 or K < 0:
            _reject("soil_gate", "ERR_NEGATIVE_NUTRIENT", f"Nutrient values (N={N}, P={P}, K={K}) cannot be negative.", payload)

        if N > 1000 or P > 500 or K > 1200:
            _reject("soil_gate", "ERR_NUTRIENT_OUT_OF_RANGE", "Nutrient values exceed realistic agricultural limits (N<=1000, P<=500, K<=1200 kg/ha).", payload)

        if pH < 3.0 or pH > 10.0:
            _reject("soil_gate", "ERR_PH_OUT_OF_RANGE", f"Soil pH ({pH}) is out of valid agricultural range (3.0 to 10.0).", payload)
    else:
        N = float(payload.get("N", 210.0))
        P = float(payload.get("P", 24.0))
        K = float(payload.get("K", 310.0))
        pH = float(payload.get("pH", 7.1))

    return {
        "district": district,
        "season": season,
        "irrigation": irrigation,
        "plotArea": plot_area,
        "N": N,
        "P": P,
        "K": K,
        "pH": pH,
        "input_mode": input_mode,
        "soilType": str(payload.get("soilType", "Black Cotton Soil")),
        "prevCrop": str(payload.get("prevCrop", "Soybean")),
        "isEstimated": bool(payload.get("isEstimated", input_mode == "no_card")),
        "cropGoal": str(payload.get("cropGoal", "All") or "All"),
        "includeAllSeasons": bool(payload.get("includeAllSeasons", False)),
    }


def validate_image_upload(
    filename: str,
    content_type: Optional[str],
    raw_bytes: bytes,
) -> Tuple[Image.Image, Dict[str, Any]]:
    """
    Strictly validate uploaded leaf/card image:
    - Rejects 0-byte empty files (ERR_EMPTY_FILE)
    - Rejects non-JPEG/PNG extensions & MIME types (ERR_UNSUPPORTED_FILE_TYPE)
    - Rejects corrupted/non-image byte payloads (ERR_CORRUPT_IMAGE)
    """
    safe_name = (filename or "unknown").strip()
    ext = safe_name.lower().rsplit(".", 1)[-1] if "." in safe_name else ""

    if not raw_bytes or len(raw_bytes) == 0:
        _reject("vision_gate", "ERR_EMPTY_FILE", f"Rejected '{safe_name}': empty 0-byte file.", {"filename": safe_name, "size": 0}, status_code=400)

    allowed_mimes = {"image/jpeg", "image/jpg", "image/png"}
    allowed_exts = {"jpg", "jpeg", "png"}

    if ext not in allowed_exts or (content_type and content_type.lower() not in allowed_mimes):
        _reject(
            "vision_gate",
            "ERR_UNSUPPORTED_FILE_TYPE",
            f"Rejected '{safe_name}' ({content_type or 'unknown'}). Strictly JPEG or PNG images are accepted.",
            {"filename": safe_name, "content_type": content_type, "size": len(raw_bytes)},
            status_code=415,
        )

    try:
        img = Image.open(io.BytesIO(raw_bytes))
        img.verify()
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except (UnidentifiedImageError, Exception) as exc:
        _reject(
            "vision_gate",
            "ERR_CORRUPT_IMAGE",
            f"File '{safe_name}' is not a valid readable JPEG/PNG image ({exc}).",
            {"filename": safe_name, "size": len(raw_bytes)},
            status_code=400,
        )

    meta = {"filename": safe_name, "size_bytes": len(raw_bytes), "width": img.width, "height": img.height}
    return img, meta

"""
database.py — SQLite schema, connection helper & demo data seeder for KrishiSahayak.
"""

from contextlib import contextmanager
import hashlib
import os
import sqlite3
from pathlib import Path
from typing import Iterator, Optional

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "krishisahayak.db"


def get_db_path() -> Path:
    """Resolve database path (supports KRISHISAHAYAK_DB_PATH override for isolated tests)."""
    env_path = os.environ.get("KRISHISAHAYAK_DB_PATH")
    return Path(env_path) if env_path else DEFAULT_DB_PATH


def get_connection(db_path: Optional[Path] = None) -> sqlite3.Connection:
    """Open a SQLite connection with row_factory, WAL mode, busy timeout, and foreign keys enabled."""
    target = db_path or get_db_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA busy_timeout = 15000;")
    try:
        conn.execute("PRAGMA journal_mode = WAL;")
    except sqlite3.OperationalError:
        pass
    return conn


@contextmanager
def db_session(db_path: Optional[Path] = None) -> Iterator[sqlite3.Connection]:
    """Context manager that commits on success, rolls back on error, and always closes SQLite connections."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def hash_password(raw_password: str) -> str:
    """Deterministic salted SHA-256 hash for local authentication storage."""
    return hashlib.sha256(f"krishisahayak-mp::{raw_password}".encode("utf-8")).hexdigest()


def init_db(db_path: Optional[Path] = None) -> None:
    """Create tables if they do not exist and seed MP demo accounts idempotently."""
    with db_session(db_path) as conn:
        # Fast path: avoid unnecessary schema DDL / seed writes on every request when already initialized
        try:
            tbl_cnt = conn.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name IN ('users','soil_profiles','prediction_logs','quarantine_logs')"
            ).fetchone()[0]
            if tbl_cnt == 4:
                seeded = conn.execute(
                    "SELECT COUNT(*) FROM users WHERE identifier IN ('9876543210','admin@krishi.in')"
                ).fetchone()[0]
                cols = {r["name"] for r in conn.execute("PRAGMA table_info(soil_profiles)").fetchall()}
                q_cols = {r["name"] for r in conn.execute("PRAGMA table_info(quarantine_logs)").fetchall()}
                if seeded == 2 and "selected_crop" in cols and "request_id" in q_cols:
                    return
        except sqlite3.Error:
            pass

        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                identifier TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'farmer',
                district TEXT NOT NULL DEFAULT 'Indore',
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS soil_profiles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_identifier TEXT,
                district TEXT NOT NULL,
                season TEXT NOT NULL,
                irrigation TEXT NOT NULL,
                plot_area REAL NOT NULL,
                nitrogen REAL NOT NULL,
                phosphorus REAL NOT NULL,
                potassium REAL NOT NULL,
                ph REAL NOT NULL,
                input_mode TEXT NOT NULL,
                is_estimated INTEGER NOT NULL DEFAULT 0,
                recommended_crop TEXT,
                selected_crop TEXT,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS disease_predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                detected_class TEXT NOT NULL,
                confidence REAL NOT NULL,
                passed_gate INTEGER NOT NULL,
                latency_ms REAL NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS prediction_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_type TEXT NOT NULL,
                profile_id INTEGER,
                prediction TEXT NOT NULL,
                confidence REAL NOT NULL,
                latency_ms REAL NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS quarantine_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                request_id TEXT,
                gate_name TEXT NOT NULL,
                error_code TEXT NOT NULL,
                reason TEXT NOT NULL,
                payload_summary TEXT,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS marketplace_listings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                farmer_id TEXT NOT NULL,
                farmer_name TEXT NOT NULL,
                district TEXT NOT NULL,
                crop TEXT NOT NULL,
                quantity_qtl REAL NOT NULL,
                quality_grade TEXT NOT NULL,
                asking_price_qtl REAL NOT NULL,
                status TEXT NOT NULL DEFAULT 'Published',
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS marketplace_bids (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                listing_id INTEGER NOT NULL,
                buyer_name TEXT NOT NULL,
                buyer_location TEXT NOT NULL,
                bid_price_qtl REAL NOT NULL,
                requested_qty_qtl REAL NOT NULL,
                status TEXT NOT NULL DEFAULT 'Active',
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                FOREIGN KEY (listing_id) REFERENCES marketplace_listings(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS harvest_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                farmer_id TEXT NOT NULL,
                district TEXT NOT NULL,
                crop TEXT NOT NULL,
                actual_qty_qtl REAL NOT NULL,
                final_sale_price_qtl REAL NOT NULL,
                notes TEXT,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );
            """
        )

        # Ensure backward-compatible columns exist on older DBs
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(soil_profiles)").fetchall()}
        if "selected_crop" not in cols:
            conn.execute("ALTER TABLE soil_profiles ADD COLUMN selected_crop TEXT;")

        q_cols = {r["name"] for r in conn.execute("PRAGMA table_info(quarantine_logs)").fetchall()}
        if "request_id" not in q_cols:
            conn.execute("ALTER TABLE quarantine_logs ADD COLUMN request_id TEXT;")

        # Seed demo farmer, buyer, and admin accounts idempotently
        # Note: 9876543210 supports farmer123 (and ramesh@krishi.in supports kisan123)
        demo_accounts = [
            ("Ramesh Patel", "9876543210", hash_password("farmer123"), "farmer", "Indore"),
            ("Ramesh Patel", "ramesh@krishi.in", hash_password("kisan123"), "farmer", "Indore"),
            ("Malwa Agro Traders", "buyer@mandi.in", hash_password("buyer123"), "buyer", "Ujjain"),
            ("MP Krishi Admin", "admin@krishi.in", hash_password("admin123"), "admin", "Bhopal"),
        ]
        for name, ident, pw_hash, role, dist in demo_accounts:
            conn.execute(
                """
                INSERT INTO users (name, identifier, password_hash, role, district)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(identifier) DO UPDATE SET
                    password_hash = excluded.password_hash,
                    name = excluded.name,
                    role = excluded.role,
                    district = excluded.district
                """,
                (name, ident, pw_hash, role, dist),
            )

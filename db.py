import os
import json
from datetime import datetime
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
import psycopg
from psycopg.rows import dict_row
import httpx

load_dotenv()

NEON_DATABASE_URL = os.getenv("NEON_DATABASE_URL", "").strip()
NEON_REST_URL = os.getenv("NEON_REST_URL", "").strip()
NEON_REST_KEY = (
    os.getenv("NEON_REST_KEY", "").strip()
    or os.getenv("NEON_API_KEY", "").strip()
    or os.getenv("NEON_SERVICE_KEY", "").strip()
)

USE_REST = bool(NEON_REST_URL) and not bool(NEON_DATABASE_URL)

if not NEON_DATABASE_URL and not NEON_REST_URL:
    raise RuntimeError(
        "Database connection URL not found. Set NEON_DATABASE_URL or NEON_REST_URL."
    )

if USE_REST and not NEON_REST_KEY:
    raise RuntimeError(
        "Neon REST URL configured but API key is missing. Set NEON_REST_KEY or NEON_API_KEY."
    )

REST_CLIENT: Optional[httpx.Client] = None
if NEON_REST_URL:
    REST_CLIENT = httpx.Client(
        base_url=NEON_REST_URL.rstrip("/"),
        headers={
            "Content-Type": "application/json",
            "apikey": NEON_REST_KEY,
            "Authorization": f"Bearer {NEON_REST_KEY}",
        },
        timeout=30.0,
    )


def get_connection():
    if not NEON_DATABASE_URL:
        raise RuntimeError("Direct database access is not configured.")

    return psycopg.connect(NEON_DATABASE_URL, autocommit=True, row_factory=dict_row)


def init_db():
    if USE_REST:
        return

    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS proposal_evaluation_results (
                        document_name TEXT PRIMARY KEY,
                        sector TEXT,
                        credibility_score DOUBLE PRECISION,
                        investment_prediction_score DOUBLE PRECISION,
                        saved_at TIMESTAMPTZ,
                        payload JSONB
                    );
                    """
                )
    except psycopg.errors.InsufficientPrivilege:
        print(
            "⚠️ Skipping table creation: DB user lacks CREATE privileges on schema public."
        )
    except Exception as exc:
        print("⚠️ init_db failed:", exc)
        raise


def _normalize_saved_at(value: Any) -> str:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, str):
        return value
    raise ValueError("saved_at must be a datetime or ISO timestamp string")


def save_proposal_evaluation(data: Dict[str, Any]) -> Dict[str, Any]:
    data = data.copy()
    data["saved_at"] = _normalize_saved_at(data.get("saved_at") or datetime.utcnow().isoformat())

    if not USE_REST:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO proposal_evaluation_results (
                        document_name,
                        sector,
                        credibility_score,
                        investment_prediction_score,
                        saved_at,
                        payload
                    ) VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (document_name) DO UPDATE SET
                        sector = EXCLUDED.sector,
                        credibility_score = EXCLUDED.credibility_score,
                        investment_prediction_score = EXCLUDED.investment_prediction_score,
                        saved_at = EXCLUDED.saved_at,
                        payload = EXCLUDED.payload
                    RETURNING document_name, sector, credibility_score, investment_prediction_score, saved_at
                    """,
                    (
                        data["document_name"],
                        data["sector"],
                        data["credibility_score"],
                        data["investment_prediction_score"],
                        data["saved_at"],
                        json.dumps(data),
                    ),
                )
                return cur.fetchone()

    assert REST_CLIENT is not None
    response = REST_CLIENT.post(
        "/proposal_evaluation_results?on_conflict=document_name",
        json=[data],
        headers={"Prefer": "return=representation"},
    )
    response.raise_for_status()
    items = response.json()
    return items[0] if items else {}


def get_proposal_evaluation(document_name: str) -> Optional[Dict[str, Any]]:
    if not USE_REST:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT document_name, sector, credibility_score, investment_prediction_score, saved_at FROM proposal_evaluation_results WHERE document_name = %s",
                    (document_name,),
                )
                return cur.fetchone()

    assert REST_CLIENT is not None
    response = REST_CLIENT.get(
        "/proposal_evaluation_results",
        params={
            "select": "document_name,sector,credibility_score,investment_prediction_score,saved_at",
            "document_name": f"eq.{document_name}",
        },
    )
    response.raise_for_status()
    items = response.json()
    return items[0] if items else None


def list_proposal_evaluations() -> List[Dict[str, Any]]:
    if not USE_REST:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT document_name, sector, credibility_score, investment_prediction_score, saved_at FROM proposal_evaluation_results ORDER BY saved_at DESC"
                )
                return cur.fetchall()

    assert REST_CLIENT is not None
    response = REST_CLIENT.get(
        "/proposal_evaluation_results",
        params={
            "select": "document_name,sector,credibility_score,investment_prediction_score,saved_at",
            "order": "saved_at.desc",
        },
    )
    response.raise_for_status()
    return response.json()

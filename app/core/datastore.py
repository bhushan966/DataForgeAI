"""
In-memory DataFrame store.
Tools read/write DataFrames here by job_id.
LLM never sees raw DataFrame — only column names and stats.
"""
import pandas as pd
from typing import Optional
from app.core.logging import get_logger

logger = get_logger(__name__)

# Main store — job_id → DataFrame
_dataframes: dict[str, pd.DataFrame] = {}

# Secondary files store — job_id → list of DataFrames (for multi-table)
_secondary_frames: dict[str, list[dict]] = {}

# Profile store — job_id → column profiles
_profiles: dict[str, list] = {}


# ── Primary DataFrame ──────────────────────────────────────

def get_df(job_id: str) -> pd.DataFrame:
    if job_id not in _dataframes:
        raise KeyError(f"No DataFrame found for job_id={job_id}")
    return _dataframes[job_id].copy()


def set_df(job_id: str, df: pd.DataFrame):
    _dataframes[job_id] = df.copy()
    logger.info(f"[Datastore] Updated df for job_id={job_id} | shape={df.shape}")


def df_exists(job_id: str) -> bool:
    return job_id in _dataframes


# ── Secondary DataFrames (multi-table uploads) ─────────────

def set_secondary_frames(job_id: str, frames: list[dict]):
    """
    Store additional uploaded files.
    frames = [{"name": "orders.csv", "df": DataFrame}, ...]
    """
    _secondary_frames[job_id] = [
        {"name": f["name"], "df": f["df"].copy()}
        for f in frames
    ]
    logger.info(f"[Datastore] Stored {len(frames)} secondary frames for job_id={job_id}")


def get_secondary_frames(job_id: str) -> list[dict]:
    return _secondary_frames.get(job_id, [])


def has_secondary_frames(job_id: str) -> bool:
    return job_id in _secondary_frames and len(_secondary_frames[job_id]) > 0


# ── Column Profile ─────────────────────────────────────────

def set_profile(job_id: str, profile: list):
    _profiles[job_id] = profile
    logger.info(f"[Datastore] Stored profile for job_id={job_id} | cols={len(profile)}")


def get_profile(job_id: str) -> list:
    return _profiles.get(job_id, [])


# ── Cleanup ────────────────────────────────────────────────

def cleanup_job(job_id: str):
    """Remove all data for a job — call after outputs are downloaded."""
    _dataframes.pop(job_id, None)
    _secondary_frames.pop(job_id, None)
    _profiles.pop(job_id, None)
    logger.info(f"[Datastore] Cleaned up job_id={job_id}")


# ── Snapshot for state serialization ──────────────────────

def get_df_summary(job_id: str) -> dict:
    """
    Returns a lightweight summary of the current DataFrame.
    This is what gets stored in LangGraph state — not the full df.
    """
    if not df_exists(job_id):
        return {}
    df = _dataframes[job_id]
    return {
        "shape": list(df.shape),
        "columns": df.columns.tolist(),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing": df.isnull().sum().to_dict(),
        "sample": df.head(3).to_dict(orient="records"),
    }
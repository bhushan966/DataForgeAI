"""
Join Agent tools.
Handles multi-table merging — detects join keys,
previews joins, executes them, validates results.
"""
import json
import pandas as pd
import numpy as np
from langchain_core.tools import tool
from app.core.datastore import (
    get_df, set_df, get_secondary_frames,
    has_secondary_frames, df_exists
)
from app.core.logging import get_logger

logger = get_logger(__name__)


@tool
def inspect_all_tables(job_id: str) -> str:
    """
    Inspect all uploaded tables — primary and secondary.
    Returns shape, columns, dtypes, and sample rows for each table.
    Always call this FIRST.

    Args:
        job_id: current job identifier
    """
    tables = {}

    # Primary table
    if df_exists(job_id):
        df = get_df(job_id)
        tables["primary"] = {
            "name": "primary_table",
            "shape": list(df.shape),
            "columns": df.columns.tolist(),
            "dtypes": df.dtypes.astype(str).to_dict(),
            "missing_pct": (df.isnull().mean() * 100).round(2).to_dict(),
            "sample": df.head(3).to_dict(orient="records"),
            "numeric_cols": df.select_dtypes(include=[np.number]).columns.tolist(),
            "categorical_cols": df.select_dtypes(include=["object"]).columns.tolist(),
        }

    # Secondary tables
    secondary = get_secondary_frames(job_id)
    for i, frame_info in enumerate(secondary):
        df = frame_info["df"]
        key = f"table_{i+1}"
        tables[key] = {
            "name": frame_info["name"],
            "shape": list(df.shape),
            "columns": df.columns.tolist(),
            "dtypes": df.dtypes.astype(str).to_dict(),
            "missing_pct": (df.isnull().mean() * 100).round(2).to_dict(),
            "sample": df.head(3).to_dict(orient="records"),
            "numeric_cols": df.select_dtypes(include=[np.number]).columns.tolist(),
            "categorical_cols": df.select_dtypes(include=["object"]).columns.tolist(),
        }

    result = {
        "status": "inspected",
        "total_tables": len(tables),
        "table_names": list(tables.keys()),
        "tables": tables,
        "has_secondary_tables": has_secondary_frames(job_id),
    }

    logger.info(f"[JoinTool] inspect_all_tables | job={job_id} | tables={len(tables)}")
    return json.dumps(result, default=str)


@tool
def find_join_keys(job_id: str, table_a: str, table_b: str) -> str:
    """
    Detect potential join keys between two tables.
    Looks for columns with matching names or similar patterns.
    Returns ranked candidates with uniqueness scores.

    Args:
        job_id: current job identifier
        table_a: first table identifier (primary | table_1 | table_2 ...)
        table_b: second table identifier
    """
    df_a = _get_table(job_id, table_a)
    df_b = _get_table(job_id, table_b)

    if df_a is None or df_b is None:
        return json.dumps({"status": "error", "message": "One or both tables not found"})

    cols_a = set(df_a.columns.str.lower())
    cols_b = set(df_b.columns.str.lower())

    candidates = []

    # Exact name matches
    exact_matches = cols_a & cols_b
    for col in exact_matches:
        col_a_orig = _get_original_col(df_a, col)
        col_b_orig = _get_original_col(df_b, col)

        if col_a_orig and col_b_orig:
            unique_a = df_a[col_a_orig].nunique() / max(len(df_a), 1)
            unique_b = df_b[col_b_orig].nunique() / max(len(df_b), 1)
            overlap = len(
                set(df_a[col_a_orig].dropna().astype(str)) &
                set(df_b[col_b_orig].dropna().astype(str))
            )

            candidates.append({
                "col_in_a": col_a_orig,
                "col_in_b": col_b_orig,
                "match_type": "exact_name",
                "uniqueness_in_a": round(unique_a, 3),
                "uniqueness_in_b": round(unique_b, 3),
                "value_overlap": overlap,
                "score": round((unique_a + unique_b) / 2 + min(overlap / 100, 1), 3),
            })

    # ID-like column patterns
    id_keywords = ["id", "key", "code", "uuid", "ref", "no", "num", "number"]
    for col_a in df_a.columns:
        for col_b in df_b.columns:
            col_a_lower = col_a.lower()
            col_b_lower = col_b.lower()
            if col_a_lower == col_b_lower:
                continue
            if any(kw in col_a_lower and kw in col_b_lower for kw in id_keywords):
                candidates.append({
                    "col_in_a": col_a,
                    "col_in_b": col_b,
                    "match_type": "id_pattern",
                    "score": 0.5,
                })

    candidates.sort(key=lambda x: x["score"], reverse=True)

    result = {
        "status": "keys_found",
        "table_a": table_a,
        "table_b": table_b,
        "candidates": candidates[:5],
        "best_key": candidates[0] if candidates else None,
        "recommendation": (
            f"Join on '{candidates[0]['col_in_a']}' = '{candidates[0]['col_in_b']}'"
            if candidates else "No clear join key found — consider cross join or manual specification"
        ),
    }

    logger.info(f"[JoinTool] find_join_keys | job={job_id} | candidates={len(candidates)}")
    return json.dumps(result, default=str)


@tool
def preview_join(
    job_id: str,
    table_a: str,
    table_b: str,
    key_a: str,
    key_b: str,
    join_type: str,
) -> str:
    """
    Preview the result of a proposed join without executing it.
    Shows expected shape, null counts, and sample rows.
    Always call this BEFORE execute_join.

    Args:
        job_id: current job identifier
        table_a: left table identifier
        table_b: right table identifier
        key_a: join key column in table_a
        key_b: join key column in table_b
        join_type: inner | left | right | outer
    """
    df_a = _get_table(job_id, table_a)
    df_b = _get_table(job_id, table_b)

    if df_a is None or df_b is None:
        return json.dumps({"status": "error", "message": "One or both tables not found"})

    try:
        merged = pd.merge(
            df_a, df_b,
            left_on=key_a,
            right_on=key_b,
            how=join_type,
            suffixes=("_left", "_right"),
        )

        rows_a, rows_b = len(df_a), len(df_b)
        rows_merged = len(merged)

        warnings = []
        if rows_merged > rows_a * 3:
            warnings.append(f"Row explosion: {rows_a} → {rows_merged} rows — possible many-to-many join")
        if rows_merged < rows_a * 0.5:
            warnings.append(f"Large row loss: {rows_a} → {rows_merged} rows — many non-matching keys")

        result = {
            "status": "preview",
            "join_type": join_type,
            "key_a": key_a,
            "key_b": key_b,
            "rows_table_a": rows_a,
            "rows_table_b": rows_b,
            "rows_after_join": rows_merged,
            "cols_after_join": merged.shape[1],
            "new_null_pct": round(merged.isnull().mean().mean() * 100, 2),
            "duplicate_cols": [c for c in merged.columns if c.endswith("_left") or c.endswith("_right")],
            "sample_rows": merged.head(3).to_dict(orient="records"),
            "warnings": warnings,
        }

    except Exception as e:
        result = {"status": "error", "message": str(e)}

    logger.info(f"[JoinTool] preview_join | job={job_id} | {table_a} {join_type} {table_b}")
    return json.dumps(result, default=str)


@tool
def execute_join(
    job_id: str,
    table_a: str,
    table_b: str,
    key_a: str,
    key_b: str,
    join_type: str,
) -> str:
    """
    Execute the join and update the primary dataframe in the datastore.
    Only call this after preview_join confirms the result looks good.

    Args:
        job_id: current job identifier
        table_a: left table identifier
        table_b: right table identifier
        key_a: join key column in table_a
        key_b: join key column in table_b
        join_type: inner | left | right | outer
    """
    df_a = _get_table(job_id, table_a)
    df_b = _get_table(job_id, table_b)

    if df_a is None or df_b is None:
        return json.dumps({"status": "error", "message": "One or both tables not found"})

    try:
        merged = pd.merge(
            df_a, df_b,
            left_on=key_a,
            right_on=key_b,
            how=join_type,
            suffixes=("_left", "_right"),
        )

        set_df(job_id, merged)

        result = {
            "status": "join_executed",
            "join_type": join_type,
            "key_a": key_a,
            "key_b": key_b,
            "rows_before": len(df_a),
            "rows_after": len(merged),
            "cols_before": df_a.shape[1],
            "cols_after": merged.shape[1],
            "duplicate_cols_created": [
                c for c in merged.columns
                if c.endswith("_left") or c.endswith("_right")
            ],
        }

    except Exception as e:
        result = {"status": "error", "message": str(e)}

    logger.info(f"[JoinTool] execute_join | job={job_id} | type={join_type}")
    return json.dumps(result, default=str)


@tool
def validate_join_result(job_id: str) -> str:
    """
    Validate the quality of the joined dataset.
    Checks for row explosion, excessive nulls, duplicate columns.

    Args:
        job_id: current job identifier
    """
    df = get_df(job_id)
    issues = []

    # Check for duplicate columns from join
    dup_cols = [c for c in df.columns if c.endswith("_left") or c.endswith("_right")]
    if dup_cols:
        issues.append({
            "type": "duplicate_columns",
            "severity": "warning",
            "columns": dup_cols,
            "fix": "Use drop_redundant_columns to clean these up",
        })

    # Check null percentage
    null_pct = df.isnull().mean().mean() * 100
    if null_pct > 30:
        issues.append({
            "type": "high_nulls",
            "severity": "warning",
            "null_pct": round(null_pct, 2),
            "fix": "Consider using inner join or investigating non-matching keys",
        })

    result = {
        "status": "validated",
        "shape": list(df.shape),
        "total_null_pct": round(null_pct, 2),
        "duplicate_columns": dup_cols,
        "issues": issues,
        "quality": "good" if len(issues) == 0 else "needs_attention",
    }

    logger.info(f"[JoinTool] validate_join | job={job_id} | issues={len(issues)}")
    return json.dumps(result)


@tool
def drop_redundant_columns(job_id: str, columns: list[str]) -> str:
    """
    Drop redundant columns created by the join (e.g. _left, _right suffixes).

    Args:
        job_id: current job identifier
        columns: list of column names to drop
    """
    df = get_df(job_id)
    cols_to_drop = [c for c in columns if c in df.columns]
    df.drop(columns=cols_to_drop, inplace=True)
    set_df(job_id, df)

    result = {
        "status": "dropped",
        "columns_dropped": cols_to_drop,
        "remaining_cols": df.shape[1],
    }

    logger.info(f"[JoinTool] drop_redundant | job={job_id} | dropped={len(cols_to_drop)}")
    return json.dumps(result)


@tool
def finalize_join(
    job_id: str,
    tables_merged: int,
    join_strategy: str,
    join_summary: str,
) -> str:
    """
    Mark join as complete and save summary.
    Call this as your FINAL action.

    Args:
        job_id: current job identifier
        tables_merged: how many tables were merged
        join_strategy: description of join strategy used
        join_summary: full explanation of join decisions
    """
    df = get_df(job_id)

    result = {
        "status": "join_complete",
        "job_id": job_id,
        "final_shape": {"rows": df.shape[0], "cols": df.shape[1]},
        "tables_merged": tables_merged,
        "join_strategy": join_strategy,
        "join_summary": join_summary,
        "final_columns": df.columns.tolist(),
    }

    logger.info(f"[JoinTool] finalize_join | job={job_id} | tables={tables_merged}")
    return json.dumps(result)


# ── Helper functions ───────────────────────────────────────

def _get_table(job_id: str, table_key: str):
    """Get a table by its key identifier."""
    if table_key == "primary":
        return get_df(job_id) if df_exists(job_id) else None

    secondary = get_secondary_frames(job_id)
    try:
        idx = int(table_key.replace("table_", "")) - 1
        return secondary[idx]["df"] if idx < len(secondary) else None
    except Exception:
        return None


def _get_original_col(df: pd.DataFrame, col_lower: str) -> str:
    """Find original column name from lowercase version."""
    for col in df.columns:
        if col.lower() == col_lower:
            return col
    return None
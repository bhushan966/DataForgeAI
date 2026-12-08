"""
Schema Agent tools — pure computation, zero decision logic.
LLM decides what to call and why. Tools just execute.
"""
import json
import pandas as pd
import numpy as np
from langchain_core.tools import tool
from app.core.datastore import get_df, set_profile, get_df_summary
from app.core.logging import get_logger

logger = get_logger(__name__)


@tool
def compute_basic_stats(job_id: str) -> str:
    """
    Compute basic dataset statistics.
    Returns shape, column names, dtypes, missing value counts,
    duplicate count, and memory usage.
    Always call this first.

    Args:
        job_id: current job identifier
    """
    df = get_df(job_id)
    total = df.shape[0] * df.shape[1]

    stats = {
        "shape": {"rows": df.shape[0], "cols": df.shape[1]},
        "columns": df.columns.tolist(),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_counts": df.isnull().sum().to_dict(),
        "missing_pct_per_col": (df.isnull().mean() * 100).round(2).to_dict(),
        "total_missing_pct": round(df.isnull().sum().sum() / total * 100, 2) if total > 0 else 0,
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_mb": round(df.memory_usage(deep=True).sum() / 1024 / 1024, 3),
    }

    logger.info(f"[SchemaTool] compute_basic_stats | job={job_id} | shape={df.shape}")
    return json.dumps(stats, default=str)


@tool
def profile_columns(job_id: str, columns: list[str]) -> str:
    """
    Profile specific columns in detail.
    Args:
        job_id: current job identifier
        columns: list of column names to profile
    """
    df = get_df(job_id)
    profiles = {}

    for col in columns:
        if col not in df.columns:
            continue

        series = df[col]
        profile = {
            "name": col,
            "dtype": str(series.dtype),
            "missing_pct": round(series.isnull().mean() * 100, 2),
            "unique_count": int(series.nunique()),
            "sample_values": [str(v) for v in series.dropna().head(3).tolist()],  # reduced to 3
        }

        if pd.api.types.is_numeric_dtype(series):
            profile.update({
                "min": round(float(series.min()), 3) if not pd.isna(series.min()) else None,
                "max": round(float(series.max()), 3) if not pd.isna(series.max()) else None,
                "mean": round(float(series.mean()), 3) if not pd.isna(series.mean()) else None,
                "skewness": round(float(series.skew()), 3) if not pd.isna(series.skew()) else None,
            })
            # removed median, std, zeros_pct, negative_pct to save tokens

        elif pd.api.types.is_object_dtype(series):
            top_vals = series.value_counts().head(3).to_dict()  # reduced to 3
            profile.update({
                "top_values": {str(k): int(v) for k, v in top_vals.items()},
            })
            # removed cardinality_ratio to save tokens

        profiles[col] = profile

    logger.info(f"[SchemaTool] profile_columns | job={job_id} | profiled {len(profiles)} cols")
    return json.dumps(profiles, default=str)

@tool
def detect_data_types(job_id: str) -> str:
    """
    Detect the true semantic type of every column.
    Goes beyond pandas dtype — detects: numeric, categorical,
    datetime, boolean, text (free text), identifier, constant.
    Returns recommended semantic type for each column.

    Args:
        job_id: current job identifier
    """
    df = get_df(job_id)
    type_map = {}

    for col in df.columns:
        series = df[col].dropna()
        unique_ratio = series.nunique() / max(len(series), 1)

        # Constant
        if series.nunique() <= 1:
            type_map[col] = {"semantic_type": "constant", "reason": "zero variance"}
            continue

        # Already numeric
        if pd.api.types.is_numeric_dtype(df[col]):
            if df[col].nunique() == 2:
                type_map[col] = {"semantic_type": "boolean", "reason": "only 2 unique numeric values"}
            else:
                type_map[col] = {"semantic_type": "numeric", "reason": "native numeric dtype"}
            continue

        # Already datetime
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            type_map[col] = {"semantic_type": "datetime", "reason": "native datetime dtype"}
            continue

        # String column — reason about it
        if pd.api.types.is_object_dtype(df[col]):
            # Try numeric cast
            numeric_attempt = pd.to_numeric(series, errors="coerce")
            if numeric_attempt.notna().mean() > 0.8:
                type_map[col] = {"semantic_type": "numeric", "reason": "numeric values stored as string"}
                continue

            # Try datetime cast
            try:
                pd.to_datetime(series.head(20), errors="raise")
                type_map[col] = {"semantic_type": "datetime", "reason": "datetime values stored as string"}
                continue
            except Exception:
                pass

            # Boolean-like
            unique_lower = set(series.str.lower().unique())
            bool_sets = [
                {"true", "false"}, {"yes", "no"}, {"1", "0"},
                {"t", "f"}, {"y", "n"}, {"male", "female"},
            ]
            if any(unique_lower.issubset(bs) for bs in bool_sets):
                type_map[col] = {"semantic_type": "boolean", "reason": "boolean-like string values"}
                continue

            # Identifier — high uniqueness + name pattern
            id_keywords = ["id", "uuid", "guid", "key", "code", "ref", "hash"]
            if unique_ratio > 0.95 and any(kw in col.lower() for kw in id_keywords):
                type_map[col] = {"semantic_type": "identifier", "reason": "high uniqueness + ID-like name"}
                continue

            # Free text — very high cardinality strings
            if unique_ratio > 0.5 and series.str.split().str.len().mean() > 3:
                type_map[col] = {"semantic_type": "text", "reason": "high cardinality + multi-word strings"}
                continue

            # Categorical — low to medium cardinality
            if unique_ratio < 0.05 or series.nunique() <= 50:
                type_map[col] = {"semantic_type": "categorical", "reason": f"low cardinality ({series.nunique()} unique values)"}
                continue

            type_map[col] = {"semantic_type": "categorical", "reason": "string column default"}

    logger.info(f"[SchemaTool] detect_data_types | job={job_id} | typed {len(type_map)} cols")
    return json.dumps(type_map)


@tool
def compute_correlations(job_id: str) -> str:
    """
    Compute correlations between all numeric columns.
    Returns top correlated pairs sorted by absolute correlation.
    Useful for detecting multicollinearity and feature relationships.

    Args:
        job_id: current job identifier
    """
    df = get_df(job_id)
    numeric_df = df.select_dtypes(include=[np.number])

    if numeric_df.shape[1] < 2:
        return json.dumps({"message": "Less than 2 numeric columns — correlation not applicable"})

    corr_matrix = numeric_df.corr().abs()
    pairs = []
    cols = corr_matrix.columns.tolist()

    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            pairs.append({
                "col_a": cols[i],
                "col_b": cols[j],
                "correlation": round(float(corr_matrix.iloc[i, j]), 4),
            })

    pairs.sort(key=lambda x: abs(x["correlation"]), reverse=True)

    result = {
        "top_pairs": pairs[:20],
        "high_correlation_pairs": [p for p in pairs if p["correlation"] > 0.8],
        "numeric_columns": cols,
    }

    logger.info(f"[SchemaTool] compute_correlations | job={job_id}")
    return json.dumps(result)


@tool
def detect_target_column(job_id: str, column_profiles: str) -> str:
    """
    Analyze columns and suggest the most likely target column.
    Considers column names, value distributions, cardinality, dtype,
    and position in the dataset (last column is often the target).
    Returns ranked candidates with reasoning.

    Args:
        job_id: current job identifier
        column_profiles: JSON string of column profiles from profile_columns
    """
    df = get_df(job_id)
    profiles = json.loads(column_profiles) if isinstance(column_profiles, str) else column_profiles
    candidates = []
    all_columns = df.columns.tolist()

    target_keywords = [
        "target", "label", "class", "output", "churn", "survived",
        "price", "salary", "revenue", "sales", "fraud", "default",
        "risk", "outcome", "result", "y", "dependent", "response",
        "purchase", "clicked", "converted", "approved", "diagnosed",
        "species", "category", "type", "group", "cluster", "segment",
        "status", "grade", "level", "rating", "score", "rank",
    ]

    for idx, col in enumerate(all_columns):
        profile = profiles.get(col, {})
        score = 0
        reasons = []
        col_lower = col.lower()
        unique_count = profile.get("unique_count", 0)
        total_count = profile.get("total_count", 1)
        dtype = str(profile.get("dtype", ""))

        # ── Name-based scoring ──────────────────────────────
        for kw in target_keywords:
            if kw == col_lower:
                score += 10
                reasons.append(f"exact name match: '{kw}'")
                break
            elif kw in col_lower:
                score += 5
                reasons.append(f"name contains '{kw}'")
                break

        # ── Position bonus — last column is often target ────
        if idx == len(all_columns) - 1:
            score += 4
            reasons.append("last column in dataset — conventionally the target")

        # ── Binary column — strong classification signal ────
        if unique_count == 2:
            score += 6
            reasons.append("binary column — classic classification target")

        # ── Low cardinality categorical — multiclass signal ─
        # e.g. species (3), grade (5), status (4)
        if 2 < unique_count <= 20 and "str" in dtype or "object" in dtype:
            score += 5
            reasons.append(f"low cardinality categorical ({unique_count} classes) — multiclass target signal")

        # ── Low cardinality integer — multiclass signal ─────
        if 2 < unique_count <= 20 and ("int" in dtype or "float" in dtype):
            # Check if values look like class labels (0,1,2 etc)
            sample = profile.get("sample_values", [])
            try:
                vals = [float(v) for v in sample]
                if all(v == int(v) for v in vals):
                    score += 4
                    reasons.append(f"low cardinality integer ({unique_count} values) — possible class labels")
            except Exception:
                pass

        # ── Continuous numeric — regression signal ──────────
        if unique_count > 50 and ("float" in dtype or "int" in dtype):
            score += 2
            reasons.append(f"continuous numeric ({unique_count} unique) — possible regression target")

        # ── Penalize identifiers ────────────────────────────
        id_keywords = ["id", "uuid", "guid", "key", "index", "ref", "hash", "code"]
        if any(kw in col_lower for kw in id_keywords):
            uniqueness_ratio = unique_count / max(total_count, 1)
            if uniqueness_ratio > 0.9:
                score -= 10
                reasons.append("penalized — looks like an identifier column")

        # ── Penalize feature-like names ──────────────────────
        feature_keywords = ["length", "width", "height", "weight", "age",
                            "size", "count", "amount", "duration", "distance"]
        if any(kw in col_lower for kw in feature_keywords):
            score -= 2
            reasons.append(f"penalized — name suggests a measurement/feature")

        if score > 0:
            candidates.append({
                "column": col,
                "score": score,
                "reasons": reasons,
                "unique_count": unique_count,
                "dtype": dtype,
                "position": idx,
            })

    candidates.sort(key=lambda x: x["score"], reverse=True)

    if candidates:
        top = candidates[0]
        result = {
            "top_candidate": top["column"],
            "confidence": "high" if top["score"] >= 8 else "medium" if top["score"] >= 4 else "low",
            "all_candidates": candidates[:5],
            "reasoning": f"Top candidate '{top['column']}' scored {top['score']} — reasons: {top['reasons']}",
        }
    else:
        result = {
            "top_candidate": None,
            "confidence": "none",
            "all_candidates": [],
            "reasoning": "No target column detected — dataset may be suitable for clustering or unsupervised learning",
        }

    logger.info(f"[SchemaTool] detect_target_column | job={job_id} | top={result['top_candidate']} | confidence={result['confidence']}")
    return json.dumps(result)


@tool
def detect_problem_type(
    job_id: str,
    target_column: str,
    is_time_series: bool = False
) -> str:
    """
    Determine the ML problem type based on the target column characteristics.
    Returns: classification | regression | clustering | anomaly_detection

    Args:
        job_id: current job identifier
        target_column: the identified target column name (or empty string if none)
        is_time_series: whether the dataset has sequential time-based data
    """
    df = get_df(job_id)

    if not target_column or target_column not in df.columns:
        result = {
            "problem_type": "clustering",
            "reasoning": "No target column identified — unsupervised learning",
            "sub_type": None,
        }
        return json.dumps(result)

    target = df[target_column].dropna()
    unique_count = target.nunique()
    is_numeric = pd.api.types.is_numeric_dtype(target)

    if unique_count == 2:
        result = {
            "problem_type": "classification",
            "sub_type": "binary",
            "reasoning": f"Target has exactly 2 unique values: {target.unique().tolist()}",
            "class_distribution": target.value_counts().to_dict(),
            "class_balance": round(target.value_counts(normalize=True).min(), 3),
        }

    elif 2 < unique_count <= 20 and not is_numeric:
        result = {
            "problem_type": "classification",
            "sub_type": "multiclass",
            "reasoning": f"Target has {unique_count} categorical classes",
            "classes": target.unique().tolist()[:10],
        }

    elif 2 < unique_count <= 20 and is_numeric:
        # Could be multiclass or regression — check if integer
        if target.apply(lambda x: float(x).is_integer()).all():
            result = {
                "problem_type": "classification",
                "sub_type": "multiclass",
                "reasoning": f"Target has {unique_count} integer classes",
                "classes": sorted(target.unique().tolist()),
            }
        else:
            result = {
                "problem_type": "regression",
                "sub_type": "continuous",
                "reasoning": f"Target has {unique_count} numeric values with decimals",
                "target_range": [float(target.min()), float(target.max())],
            }

    elif unique_count > 20 and is_numeric:
        result = {
            "problem_type": "regression",
            "sub_type": "continuous",
            "reasoning": f"Target is continuous numeric with {unique_count} unique values",
            "target_stats": {
                "min": float(target.min()),
                "max": float(target.max()),
                "mean": float(target.mean()),
                "skewness": float(target.skew()),
            }
        }

    else:
        result = {
            "problem_type": "clustering",
            "reasoning": "Cannot determine supervised target — defaulting to clustering",
        }

    if is_time_series:
        result["note"] = "Time series detected — consider sequence-aware models (LSTM, Prophet, ARIMA)"

    logger.info(f"[SchemaTool] detect_problem_type | job={job_id} | type={result['problem_type']}")
    return json.dumps(result, default=str)


@tool
def compute_quality_score(job_id: str) -> str:
    """
    Compute a 0-100 data quality score based on multiple dimensions:
    completeness, consistency, duplicates, variance, and type validity.

    Args:
        job_id: current job identifier
    """
    df = get_df(job_id)
    scores = {}
    deductions = []

    # Completeness — missing values
    missing_pct = df.isnull().mean().mean() * 100
    completeness = max(0, 100 - missing_pct * 2)
    scores["completeness"] = round(completeness, 1)
    if missing_pct > 10:
        deductions.append(f"High missing data: {missing_pct:.1f}%")

    # Duplicates
    dup_pct = df.duplicated().mean() * 100
    dedup_score = max(0, 100 - dup_pct * 3)
    scores["uniqueness"] = round(dedup_score, 1)
    if dup_pct > 5:
        deductions.append(f"Duplicate rows: {dup_pct:.1f}%")

    # Constant columns
    constant_cols = [c for c in df.columns if df[c].nunique() <= 1]
    variance_score = max(0, 100 - len(constant_cols) * 10)
    scores["variance"] = round(variance_score, 1)
    if constant_cols:
        deductions.append(f"Constant columns: {constant_cols}")

    # Overall score
    overall = round(
        completeness * 0.4 +
        dedup_score * 0.3 +
        variance_score * 0.3,
        1
    )

    result = {
        "overall_score": overall,
        "dimension_scores": scores,
        "deductions": deductions,
        "grade": "A" if overall >= 85 else "B" if overall >= 70 else "C" if overall >= 55 else "D",
    }

    logger.info(f"[SchemaTool] compute_quality_score | job={job_id} | score={overall}")
    return json.dumps(result)

@tool
def finalize_schema(
    job_id: str,
    target_column: str,
    problem_type: str,
    domain: str,
    is_time_series: bool,
    quality_score: float,
    reasoning_summary: str,
) -> str:
    """
    Save the final schema analysis to the datastore.
    Call this as the LAST tool after all analysis is complete.
    Do NOT pass schema_profile — it is built automatically from previous tool results.

    Args:
        job_id: current job identifier
        target_column: confirmed target column name
        problem_type: classification | regression | clustering | anomaly_detection
        domain: financial | healthcare | ecommerce | hr | biology | marketing | generic
        is_time_series: whether sequential time data detected (true or false)
        quality_score: overall data quality score 0-100
        reasoning_summary: brief summary of key findings
    """
    # Build profile from datastore automatically — no need for LLM to pass it
    df = get_df(job_id)
    profile = []
    for col in df.columns:
        series = df[col]
        col_profile = {
            "name": col,
            "dtype": str(series.dtype),
            "missing_pct": round(series.isnull().mean() * 100, 2),
            "unique_count": int(series.nunique()),
            "sample_values": [str(v) for v in series.dropna().head(3).tolist()],
        }
        profile.append(col_profile)

    set_profile(job_id, profile)

    result = {
        "status": "schema_finalized",
        "job_id": job_id,
        "target_column": target_column,
        "problem_type": problem_type,
        "domain": domain,
        "is_time_series": is_time_series,
        "quality_score": quality_score,
        "reasoning_summary": reasoning_summary,
        "profile_saved": True,
        "columns_profiled": len(profile),
    }

    logger.info(f"[SchemaTool] finalize_schema | job={job_id} | target={target_column} | type={problem_type}")
    return json.dumps(result)
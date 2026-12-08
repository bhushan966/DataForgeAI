"""
Feature Engineering Agent tools.
Pure computation — LLM decides what to create and why.
"""
import json
import pandas as pd
import numpy as np
from langchain_core.tools import tool
from app.core.datastore import get_df, set_df
from app.core.logging import get_logger

logger = get_logger(__name__)

@tool
def get_current_features(job_id: str) -> str:
    """
    Get current feature list with types, stats and sample values.
    Call this FIRST before creating any features.
    Only pass job_id — no other parameters needed.

    Args:
        job_id: current job identifier
    """
    df = get_df(job_id)
    features = {}

    for col in df.columns:
        series = df[col]
        info = {
            "dtype": str(series.dtype),
            "unique_count": int(series.nunique()),
            "missing_pct": round(series.isnull().mean() * 100, 2),
            "sample_values": [str(v) for v in series.dropna().head(3).tolist()],
        }
        if pd.api.types.is_numeric_dtype(series):
            info.update({
                "min": round(float(series.min()), 3) if not pd.isna(series.min()) else None,
                "max": round(float(series.max()), 3) if not pd.isna(series.max()) else None,
                "mean": round(float(series.mean()), 3) if not pd.isna(series.mean()) else None,
                "skewness": round(float(series.skew()), 3) if not pd.isna(series.skew()) else None,
            })
        features[col] = info

    result = {
        "shape": list(df.shape),
        "total_features": len(df.columns),
        "numeric_cols": df.select_dtypes(include=[np.number]).columns.tolist(),
        "categorical_cols": df.select_dtypes(include=["object", "category"]).columns.tolist(),
        "datetime_cols": df.select_dtypes(include=["datetime64"]).columns.tolist(),
        "features": features,
    }

    logger.info(f"[FETool] get_current_features | job={job_id} | cols={len(df.columns)}")
    return json.dumps(result, default=str)

@tool
def decompose_datetime_column(job_id: str, column: str) -> str:
    """
    Extract temporal features from a datetime column.
    Creates: year, month, day, dayofweek, quarter, is_weekend,
    is_month_start, is_month_end, hour (if time data exists).
    Original datetime column is dropped after decomposition.

    Args:
        job_id: current job identifier
        column: datetime column to decompose
    """
    df = get_df(job_id)

    if column not in df.columns:
        return json.dumps({"status": "error", "message": f"Column '{column}' not found"})

    try:
        if not pd.api.types.is_datetime64_any_dtype(df[column]):
            df[column] = pd.to_datetime(df[column], errors="coerce")

        created = []
        df[f"{column}_year"] = df[column].dt.year
        df[f"{column}_month"] = df[column].dt.month
        df[f"{column}_day"] = df[column].dt.day
        df[f"{column}_dayofweek"] = df[column].dt.dayofweek
        df[f"{column}_quarter"] = df[column].dt.quarter
        df[f"{column}_is_weekend"] = df[column].dt.dayofweek.isin([5, 6]).astype(int)
        df[f"{column}_is_month_start"] = df[column].dt.is_month_start.astype(int)
        df[f"{column}_is_month_end"] = df[column].dt.is_month_end.astype(int)

        created = [
            f"{column}_year", f"{column}_month", f"{column}_day",
            f"{column}_dayofweek", f"{column}_quarter",
            f"{column}_is_weekend", f"{column}_is_month_start",
            f"{column}_is_month_end"
        ]

        # Add hour if time component exists
        if df[column].dt.hour.sum() > 0:
            df[f"{column}_hour"] = df[column].dt.hour
            created.append(f"{column}_hour")

        df.drop(columns=[column], inplace=True)
        set_df(job_id, df)

        result = {
            "status": "decomposed",
            "original_column": column,
            "features_created": created,
            "total_new_features": len(created),
        }
    except Exception as e:
        result = {"status": "error", "message": str(e)}

    logger.info(f"[FETool] decompose_datetime | job={job_id} | col={column}")
    return json.dumps(result)


@tool
def create_interaction_features(
    job_id: str,
    column_a: str,
    column_b: str,
    operation: str,
) -> str:
    """
    Create an interaction feature between two numeric columns.

    Operations:
    - multiply: col_a * col_b (captures joint effect)
    - divide: col_a / col_b (captures ratio relationship)
    - add: col_a + col_b
    - subtract: col_a - col_b

    Args:
        job_id: current job identifier
        column_a: first numeric column
        column_b: second numeric column
        operation: multiply | divide | add | subtract
    """
    df = get_df(job_id)

    for col in [column_a, column_b]:
        if col not in df.columns:
            return json.dumps({"status": "error", "message": f"Column '{col}' not found"})
        if not pd.api.types.is_numeric_dtype(df[col]):
            return json.dumps({"status": "error", "message": f"Column '{col}' is not numeric"})

    op_map = {
        "multiply": f"{column_a}_x_{column_b}",
        "divide": f"{column_a}_div_{column_b}",
        "add": f"{column_a}_plus_{column_b}",
        "subtract": f"{column_a}_minus_{column_b}",
    }

    new_col = op_map.get(operation, f"{column_a}_{operation}_{column_b}")

    try:
        if operation == "multiply":
            df[new_col] = df[column_a] * df[column_b]
        elif operation == "divide":
            df[new_col] = df[column_a] / (df[column_b].replace(0, np.nan) + 1e-8)
        elif operation == "add":
            df[new_col] = df[column_a] + df[column_b]
        elif operation == "subtract":
            df[new_col] = df[column_a] - df[column_b]
        else:
            return json.dumps({"status": "error", "message": f"Unknown operation: {operation}"})

        set_df(job_id, df)

        result = {
            "status": "created",
            "new_feature": new_col,
            "operation": operation,
            "sample_values": [round(float(v), 4) for v in df[new_col].dropna().head(3).tolist()],
        }
    except Exception as e:
        result = {"status": "error", "message": str(e)}

    logger.info(f"[FETool] create_interaction | job={job_id} | {new_col}")
    return json.dumps(result, default=str)


@tool
def apply_log_transform(job_id: str, column: str) -> str:
    """
    Apply log1p transform to a right-skewed numeric column.
    Use when skewness > 1.0 AND all values are non-negative.
    Creates a new column '{column}_log1p' and keeps original.

    Args:
        job_id: current job identifier
        column: numeric column to transform
    """
    df = get_df(job_id)

    if column not in df.columns:
        return json.dumps({"status": "error", "message": f"Column '{column}' not found"})

    if not pd.api.types.is_numeric_dtype(df[column]):
        return json.dumps({"status": "error", "message": f"Column '{column}' is not numeric"})

    if df[column].min() < 0:
        return json.dumps({
            "status": "skipped",
            "message": f"Column '{column}' has negative values — log transform not applicable"
        })

    skewness_before = round(float(df[column].skew()), 3)
    new_col = f"{column}_log1p"
    df[new_col] = np.log1p(df[column])
    skewness_after = round(float(df[new_col].skew()), 3)
    set_df(job_id, df)

    result = {
        "status": "transformed",
        "original_column": column,
        "new_column": new_col,
        "skewness_before": skewness_before,
        "skewness_after": skewness_after,
        "improvement": round(abs(skewness_before) - abs(skewness_after), 3),
    }

    logger.info(f"[FETool] apply_log_transform | job={job_id} | col={column} | skew {skewness_before}→{skewness_after}")
    return json.dumps(result)


@tool
def create_polynomial_features(
    job_id: str,
    column: str,
    degree: int,
) -> str:
    """
    Create polynomial features (squared, cubed) for a numeric column.
    Useful for capturing non-linear relationships.
    Only use degree 2 or 3 — higher degrees cause overfitting.

    Args:
        job_id: current job identifier
        column: numeric column
        degree: 2 (squared) or 3 (cubed)
    """
    df = get_df(job_id)

    if column not in df.columns:
        return json.dumps({"status": "error", "message": f"Column '{column}' not found"})

    if degree not in [2, 3]:
        return json.dumps({"status": "error", "message": "Degree must be 2 or 3"})

    created = []
    for d in range(2, degree + 1):
        new_col = f"{column}_pow{d}"
        df[new_col] = df[column] ** d
        created.append(new_col)

    set_df(job_id, df)

    result = {
        "status": "created",
        "original_column": column,
        "features_created": created,
        "degree": degree,
    }

    logger.info(f"[FETool] create_polynomial | job={job_id} | col={column} | degree={degree}")
    return json.dumps(result)


@tool
def create_binning_features(
    job_id: str,
    column: str,
    n_bins: int,
    strategy: str,
) -> str:
    """
    Bin a continuous column into discrete categories.
    Creates a new '{column}_bin' column.

    Strategies:
    - quantile: equal-frequency bins (same number of rows per bin)
    - uniform: equal-width bins (same range per bin)

    Args:
        job_id: current job identifier
        column: continuous numeric column to bin
        n_bins: number of bins (3, 4, or 5 recommended)
        strategy: quantile | uniform
    """
    df = get_df(job_id)

    if column not in df.columns:
        return json.dumps({"status": "error", "message": f"Column '{column}' not found"})

    new_col = f"{column}_bin"

    try:
        if strategy == "quantile":
            df[new_col] = pd.qcut(
                df[column], q=n_bins, labels=False, duplicates="drop"
            )
        elif strategy == "uniform":
            df[new_col] = pd.cut(
                df[column], bins=n_bins, labels=False
            )
        else:
            return json.dumps({"status": "error", "message": f"Unknown strategy: {strategy}"})

        set_df(job_id, df)

        result = {
            "status": "created",
            "original_column": column,
            "new_column": new_col,
            "n_bins": n_bins,
            "strategy": strategy,
            "bin_distribution": df[new_col].value_counts().to_dict(),
        }
    except Exception as e:
        result = {"status": "error", "message": str(e)}

    logger.info(f"[FETool] create_binning | job={job_id} | col={column} | bins={n_bins}")
    return json.dumps(result, default=str)


@tool
def extract_text_features(job_id: str, column: str) -> str:
    """
    Extract structural features from a text column.
    Creates: char_count, word_count, avg_word_length, has_numbers, has_special_chars.

    Args:
        job_id: current job identifier
        column: text/string column to extract features from
    """
    df = get_df(job_id)

    if column not in df.columns:
        return json.dumps({"status": "error", "message": f"Column '{column}' not found"})

    text_series = df[column].astype(str)
    created = []

    df[f"{column}_char_count"] = text_series.str.len()
    df[f"{column}_word_count"] = text_series.str.split().str.len()
    df[f"{column}_avg_word_len"] = (
        text_series.str.len() / (text_series.str.split().str.len() + 1e-8)
    ).round(2)
    df[f"{column}_has_numbers"] = text_series.str.contains(r"\d", regex=True).astype(int)
    df[f"{column}_has_special"] = text_series.str.contains(
        r"[^a-zA-Z0-9\s]", regex=True
    ).astype(int)

    created = [
        f"{column}_char_count",
        f"{column}_word_count",
        f"{column}_avg_word_len",
        f"{column}_has_numbers",
        f"{column}_has_special",
    ]

    set_df(job_id, df)

    result = {
        "status": "created",
        "original_column": column,
        "features_created": created,
    }

    logger.info(f"[FETool] extract_text_features | job={job_id} | col={column}")
    return json.dumps(result)


@tool
def create_date_diff_feature(
    job_id: str,
    column_a: str,
    column_b: str,
) -> str:
    """
    Compute the difference in days between two datetime columns.
    Creates a new '{column_a}_vs_{column_b}_days' feature.
    Useful for computing tenure, age of account, days since last purchase etc.

    Args:
        job_id: current job identifier
        column_a: first datetime column (more recent date)
        column_b: second datetime column (older date)
    """
    df = get_df(job_id)

    for col in [column_a, column_b]:
        if col not in df.columns:
            return json.dumps({"status": "error", "message": f"Column '{col}' not found"})

    try:
        dt_a = pd.to_datetime(df[column_a], errors="coerce")
        dt_b = pd.to_datetime(df[column_b], errors="coerce")
        new_col = f"{column_a}_vs_{column_b}_days"
        df[new_col] = (dt_a - dt_b).dt.days
        set_df(job_id, df)

        result = {
            "status": "created",
            "new_feature": new_col,
            "mean_days": round(float(df[new_col].mean()), 1) if not pd.isna(df[new_col].mean()) else None,
            "min_days": int(df[new_col].min()) if not pd.isna(df[new_col].min()) else None,
            "max_days": int(df[new_col].max()) if not pd.isna(df[new_col].max()) else None,
        }
    except Exception as e:
        result = {"status": "error", "message": str(e)}

    logger.info(f"[FETool] create_date_diff | job={job_id} | {column_a} vs {column_b}")
    return json.dumps(result, default=str)


@tool
def create_aggregation_features(
    job_id: str,
    group_column: str,
    agg_column: str,
    agg_functions: list[str],
) -> str:
    """
    Create group-by aggregation features.
    For example: mean salary per department, count of orders per customer.
    Creates new columns named '{group_column}_{agg_column}_{function}'.

    Args:
        job_id: current job identifier
        group_column: categorical column to group by
        agg_column: numeric column to aggregate
        agg_functions: list of functions — mean | median | std | min | max | count
    """
    df = get_df(job_id)

    for col in [group_column, agg_column]:
        if col not in df.columns:
            return json.dumps({"status": "error", "message": f"Column '{col}' not found"})

    valid_funcs = ["mean", "median", "std", "min", "max", "count"]
    agg_functions = [f for f in agg_functions if f in valid_funcs]

    if not agg_functions:
        return json.dumps({"status": "error", "message": "No valid aggregation functions provided"})

    created = []
    for func in agg_functions:
        new_col = f"{group_column}_{agg_column}_{func}"
        agg = df.groupby(group_column)[agg_column].agg(func)
        df[new_col] = df[group_column].map(agg)
        created.append(new_col)

    set_df(job_id, df)

    result = {
        "status": "created",
        "group_column": group_column,
        "agg_column": agg_column,
        "features_created": created,
    }

    logger.info(f"[FETool] create_aggregation | job={job_id} | group={group_column} agg={agg_column}")
    return json.dumps(result)


@tool
def drop_engineered_feature(job_id: str, column: str, reason: str) -> str:
    """
    Drop a feature that was created but adds no value.
    Use this if a created feature has too many nulls or zero variance.

    Args:
        job_id: current job identifier
        column: column to drop
        reason: why this feature is being dropped
    """
    df = get_df(job_id)

    if column not in df.columns:
        return json.dumps({"status": "skipped", "message": f"Column '{column}' not found"})

    df.drop(columns=[column], inplace=True)
    set_df(job_id, df)

    result = {
        "status": "dropped",
        "column": column,
        "reason": reason,
        "remaining_cols": df.shape[1],
    }

    logger.info(f"[FETool] drop_engineered_feature | job={job_id} | col={column}")
    return json.dumps(result)


@tool
def finalize_feature_engineering(
    job_id: str,
    summary: str,
    features_created: str,
) -> str:
    """
    Mark feature engineering as complete.
    Call this as your FINAL action.

    Args:
        job_id: current job identifier
        summary: description of what features were created and why
        features_created: comma-separated list of new feature names
    """
    df = get_df(job_id)

    result = {
        "status": "feature_engineering_complete",
        "job_id": job_id,
        "final_shape": {"rows": df.shape[0], "cols": df.shape[1]},
        "summary": summary,
        "features_created": [f.strip() for f in features_created.split(",") if f.strip()],
        "all_columns": df.columns.tolist(),
    }

    logger.info(f"[FETool] finalize_feature_engineering | job={job_id} | shape={df.shape}")
    return json.dumps(result)
"""
Cleaning Agent tools — pure computation, zero decision logic.
LLM decides what to call. Tools just execute and report back.
"""
import json
import pandas as pd
import numpy as np
from langchain_core.tools import tool
from app.core.datastore import get_df, set_df
from app.core.logging import get_logger

logger = get_logger(__name__)


@tool
def get_dataframe_info(job_id: str) -> str:
    """
    Get current state of the dataframe — shape, columns,
    dtypes, missing counts, sample rows, duplicate count.
    Always call this first before any cleaning operations.

    Args:
        job_id: current job identifier
    """
    df = get_df(job_id)
    total_cells = df.shape[0] * df.shape[1]

    info = {
        "shape": {"rows": df.shape[0], "cols": df.shape[1]},
        "columns": df.columns.tolist(),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_per_column": df.isnull().sum().to_dict(),
        "missing_pct_per_column": (df.isnull().mean() * 100).round(2).to_dict(),
        "total_missing_pct": round(df.isnull().sum().sum() / max(total_cells, 1) * 100, 2),
        "duplicate_rows": int(df.duplicated().sum()),
        "sample_rows": df.head(3).to_dict(orient="records"),
        "numeric_columns": df.select_dtypes(include=[np.number]).columns.tolist(),
        "categorical_columns": df.select_dtypes(include=["object", "category"]).columns.tolist(),
    }

    logger.info(f"[CleaningTool] get_dataframe_info | job={job_id} | shape={df.shape}")
    return json.dumps(info, default=str)


@tool
def check_missing_values(job_id: str) -> str:
    """
    Detailed missing value analysis for every column.
    Returns missing count, percentage, dtype, and recommended action
    for each column that has missing values.

    Args:
        job_id: current job identifier
    """
    df = get_df(job_id)
    missing_report = {}

    for col in df.columns:
        missing_count = int(df[col].isnull().sum())
        if missing_count == 0:
            continue

        missing_pct = round(df[col].isnull().mean() * 100, 2)
        dtype = str(df[col].dtype)

        # Compute distribution info for numeric
        extra = {}
        if pd.api.types.is_numeric_dtype(df[col]):
            non_null = df[col].dropna()
            extra = {
                "mean": round(float(non_null.mean()), 4) if len(non_null) > 0 else None,
                "median": round(float(non_null.median()), 4) if len(non_null) > 0 else None,
                "skewness": round(float(non_null.skew()), 4) if len(non_null) > 0 else None,
            }
        elif pd.api.types.is_object_dtype(df[col]):
            mode_vals = df[col].mode()
            extra = {
                "mode": str(mode_vals[0]) if len(mode_vals) > 0 else None,
                "unique_count": int(df[col].nunique()),
            }

        missing_report[col] = {
            "missing_count": missing_count,
            "missing_pct": missing_pct,
            "dtype": dtype,
            **extra,
        }

    logger.info(f"[CleaningTool] check_missing_values | job={job_id} | cols_with_missing={len(missing_report)}")
    return json.dumps(missing_report, default=str)


@tool
def drop_column(job_id: str, column: str, reason: str) -> str:
    """
    Drop a column from the dataset permanently.
    Use when: missing% > 60%, zero variance, identifier column,
    or column is irrelevant to the ML task.

    Args:
        job_id: current job identifier
        column: name of column to drop
        reason: clear explanation of why this column is being dropped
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
        "remaining_rows": df.shape[0],
    }

    logger.info(f"[CleaningTool] drop_column | job={job_id} | col={column} | reason={reason}")
    return json.dumps(result)


@tool
def impute_column(
    job_id: str,
    column: str,
    strategy: str,
    constant_value: str = None,
) -> str:
    """
    Impute missing values in a column using the specified strategy.
    Call add_missing_indicator BEFORE this if missing% is between 5-60%.

    Args:
        job_id: current job identifier
        column: column name to impute
        strategy: median | mean | mode | constant | ffill | bfill
        constant_value: value to use if strategy is 'constant'
    """
    df = get_df(job_id)

    if column not in df.columns:
        return json.dumps({"status": "error", "message": f"Column '{column}' not found"})

    missing_before = int(df[column].isnull().sum())
    if missing_before == 0:
        return json.dumps({"status": "skipped", "message": "No missing values found"})

    if strategy == "median":
        fill_val = df[column].median()
        df[column].fillna(fill_val, inplace=True)
    elif strategy == "mean":
        fill_val = df[column].mean()
        df[column].fillna(fill_val, inplace=True)
    elif strategy == "mode":
        mode_vals = df[column].mode()
        fill_val = mode_vals[0] if len(mode_vals) > 0 else "Unknown"
        df[column].fillna(fill_val, inplace=True)
    elif strategy == "constant":
        fill_val = constant_value if constant_value else "Unknown"
        df[column].fillna(fill_val, inplace=True)
    elif strategy == "ffill":
        df[column].fillna(method="ffill", inplace=True)
        df[column].fillna(method="bfill", inplace=True)
    elif strategy == "bfill":
        df[column].fillna(method="bfill", inplace=True)
        df[column].fillna(method="ffill", inplace=True)
    else:
        return json.dumps({"status": "error", "message": f"Unknown strategy: {strategy}"})

    missing_after = int(df[column].isnull().sum())
    set_df(job_id, df)

    result = {
        "status": "imputed",
        "column": column,
        "strategy": strategy,
        "missing_before": missing_before,
        "missing_after": missing_after,
        "fill_value": str(fill_val) if strategy not in ["ffill", "bfill"] else strategy,
    }

    logger.info(f"[CleaningTool] impute_column | job={job_id} | col={column} | strategy={strategy}")
    return json.dumps(result, default=str)


@tool
def add_missing_indicator(job_id: str, column: str) -> str:
    """
    Add a binary indicator column '{column}_was_missing' BEFORE imputing.
    Use this when missing% is between 5% and 60% to preserve the
    missingness signal — the fact that a value was missing can itself
    be informative for the model.

    Args:
        job_id: current job identifier
        column: column name to create indicator for
    """
    df = get_df(job_id)

    if column not in df.columns:
        return json.dumps({"status": "error", "message": f"Column '{column}' not found"})

    indicator_col = f"{column}_was_missing"
    if indicator_col in df.columns:
        return json.dumps({"status": "skipped", "message": f"Indicator '{indicator_col}' already exists"})

    df[indicator_col] = df[column].isnull().astype(int)
    missing_count = int(df[indicator_col].sum())
    set_df(job_id, df)

    result = {
        "status": "indicator_added",
        "indicator_column": indicator_col,
        "missing_rows_flagged": missing_count,
        "total_rows": len(df),
    }

    logger.info(f"[CleaningTool] add_missing_indicator | job={job_id} | col={indicator_col} | flagged={missing_count}")
    return json.dumps(result)


@tool
def remove_duplicates(job_id: str) -> str:
    """
    Remove exact duplicate rows from the dataset.
    Always call this during cleaning.

    Args:
        job_id: current job identifier
    """
    df = get_df(job_id)
    rows_before = len(df)
    df.drop_duplicates(inplace=True)
    df.reset_index(drop=True, inplace=True)
    rows_after = len(df)
    removed = rows_before - rows_after
    set_df(job_id, df)

    result = {
        "status": "completed",
        "rows_before": rows_before,
        "rows_after": rows_after,
        "duplicates_removed": removed,
    }

    logger.info(f"[CleaningTool] remove_duplicates | job={job_id} | removed={removed}")
    return json.dumps(result)


@tool
def detect_and_handle_outliers(
    job_id: str,
    column: str,
    action: str,
) -> str:
    """
    Detect outliers using IQR method and handle them.
    First understand the outlier percentage, then decide the action.

    Actions:
    - 'report_only': just report stats, take no action (call first to assess)
    - 'winsorize': cap values at IQR fences (good when outlier% < 5%)
    - 'flag': add {column}_is_outlier binary column (good when outlier% >= 5%)
    - 'remove': drop outlier rows (only for clear data entry errors)

    Args:
        job_id: current job identifier
        column: numeric column to analyze
        action: report_only | winsorize | flag | remove
    """
    df = get_df(job_id)

    if column not in df.columns:
        return json.dumps({"status": "error", "message": f"Column '{column}' not found"})

    if not pd.api.types.is_numeric_dtype(df[column]):
        return json.dumps({"status": "error", "message": f"Column '{column}' is not numeric"})

    series = df[column].dropna()
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outlier_mask = (df[column] < lower) | (df[column] > upper)
    outlier_count = int(outlier_mask.sum())
    outlier_pct = round(outlier_mask.mean() * 100, 2)

    stats = {
        "column": column,
        "outlier_count": outlier_count,
        "outlier_pct": outlier_pct,
        "lower_fence": round(float(lower), 4),
        "upper_fence": round(float(upper), 4),
        "min_value": round(float(df[column].min()), 4),
        "max_value": round(float(df[column].max()), 4),
    }

    if action == "report_only":
        result = {"status": "reported", "action_taken": "none", **stats}

    elif action == "winsorize":
        df[column] = df[column].clip(lower=lower, upper=upper)
        set_df(job_id, df)
        result = {"status": "winsorized", "action_taken": "capped at IQR fences", **stats}

    elif action == "flag":
        flag_col = f"{column}_is_outlier"
        df[flag_col] = outlier_mask.astype(int)
        set_df(job_id, df)
        result = {"status": "flagged", "action_taken": f"added {flag_col}", **stats}

    elif action == "remove":
        rows_before = len(df)
        df = df[~outlier_mask].reset_index(drop=True)
        set_df(job_id, df)
        result = {
            "status": "removed",
            "action_taken": f"dropped {rows_before - len(df)} outlier rows",
            **stats
        }

    else:
        result = {"status": "error", "message": f"Unknown action: {action}"}

    logger.info(f"[CleaningTool] detect_and_handle_outliers | job={job_id} | col={column} | action={action} | outlier%={outlier_pct}")
    return json.dumps(result, default=str)


@tool
def fix_data_type(job_id: str, column: str, target_type: str) -> str:
    """
    Cast a column to the correct data type.
    Use when a column has the wrong dtype — e.g. numeric stored as string.

    Args:
        job_id: current job identifier
        column: column to fix
        target_type: numeric | datetime | boolean | categorical | string
    """
    df = get_df(job_id)

    if column not in df.columns:
        return json.dumps({"status": "error", "message": f"Column '{column}' not found"})

    original_dtype = str(df[column].dtype)

    try:
        if target_type == "numeric":
            df[column] = pd.to_numeric(df[column], errors="coerce")
        elif target_type == "datetime":
            df[column] = pd.to_datetime(df[column], errors="coerce")
        elif target_type == "boolean":
            bool_map = {
                "true": True, "false": False,
                "yes": True, "no": False,
                "1": True, "0": False,
                "t": True, "f": False,
                "y": True, "n": False,
            }
            df[column] = df[column].astype(str).str.lower().map(bool_map)
        elif target_type == "categorical":
            df[column] = df[column].astype("category")
        elif target_type == "string":
            df[column] = df[column].astype(str)
        else:
            return json.dumps({"status": "error", "message": f"Unknown type: {target_type}"})

        set_df(job_id, df)

        result = {
            "status": "converted",
            "column": column,
            "from_dtype": original_dtype,
            "to_dtype": str(df[column].dtype),
            "target_type": target_type,
        }
    except Exception as e:
        result = {"status": "error", "message": str(e)}

    logger.info(f"[CleaningTool] fix_data_type | job={job_id} | col={column} | {original_dtype} → {target_type}")
    return json.dumps(result)


@tool
def normalize_text_column(job_id: str, column: str) -> str:
    """
    Normalize a text/string column:
    - Strip leading/trailing whitespace
    - Lowercase all values
    - Remove extra internal spaces
    - Fix common encoding issues

    Args:
        job_id: current job identifier
        column: string column to normalize
    """
    df = get_df(job_id)

    if column not in df.columns:
        return json.dumps({"status": "error", "message": f"Column '{column}' not found"})

    before_unique = int(df[column].nunique())
    df[column] = (
        df[column]
        .astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .str.encode("ascii", errors="ignore")
        .str.decode("ascii")
    )
    after_unique = int(df[column].nunique())
    set_df(job_id, df)

    result = {
        "status": "normalized",
        "column": column,
        "unique_before": before_unique,
        "unique_after": after_unique,
        "sample_values": df[column].dropna().head(5).tolist(),
    }

    logger.info(f"[CleaningTool] normalize_text_column | job={job_id} | col={column}")
    return json.dumps(result)


@tool
def drop_rows_where_target_null(job_id: str, target_column: str) -> str:
    """
    Drop rows where the target column is null.
    ALWAYS use this instead of imputing the target column.
    A target value must be known — never impute it.

    Args:
        job_id: current job identifier
        target_column: name of the target/label column
    """
    df = get_df(job_id)

    if target_column not in df.columns:
        return json.dumps({"status": "skipped", "message": f"Target column '{target_column}' not found"})

    null_count = int(df[target_column].isnull().sum())
    if null_count == 0:
        return json.dumps({"status": "skipped", "message": "No null values in target column"})

    rows_before = len(df)
    df.dropna(subset=[target_column], inplace=True)
    df.reset_index(drop=True, inplace=True)
    set_df(job_id, df)

    result = {
        "status": "dropped",
        "target_column": target_column,
        "rows_dropped": null_count,
        "rows_before": rows_before,
        "rows_after": len(df),
    }

    logger.info(f"[CleaningTool] drop_rows_where_target_null | job={job_id} | dropped={null_count}")
    return json.dumps(result)


@tool
def finalize_cleaning(
    job_id: str,
    summary: str,
    columns_dropped: str,
    columns_imputed: str,
    outliers_handled: str,
) -> str:
    """
    Mark cleaning as complete and save a summary.
    Call this as your FINAL action after all cleaning steps are done.

    Args:
        job_id: current job identifier
        summary: brief description of everything that was cleaned
        columns_dropped: comma-separated list of dropped columns
        columns_imputed: comma-separated list of imputed columns
        outliers_handled: comma-separated list of columns where outliers were handled
    """
    df = get_df(job_id)

    result = {
        "status": "cleaning_complete",
        "job_id": job_id,
        "final_shape": {"rows": df.shape[0], "cols": df.shape[1]},
        "summary": summary,
        "columns_dropped": [c.strip() for c in columns_dropped.split(",") if c.strip()],
        "columns_imputed": [c.strip() for c in columns_imputed.split(",") if c.strip()],
        "outliers_handled": [c.strip() for c in outliers_handled.split(",") if c.strip()],
        "remaining_missing": int(df.isnull().sum().sum()),
        "remaining_nulls_per_col": df.isnull().sum().to_dict(),
    }

    logger.info(f"[CleaningTool] finalize_cleaning | job={job_id} | shape={df.shape}")
    return json.dumps(result, default=str)
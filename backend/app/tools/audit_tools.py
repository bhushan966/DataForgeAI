"""
Quality Auditor Agent tools.
Validates the final processed dataset before handoff to ML engineer.
"""
import json
import pandas as pd
import numpy as np
from langchain_core.tools import tool
from app.core.datastore import get_df, df_exists
from app.core.logging import get_logger

logger = get_logger(__name__)


@tool
def check_null_values(job_id: str) -> str:
    """
    Check for remaining null values in the processed dataset
    and all splits (train/val/test).
    Returns per-column null counts and percentages.

    Args:
        job_id: current job identifier
    """
    results = {}

    for split in ["", "_train", "_val", "_test"]:
        key = f"{job_id}{split}"
        split_name = split.strip("_") or "full"

        if not df_exists(key):
            continue

        df = get_df(key)
        null_cols = {}

        for col in df.columns:
            null_count = int(df[col].isnull().sum())
            if null_count > 0:
                null_cols[col] = {
                    "null_count": null_count,
                    "null_pct": round(df[col].isnull().mean() * 100, 2),
                }

        results[split_name] = {
            "shape": list(df.shape),
            "columns_with_nulls": null_cols,
            "total_null_cells": sum(v["null_count"] for v in null_cols.values()),
            "has_nulls": len(null_cols) > 0,
        }

    issues = []
    for split_name, info in results.items():
        if info["has_nulls"]:
            for col, stats in info["columns_with_nulls"].items():
                severity = "critical" if stats["null_pct"] > 5 else "warning"
                issues.append({
                    "severity": severity,
                    "split": split_name,
                    "column": col,
                    "null_pct": stats["null_pct"],
                    "message": f"{stats['null_pct']}% nulls remain in '{col}' ({split_name})",
                })

    result = {
        "status": "checked",
        "check": "null_values",
        "split_results": results,
        "issues": issues,
        "passed": len([i for i in issues if i["severity"] == "critical"]) == 0,
    }

    logger.info(f"[AuditTool] check_nulls | job={job_id} | issues={len(issues)}")
    return json.dumps(result, default=str)


@tool
def check_infinite_values(job_id: str) -> str:
    """
    Check for infinite or extremely large values in numeric columns.
    These cause most sklearn models to fail silently or crash.

    Args:
        job_id: current job identifier
    """
    issues = []

    for split in ["", "_train", "_val", "_test"]:
        key = f"{job_id}{split}"
        split_name = split.strip("_") or "full"

        if not df_exists(key):
            continue

        df = get_df(key)
        numeric_df = df.select_dtypes(include=[np.number])

        for col in numeric_df.columns:
            inf_count = int(np.isinf(numeric_df[col]).sum())
            extreme_count = int((np.abs(numeric_df[col]) > 1e15).sum())

            if inf_count > 0:
                issues.append({
                    "severity": "critical",
                    "split": split_name,
                    "column": col,
                    "type": "infinite",
                    "count": inf_count,
                    "message": f"{inf_count} infinite values in '{col}' ({split_name})",
                    "fix": "Likely caused by division by zero in feature engineering",
                })

            if extreme_count > 0:
                issues.append({
                    "severity": "warning",
                    "split": split_name,
                    "column": col,
                    "type": "extreme",
                    "count": extreme_count,
                    "message": f"{extreme_count} extremely large values (>1e15) in '{col}'",
                    "fix": "Consider capping or log-transforming this column",
                })

    result = {
        "status": "checked",
        "check": "infinite_values",
        "issues": issues,
        "passed": len([i for i in issues if i["severity"] == "critical"]) == 0,
    }

    logger.info(f"[AuditTool] check_inf | job={job_id} | issues={len(issues)}")
    return json.dumps(result)


@tool
def check_shape_consistency(job_id: str) -> str:
    """
    Verify that train, validation and test splits have the same
    number of columns and identical column names.
    Shape mismatch causes immediate model training failures.

    Args:
        job_id: current job identifier
    """
    splits = {}
    for split in ["_train", "_val", "_test"]:
        key = f"{job_id}{split}"
        if df_exists(key):
            df = get_df(key)
            splits[split.strip("_")] = {
                "shape": list(df.shape),
                "columns": df.columns.tolist(),
            }

    issues = []

    if len(splits) < 2:
        return json.dumps({
            "status": "skipped",
            "message": "Less than 2 splits found — split may not have been performed",
            "passed": True,
        })

    split_names = list(splits.keys())
    ref_name = split_names[0]
    ref_cols = set(splits[ref_name]["columns"])

    for name in split_names[1:]:
        other_cols = set(splits[name]["columns"])
        if ref_cols != other_cols:
            missing = ref_cols - other_cols
            extra = other_cols - ref_cols
            issues.append({
                "severity": "critical",
                "message": f"Column mismatch between {ref_name} and {name}",
                "missing_in_{name}": list(missing),
                "extra_in_{name}": list(extra),
                "fix": "Re-run preprocessing — encoding inconsistency between splits",
            })

    result = {
        "status": "checked",
        "check": "shape_consistency",
        "splits": splits,
        "issues": issues,
        "passed": len([i for i in issues if i["severity"] == "critical"]) == 0,
    }

    logger.info(f"[AuditTool] check_shape | job={job_id} | issues={len(issues)}")
    return json.dumps(result)


@tool
def check_feature_leakage_final(
    job_id: str,
    target_column: str,
    leakage_flags: str,
) -> str:
    """
    Final check — verify no leakage-flagged features survived
    into the final dataset.

    Args:
        job_id: current job identifier
        target_column: target column name
        leakage_flags: comma-separated list of flagged columns
    """
    df = get_df(job_id)
    flags = [f.strip() for f in leakage_flags.split(",") if f.strip()]
    issues = []

    for flag in flags:
        if flag in df.columns and flag != target_column:
            issues.append({
                "severity": "critical",
                "column": flag,
                "message": f"Leakage-flagged column '{flag}' is still in the dataset",
                "fix": f"Drop '{flag}' before model training",
            })

    if target_column in df.columns:
        other_cols = [c for c in df.columns if c != target_column]
        for col in other_cols:
            if target_column.lower() in col.lower():
                issues.append({
                    "severity": "warning",
                    "column": col,
                    "message": f"Column '{col}' name contains target '{target_column}' — possible derived feature",
                    "fix": "Verify this column is not derived from the target",
                })

    result = {
        "status": "checked",
        "check": "feature_leakage_final",
        "leakage_flags_checked": flags,
        "issues": issues,
        "passed": len([i for i in issues if i["severity"] == "critical"]) == 0,
    }

    logger.info(f"[AuditTool] check_leakage | job={job_id} | issues={len(issues)}")
    return json.dumps(result)


@tool
def check_target_distribution(
    job_id: str,
    target_column: str,
    problem_type: str,
) -> str:
    """
    Verify target column distribution is consistent across splits.

    Args:
        job_id: current job identifier
        target_column: target column name
        problem_type: classification | regression | clustering
    """
    issues = []
    distributions = {}

    # Check which splits exist
    splits_found = []
    for split in ["_train", "_val", "_test"]:
        key = f"{job_id}{split}"
        if df_exists(key):
            splits_found.append(split)

    # If no splits found — skip gracefully, not a critical error
    if not splits_found:
        return json.dumps({
            "status": "skipped",
            "check": "target_distribution",
            "message": "No train/val/test splits found in datastore — splits may have been saved to disk",
            "issues": [],
            "passed": True,
        })

    for split in splits_found:
        key = f"{job_id}{split}"
        df = get_df(key)
        split_name = split.strip("_")

        if target_column not in df.columns:
            issues.append({
                "severity": "warning",
                "split": split_name,
                "message": f"Target column '{target_column}' missing from {split_name} split",
                "fix": "Check if target was included in split",
            })
            continue

        target = df[target_column].dropna()
        dist = {
            str(k): int(v)
            for k, v in target.value_counts().head(10).items()
        }
        distributions[split_name] = {
            "distribution": dist,
            "unique_count": int(target.nunique()),
            "null_count": int(target.isnull().sum()),
        }

    # Check distribution shift between train and test
    if "train" in distributions and "test" in distributions:
        train_dist = distributions["train"]["distribution"]
        test_dist = distributions["test"]["distribution"]

        for cls in train_dist:
            train_pct = train_dist.get(cls, 0) / max(sum(train_dist.values()), 1)
            test_pct = test_dist.get(cls, 0) / max(sum(test_dist.values()), 1)
            if abs(train_pct - test_pct) > 0.15:
                issues.append({
                    "severity": "warning",
                    "message": f"Class '{cls}' distribution: train={train_pct:.2f} vs test={test_pct:.2f}",
                    "fix": "Use stratified split to ensure consistent distribution",
                })

    result = {
        "status": "checked",
        "check": "target_distribution",
        "splits_checked": splits_found,
        "distributions": distributions,
        "issues": issues,
        "passed": len([i for i in issues if i.get("severity") == "critical"]) == 0,
    }

    logger.info(f"[AuditTool] check_target_dist | job={job_id} | issues={len(issues)}")
    return json.dumps(result, default=str)


@tool
def check_constant_features(job_id: str) -> str:
    """
    Detect columns with zero or near-zero variance in the output.
    These add no information and some models crash on them.

    Args:
        job_id: current job identifier
    """
    issues = []

    for split in ["_train", "_val", "_test"]:
        key = f"{job_id}{split}"
        if not df_exists(key):
            continue

        df = get_df(key)
        split_name = split.strip("_")

        for col in df.columns:
            if df[col].nunique() <= 1:
                issues.append({
                    "severity": "warning",
                    "split": split_name,
                    "column": col,
                    "unique_count": int(df[col].nunique()),
                    "message": f"Column '{col}' has zero variance in {split_name}",
                    "fix": f"Drop '{col}' before training — it carries no information",
                })

    result = {
        "status": "checked",
        "check": "constant_features",
        "issues": issues,
        "constant_columns": list(set(i["column"] for i in issues)),
        "passed": True,  # warnings only — don't fail for this
    }

    logger.info(f"[AuditTool] check_constant | job={job_id} | issues={len(issues)}")
    return json.dumps(result)


@tool
def check_data_types(job_id: str, target_column: str) -> str:
    """
    Verify all feature columns have numeric dtypes suitable for sklearn.
    Non-numeric columns remaining after encoding will break most models.

    Args:
        job_id: current job identifier
        target_column: target column to exclude from check
    """
    issues = []

    train_key = f"{job_id}_train"
    if not df_exists(train_key):
        df = get_df(job_id)
    else:
        df = get_df(train_key)

    features = [c for c in df.columns if c != target_column]
    non_numeric = []

    for col in features:
        if not pd.api.types.is_numeric_dtype(df[col]):
            non_numeric.append({
                "column": col,
                "dtype": str(df[col].dtype),
                "sample_values": [str(v) for v in df[col].dropna().head(3).tolist()],
            })
            issues.append({
                "severity": "critical",
                "column": col,
                "dtype": str(df[col].dtype),
                "message": f"Column '{col}' is not numeric (dtype={df[col].dtype}) — sklearn cannot process it",
                "fix": f"Encode '{col}' using label or one-hot encoding",
            })

    result = {
        "status": "checked",
        "check": "data_types",
        "non_numeric_features": non_numeric,
        "all_numeric": len(non_numeric) == 0,
        "issues": issues,
        "passed": len([i for i in issues if i["severity"] == "critical"]) == 0,
    }

    logger.info(f"[AuditTool] check_dtypes | job={job_id} | non_numeric={len(non_numeric)}")
    return json.dumps(result, default=str)


@tool
def generate_audit_report(job_id: str, all_issues: str) -> str:
    """
    Compile all audit findings into a structured report.
    Call this after running all individual checks.

    Args:
        job_id: current job identifier
        all_issues: JSON string of all issues found across all checks
    """
    try:
        issues = json.loads(all_issues) if isinstance(all_issues, str) else all_issues
    except Exception:
        issues = []

    critical = [i for i in issues if i.get("severity") == "critical"]
    warnings = [i for i in issues if i.get("severity") == "warning"]
    infos = [i for i in issues if i.get("severity") == "info"]

    report = {
        "status": "audit_report_generated",
        "job_id": job_id,
        "total_issues": len(issues),
        "critical_count": len(critical),
        "warning_count": len(warnings),
        "info_count": len(infos),
        "critical_issues": critical,
        "warnings": warnings,
        "recommendation": (
            "FAIL — critical issues must be resolved before modeling"
            if critical else
            "PASS — dataset is ready for ML model training"
        ),
        "fixes_needed": [i.get("fix", "") for i in critical],
    }

    logger.info(f"[AuditTool] generate_report | job={job_id} | critical={len(critical)} warnings={len(warnings)}")
    return json.dumps(report)


@tool
def finalize_audit(
    job_id: str,
    passed: bool,
    critical_issues: str,
    audit_summary: str,
    retry_count: int,
) -> str:
    """
    Mark audit as complete with pass or fail decision.
    Call this as your FINAL action.

    Args:
        job_id: current job identifier
        passed: True if audit passed, False if failed
        critical_issues: comma-separated list of critical issues found
        audit_summary: full explanation of audit findings and decision
        retry_count: how many times pipeline has already retried
    """
    MAX_RETRIES = 2
    force_pass = retry_count >= MAX_RETRIES

    final_passed = passed or force_pass

    result = {
        "status": "audit_complete",
        "job_id": job_id,
        "passed": final_passed,
        "original_verdict": passed,
        "force_passed": force_pass,
        "retry_count": retry_count,
        "critical_issues": [i.strip() for i in critical_issues.split(",") if i.strip()],
        "audit_summary": audit_summary,
        "next_action": (
            "pipeline_complete" if final_passed
            else "retry_cleaning"
        ),
    }

    logger.info(f"[AuditTool] finalize_audit | job={job_id} | passed={final_passed} | force={force_pass}")
    return json.dumps(result)
"""
Feature Selection Agent tools.
Pure sklearn computation — LLM decides what to run and how to interpret.
"""
import json
import pandas as pd
import numpy as np
from langchain_core.tools import tool
from app.core.datastore import get_df, set_df
from app.core.logging import get_logger

logger = get_logger(__name__)


@tool
def get_feature_list(job_id: str, target_column: str) -> str:
    """
    Get current feature list separated from target column.
    Returns feature names, dtypes, and basic stats.

    Args:
        job_id: current job identifier
        target_column: name of the target column to exclude from features
    """
    df = get_df(job_id)
    features = [c for c in df.columns if c != target_column]
    numeric_features = df[features].select_dtypes(include=[np.number]).columns.tolist()

    result = {
        "total_features": len(features),
        "numeric_features": numeric_features,
        "non_numeric_features": [f for f in features if f not in numeric_features],
        "target_column": target_column,
        "target_dtype": str(df[target_column].dtype) if target_column in df.columns else "not found",
        "dataset_shape": list(df.shape),
        "feature_list": features,
    }

    logger.info(f"[FSTool] get_feature_list | job={job_id} | features={len(features)}")
    return json.dumps(result)


@tool
def compute_mutual_information(
    job_id: str,
    target_column: str,
    problem_type: str,
) -> str:
    """
    Compute mutual information between each feature and the target.
    Higher score = stronger statistical dependency = more useful feature.
    Score of 0 = feature is statistically independent of target = useless.

    Args:
        job_id: current job identifier
        target_column: target column name
        problem_type: classification | regression
    """
    from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

    df = get_df(job_id)
    features = [c for c in df.columns if c != target_column]
    numeric_features = df[features].select_dtypes(include=[np.number]).columns.tolist()

    if not numeric_features:
        return json.dumps({"status": "skipped", "message": "No numeric features found"})

    if target_column not in df.columns:
        return json.dumps({"status": "error", "message": f"Target '{target_column}' not found"})

    X = df[numeric_features].fillna(0)
    y = df[target_column]

    if problem_type == "classification":
        y_encoded = pd.factorize(y)[0] if y.dtype == "object" else y
        scores = mutual_info_classif(X, y_encoded, random_state=42)
    else:
        y_numeric = pd.to_numeric(y, errors="coerce").fillna(0)
        scores = mutual_info_regression(X, y_numeric, random_state=42)

    mi_scores = {
        feat: round(float(score), 4)
        for feat, score in zip(numeric_features, scores)
    }
    mi_scores_sorted = dict(sorted(mi_scores.items(), key=lambda x: x[1], reverse=True))

    result = {
        "status": "computed",
        "method": "mutual_information",
        "problem_type": problem_type,
        "scores": mi_scores_sorted,
        "zero_importance_features": [f for f, s in mi_scores.items() if s == 0],
        "top_features": list(mi_scores_sorted.keys())[:10],
    }

    logger.info(f"[FSTool] mutual_information | job={job_id} | top={list(mi_scores_sorted.keys())[:3]}")
    return json.dumps(result)


@tool
def run_correlation_analysis(job_id: str, target_column: str, threshold: float) -> str:
    """
    Detect highly correlated feature pairs (multicollinearity).
    Also compute correlation of each feature with the target.

    Args:
        job_id: current job identifier
        target_column: target column name
        threshold: correlation threshold for flagging pairs (e.g. 0.85)
    """
    df = get_df(job_id)
    features = [c for c in df.columns if c != target_column]
    numeric_df = df[features].select_dtypes(include=[np.number])

    if numeric_df.shape[1] < 2:
        return json.dumps({"status": "skipped", "message": "Less than 2 numeric features"})

    corr_matrix = numeric_df.corr().abs()

    # High correlation pairs
    high_corr_pairs = []
    cols = corr_matrix.columns.tolist()
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            corr_val = float(corr_matrix.iloc[i, j])
            if corr_val >= threshold:
                high_corr_pairs.append({
                    "feature_a": cols[i],
                    "feature_b": cols[j],
                    "correlation": round(corr_val, 4),
                    "suggestion": f"Consider dropping '{cols[j]}' if '{cols[i]}' has higher MI score",
                })

    # Correlation with target
    target_corr = {}
    if target_column in df.columns and pd.api.types.is_numeric_dtype(df[target_column]):
        for col in numeric_df.columns:
            corr = float(abs(numeric_df[col].corr(df[target_column])))
            target_corr[col] = round(corr, 4)
        target_corr = dict(sorted(target_corr.items(), key=lambda x: x[1], reverse=True))

    result = {
        "status": "computed",
        "threshold_used": threshold,
        "high_correlation_pairs": high_corr_pairs,
        "features_to_investigate": list(set(
            p["feature_b"] for p in high_corr_pairs
        )),
        "correlation_with_target": target_corr,
    }

    logger.info(f"[FSTool] correlation_analysis | job={job_id} | high_corr_pairs={len(high_corr_pairs)}")
    return json.dumps(result)


@tool
def run_variance_threshold(job_id: str, threshold: float) -> str:
    """
    Identify features with near-zero variance — these carry no information.
    Features below the threshold should be dropped.

    Args:
        job_id: current job identifier
        threshold: variance threshold — features below this are flagged (e.g. 0.01)
    """
    from sklearn.feature_selection import VarianceThreshold

    df = get_df(job_id)
    numeric_df = df.select_dtypes(include=[np.number])

    if numeric_df.empty:
        return json.dumps({"status": "skipped", "message": "No numeric features"})

    selector = VarianceThreshold(threshold=threshold)
    selector.fit(numeric_df.fillna(0))

    variances = dict(zip(numeric_df.columns, selector.variances_))
    low_variance = {col: round(float(var), 6) for col, var in variances.items() if var < threshold}
    high_variance = {col: round(float(var), 6) for col, var in variances.items() if var >= threshold}

    result = {
        "status": "computed",
        "threshold": threshold,
        "low_variance_features": low_variance,
        "features_to_drop": list(low_variance.keys()),
        "features_to_keep": list(high_variance.keys()),
        "total_numeric_features": len(numeric_df.columns),
    }

    logger.info(f"[FSTool] variance_threshold | job={job_id} | low_var={len(low_variance)}")
    return json.dumps(result)


@tool
def run_tree_importance(
    job_id: str,
    target_column: str,
    problem_type: str,
) -> str:
    """
    Compute feature importances using a RandomForest model.
    More reliable than correlation for non-linear relationships.

    Args:
        job_id: current job identifier
        target_column: target column name
        problem_type: classification | regression
    """
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

    df = get_df(job_id)
    features = [c for c in df.columns if c != target_column]
    numeric_features = df[features].select_dtypes(include=[np.number]).columns.tolist()

    if not numeric_features or target_column not in df.columns:
        return json.dumps({"status": "skipped", "message": "Insufficient data for tree importance"})

    X = df[numeric_features].fillna(0)
    y = df[target_column]

    try:
        if problem_type == "classification":
            y_encoded = pd.factorize(y)[0] if y.dtype == "object" else y
            model = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
            model.fit(X, y_encoded)
        else:
            y_numeric = pd.to_numeric(y, errors="coerce").fillna(0)
            model = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
            model.fit(X, y_numeric)

        importances = {
            feat: round(float(imp), 4)
            for feat, imp in zip(numeric_features, model.feature_importances_)
        }
        importances_sorted = dict(sorted(importances.items(), key=lambda x: x[1], reverse=True))
        mean_importance = round(float(np.mean(list(importances.values()))), 4)

        result = {
            "status": "computed",
            "method": "random_forest_importance",
            "importances": importances_sorted,
            "mean_importance": mean_importance,
            "above_mean": [f for f, v in importances.items() if v >= mean_importance],
            "below_mean": [f for f, v in importances.items() if v < mean_importance],
            "top_features": list(importances_sorted.keys())[:10],
        }
    except Exception as e:
        result = {"status": "error", "message": str(e)}

    logger.info(f"[FSTool] tree_importance | job={job_id}")
    return json.dumps(result)


@tool
def run_rfe(
    job_id: str,
    target_column: str,
    problem_type: str,
    n_features_to_select: int,
) -> str:
    """
    Run Recursive Feature Elimination to find the best feature subset.
    Uses LogisticRegression for classification, Ridge for regression.

    Args:
        job_id: current job identifier
        target_column: target column name
        problem_type: classification | regression
        n_features_to_select: how many features to select (e.g. 10)
    """
    from sklearn.feature_selection import RFE
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import StandardScaler

    df = get_df(job_id)
    features = [c for c in df.columns if c != target_column]
    numeric_features = df[features].select_dtypes(include=[np.number]).columns.tolist()

    if len(numeric_features) < 2:
        return json.dumps({"status": "skipped", "message": "Need at least 2 numeric features for RFE"})

    n_select = min(n_features_to_select, len(numeric_features))
    X = StandardScaler().fit_transform(df[numeric_features].fillna(0))
    y = df[target_column]

    try:
        if problem_type == "classification":
            y_enc = pd.factorize(y)[0] if y.dtype == "object" else y
            estimator = LogisticRegression(max_iter=500, random_state=42)
            rfe = RFE(estimator=estimator, n_features_to_select=n_select)
            rfe.fit(X, y_enc)
        else:
            y_num = pd.to_numeric(y, errors="coerce").fillna(0)
            estimator = Ridge()
            rfe = RFE(estimator=estimator, n_features_to_select=n_select)
            rfe.fit(X, y_num)

        rankings = {feat: int(rank) for feat, rank in zip(numeric_features, rfe.ranking_)}
        selected = [f for f, r in rankings.items() if r == 1]

        result = {
            "status": "computed",
            "method": "RFE",
            "n_features_requested": n_select,
            "selected_features": selected,
            "rankings": dict(sorted(rankings.items(), key=lambda x: x[1])),
        }
    except Exception as e:
        result = {"status": "error", "message": str(e)}

    logger.info(f"[FSTool] rfe | job={job_id} | selected={len(selected) if 'selected' in locals() else 0}")
    return json.dumps(result)


@tool
def check_feature_leakage(job_id: str, target_column: str) -> str:
    """
    Check for potential data leakage — features that are too correlated
    with the target or that shouldn't be available at prediction time.

    Args:
        job_id: current job identifier
        target_column: target column name
    """
    df = get_df(job_id)

    if target_column not in df.columns:
        return json.dumps({"status": "error", "message": f"Target '{target_column}' not found"})

    leakage_flags = []
    features = [c for c in df.columns if c != target_column]

    if pd.api.types.is_numeric_dtype(df[target_column]):
        target_numeric = pd.to_numeric(df[target_column], errors="coerce")
        for col in features:
            if pd.api.types.is_numeric_dtype(df[col]):
                try:
                    corr = abs(float(df[col].corr(target_numeric)))
                    if corr > 0.95:
                        leakage_flags.append({
                            "feature": col,
                            "correlation_with_target": round(corr, 4),
                            "severity": "critical",
                            "reason": f"Correlation {corr:.3f} > 0.95 — very likely leakage",
                        })
                    elif corr > 0.85:
                        leakage_flags.append({
                            "feature": col,
                            "correlation_with_target": round(corr, 4),
                            "severity": "warning",
                            "reason": f"High correlation {corr:.3f} — possible leakage, investigate",
                        })
                except Exception:
                    pass

    # Name-based leakage checks
    target_lower = target_column.lower()
    for col in features:
        col_lower = col.lower()
        if target_lower in col_lower and col_lower != target_lower:
            leakage_flags.append({
                "feature": col,
                "severity": "warning",
                "reason": f"Column name contains target name '{target_column}' — possible derived feature",
            })

    result = {
        "status": "checked",
        "leakage_flags": leakage_flags,
        "critical_leakage": [f for f in leakage_flags if f["severity"] == "critical"],
        "warnings": [f for f in leakage_flags if f["severity"] == "warning"],
        "safe_features": [
            c for c in features
            if not any(f["feature"] == c for f in leakage_flags)
        ],
    }

    logger.info(f"[FSTool] check_leakage | job={job_id} | flags={len(leakage_flags)}")
    return json.dumps(result)


@tool
def apply_feature_selection(
    job_id: str,
    target_column: str,
    features_to_keep: list[str],
    reason: str,
) -> str:
    """
    Apply the final feature selection — keep only selected features + target.

    Args:
        job_id: current job identifier
        target_column: target column to always keep
        features_to_keep: list of feature names to keep
        reason: explanation of selection rationale
    """
    df = get_df(job_id)
    cols_before = df.shape[1]

    valid_features = [f for f in features_to_keep if f in df.columns]
    if target_column in df.columns:
        final_cols = valid_features + [target_column]
    else:
        final_cols = valid_features

    final_cols = list(dict.fromkeys(final_cols))
    df_selected = df[final_cols].copy()
    set_df(job_id, df_selected)

    result = {
        "status": "selection_applied",
        "cols_before": cols_before,
        "cols_after": df_selected.shape[1],
        "features_kept": valid_features,
        "features_dropped": cols_before - df_selected.shape[1],
        "reason": reason,
    }

    logger.info(f"[FSTool] apply_selection | job={job_id} | {cols_before}→{df_selected.shape[1]} cols")
    return json.dumps(result)


@tool
def finalize_feature_selection(
    job_id: str,
    selected_features: str,
    dropped_features: str,
    selection_summary: str,
) -> str:
    """
    Mark feature selection as complete. Call this as your FINAL action.

    Args:
        job_id: current job identifier
        selected_features: comma-separated list of kept features (or empty — auto-detected)
        dropped_features: comma-separated list of dropped features (or empty — auto-detected)
        selection_summary: explanation of selection decisions
    """
    df = get_df(job_id)

    # Auto-detect from current dataframe if not provided
    final_cols = df.columns.tolist()
    selected = (
        [f.strip() for f in selected_features.split(",") if f.strip()]
        if selected_features.strip()
        else final_cols
    )

    result = {
        "status": "feature_selection_complete",
        "job_id": job_id,
        "final_shape": {"rows": df.shape[0], "cols": df.shape[1]},
        "selected_features": selected,
        "dropped_features": [f.strip() for f in dropped_features.split(",") if f.strip()],
        "selection_summary": selection_summary,
        "final_columns": final_cols,
    }

    logger.info(f"[FSTool] finalize_selection | job={job_id} | shape={df.shape}")
    return json.dumps(result)
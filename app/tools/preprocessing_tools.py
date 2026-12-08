"""
Preprocessing Agent tools.
Handles encoding, scaling, splitting, and imbalance handling.
"""
import json
import pandas as pd
import numpy as np
from langchain_core.tools import tool
from app.core.datastore import get_df, set_df
from app.core.logging import get_logger

logger = get_logger(__name__)


@tool
def get_preprocessing_info(job_id: str, target_column: str) -> str:
    """
    Get full preprocessing-relevant info about the current dataset.
    Returns dtypes, cardinality, target distribution, numeric stats.
    Always call this FIRST.

    Args:
        job_id: current job identifier
        target_column: target column name
    """
    df = get_df(job_id)
    features = [c for c in df.columns if c != target_column]

    cat_cols = df[features].select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = df[features].select_dtypes(include=[np.number]).columns.tolist()

    cat_info = {}
    for col in cat_cols:
        cat_info[col] = {
            "unique_count": int(df[col].nunique()),
            "top_values": df[col].value_counts().head(5).to_dict(),
            "missing_pct": round(df[col].isnull().mean() * 100, 2),
        }

    num_info = {}
    for col in num_cols:
        num_info[col] = {
            "min": round(float(df[col].min()), 3) if not pd.isna(df[col].min()) else None,
            "max": round(float(df[col].max()), 3) if not pd.isna(df[col].max()) else None,
            "mean": round(float(df[col].mean()), 3) if not pd.isna(df[col].mean()) else None,
            "skewness": round(float(df[col].skew()), 3) if not pd.isna(df[col].skew()) else None,
        }

    target_info = {}
    if target_column in df.columns:
        target_info = {
            "dtype": str(df[target_column].dtype),
            "unique_count": int(df[target_column].nunique()),
            "value_counts": {
                str(k): int(v)
                for k, v in df[target_column].value_counts().head(10).items()
            },
        }
        if df[target_column].nunique() == 2:
            counts = df[target_column].value_counts()
            ratio = round(float(counts.iloc[0] / counts.iloc[-1]), 2)
            target_info["imbalance_ratio"] = ratio
            target_info["is_imbalanced"] = ratio > 3.0

    result = {
        "shape": list(df.shape),
        "categorical_columns": cat_cols,
        "numeric_columns": num_cols,
        "categorical_info": cat_info,
        "numeric_info": num_info,
        "target_info": target_info,
        "total_rows": df.shape[0],
    }

    logger.info(f"[PPTool] get_preprocessing_info | job={job_id} | cat={len(cat_cols)} num={len(num_cols)}")
    return json.dumps(result, default=str)


@tool
def encode_categorical_column(
    job_id: str,
    column: str,
    encoding_method: str,
    target_column: str = None,
    ordinal_order: list = None,
) -> str:
    """
    Encode a categorical column using the specified method.

    Methods:
    - one_hot: creates binary columns for each category (low cardinality)
    - label: integer encoding 0 to N-1 (medium cardinality)
    - frequency: replace with frequency ratio (high cardinality)
    - ordinal: user-defined order mapping (ordered categories)
    - target: replace with mean target value per category (supervised only)

    Args:
        job_id: current job identifier
        column: categorical column to encode
        encoding_method: one_hot | label | frequency | ordinal | target
        target_column: required for target encoding
        ordinal_order: list of categories in order for ordinal encoding
                       e.g. ['low', 'medium', 'high']
    """
    df = get_df(job_id)

    if column not in df.columns:
        return json.dumps({"status": "error", "message": f"Column '{column}' not found"})

    original_cols = df.shape[1]

    try:
        if encoding_method == "one_hot":
            dummies = pd.get_dummies(
                df[column], prefix=column, drop_first=False
            ).astype(int)
            df = pd.concat([df.drop(columns=[column]), dummies], axis=1)
            new_cols = dummies.columns.tolist()
            result = {
                "status": "encoded",
                "method": "one_hot",
                "column": column,
                "new_columns": new_cols,
                "cols_added": len(new_cols),
            }

        elif encoding_method == "label":
            df[column] = pd.factorize(df[column])[0]
            result = {
                "status": "encoded",
                "method": "label",
                "column": column,
                "sample_values": df[column].head(5).tolist(),
            }

        elif encoding_method == "frequency":
            freq_map = df[column].value_counts(normalize=True).to_dict()
            df[column] = df[column].map(freq_map)
            result = {
                "status": "encoded",
                "method": "frequency",
                "column": column,
                "sample_values": [round(v, 4) for v in df[column].head(5).tolist()],
            }

        elif encoding_method == "ordinal":
            if not ordinal_order:
                return json.dumps({
                    "status": "error",
                    "message": "ordinal_order list required for ordinal encoding"
                })
            order_map = {cat: idx for idx, cat in enumerate(ordinal_order)}
            df[column] = df[column].map(order_map)
            result = {
                "status": "encoded",
                "method": "ordinal",
                "column": column,
                "order_used": ordinal_order,
            }

        elif encoding_method == "target":
            if not target_column or target_column not in df.columns:
                return json.dumps({
                    "status": "error",
                    "message": "Valid target_column required for target encoding"
                })
            target_mean = df.groupby(column)[target_column].mean()
            df[column] = df[column].map(target_mean)
            result = {
                "status": "encoded",
                "method": "target",
                "column": column,
                "sample_values": [round(float(v), 4) for v in df[column].head(5).tolist()],
            }

        else:
            return json.dumps({"status": "error", "message": f"Unknown method: {encoding_method}"})

        set_df(job_id, df)
        result["cols_before"] = original_cols
        result["cols_after"] = df.shape[1]

    except Exception as e:
        result = {"status": "error", "message": str(e)}

    logger.info(f"[PPTool] encode_categorical | job={job_id} | col={column} | method={encoding_method}")
    return json.dumps(result, default=str)


@tool
def scale_numeric_features(
    job_id: str,
    target_column: str,
    scaler_type: str,
    columns_to_scale: list = None,
) -> str:
    """
    Scale numeric features using the specified scaler.
    Never scales the target column.

    Scaler types:
    - standard: zero mean, unit variance (StandardScaler)
    - minmax: scale to [0,1] range (MinMaxScaler)
    - robust: uses median and IQR — outlier resistant (RobustScaler)

    Args:
        job_id: current job identifier
        target_column: target column to exclude from scaling
        scaler_type: standard | minmax | robust
        columns_to_scale: specific columns to scale (None = all numeric except target)
    """
    from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

    df = get_df(job_id)

    scaler_map = {
        "standard": StandardScaler(),
        "minmax": MinMaxScaler(),
        "robust": RobustScaler(),
    }

    if scaler_type not in scaler_map:
        return json.dumps({"status": "error", "message": f"Unknown scaler: {scaler_type}"})

    scaler = scaler_map[scaler_type]

    if columns_to_scale:
        cols = [c for c in columns_to_scale if c in df.columns and c != target_column]
    else:
        cols = [
            c for c in df.select_dtypes(include=[np.number]).columns
            if c != target_column
        ]

    if not cols:
        return json.dumps({"status": "skipped", "message": "No numeric columns to scale"})

    df[cols] = scaler.fit_transform(df[cols].fillna(0))
    set_df(job_id, df)

    result = {
        "status": "scaled",
        "scaler": scaler_type,
        "columns_scaled": cols,
        "n_columns": len(cols),
        "sample_after": {
            col: round(float(df[col].mean()), 4)
            for col in cols[:3]
        },
    }

    logger.info(f"[PPTool] scale_features | job={job_id} | scaler={scaler_type} | cols={len(cols)}")
    return json.dumps(result)


@tool
def split_train_val_test(
    job_id: str,
    target_column: str,
    test_size: float,
    val_size: float,
    stratify: bool,
    random_state: int,
) -> str:
    """
    Split dataset into train, validation and test sets.
    Saves all three splits to the datastore with keys:
    {job_id}_train, {job_id}_val, {job_id}_test

    Args:
        job_id: current job identifier
        target_column: target column name
        test_size: proportion for test set (e.g. 0.15)
        val_size: proportion for validation set (e.g. 0.15)
        stratify: whether to use stratified split (True for classification)
        random_state: random seed for reproducibility
    """
    from sklearn.model_selection import train_test_split
    from app.core.datastore import set_df

    df = get_df(job_id)

    if target_column and target_column in df.columns:
        X = df.drop(columns=[target_column])
        y = df[target_column]
    else:
        X = df.copy()
        y = None

    stratify_col = None
    if stratify and y is not None:
        if y.value_counts().min() >= 2:
            stratify_col = y

    try:
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y if y is not None else X,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify_col,
        )

        relative_val = val_size / (1 - test_size)

        stratify_temp = None
        if stratify and y_temp is not None:
            if y_temp.value_counts().min() >= 2:
                stratify_temp = y_temp

        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp,
            test_size=relative_val,
            random_state=random_state,
            stratify=stratify_temp,
        )

        # Reassemble with target
        if y is not None and target_column:
            train_df = X_train.copy()
            train_df[target_column] = y_train.values
            val_df = X_val.copy()
            val_df[target_column] = y_val.values
            test_df = X_test.copy()
            test_df[target_column] = y_test.values
        else:
            train_df, val_df, test_df = X_train, X_val, X_test

        # Save splits to datastore
        set_df(f"{job_id}_train", train_df)
        set_df(f"{job_id}_val", val_df)
        set_df(f"{job_id}_test", test_df)

        result = {
            "status": "split_complete",
            "train_rows": len(train_df),
            "val_rows": len(val_df),
            "test_rows": len(test_df),
            "total_rows": len(df),
            "stratified": stratify and stratify_col is not None,
            "split_keys": {
                "train": f"{job_id}_train",
                "val": f"{job_id}_val",
                "test": f"{job_id}_test",
            },
        }

        if y is not None and target_column:
            result["train_target_dist"] = {
                str(k): int(v)
                for k, v in train_df[target_column].value_counts().items()
            }

    except Exception as e:
        result = {"status": "error", "message": str(e)}

    logger.info(f"[PPTool] split | job={job_id} | train={len(X_train)} val={len(X_val)} test={len(X_test)}")
    return json.dumps(result, default=str)


@tool
def handle_class_imbalance(
    job_id: str,
    target_column: str,
    strategy: str,
) -> str:
    """
    Handle class imbalance in the training set ONLY.
    Never apply to validation or test sets.

    Strategies:
    - smote: Synthetic Minority Oversampling (adds synthetic samples)
    - undersample: randomly remove majority class samples
    - class_weight: return suggested class weights for model (no data change)

    Args:
        job_id: current job identifier
        target_column: target column name
        strategy: smote | undersample | class_weight
    """
    from app.core.datastore import get_df, set_df

    train_key = f"{job_id}_train"

    try:
        train_df = get_df(train_key)
    except KeyError:
        return json.dumps({
            "status": "error",
            "message": "Train split not found — run split_train_val_test first"
        })

    X_train = train_df.drop(columns=[target_column])
    y_train = train_df[target_column]
    numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    X_numeric = X_train[numeric_cols].fillna(0)

    before_dist = y_train.value_counts().to_dict()

    try:
        if strategy == "smote":
            from imblearn.over_sampling import SMOTE
            smote = SMOTE(random_state=42)
            X_resampled, y_resampled = smote.fit_resample(X_numeric, y_train)
            X_result = pd.DataFrame(X_resampled, columns=numeric_cols)
            X_result[target_column] = y_resampled
            set_df(train_key, X_result)
            after_dist = pd.Series(y_resampled).value_counts().to_dict()

        elif strategy == "undersample":
            from imblearn.under_sampling import RandomUnderSampler
            rus = RandomUnderSampler(random_state=42)
            X_resampled, y_resampled = rus.fit_resample(X_numeric, y_train)
            X_result = pd.DataFrame(X_resampled, columns=numeric_cols)
            X_result[target_column] = y_resampled
            set_df(train_key, X_result)
            after_dist = pd.Series(y_resampled).value_counts().to_dict()

        elif strategy == "class_weight":
            from sklearn.utils.class_weight import compute_class_weight
            classes = np.unique(y_train)
            weights = compute_class_weight("balanced", classes=classes, y=y_train)
            weight_dict = {str(c): round(float(w), 4) for c, w in zip(classes, weights)}
            return json.dumps({
                "status": "class_weights_computed",
                "strategy": "class_weight",
                "class_weights": weight_dict,
                "note": "Pass these weights to your model's class_weight parameter",
                "before_distribution": {str(k): int(v) for k, v in before_dist.items()},
            })

        else:
            return json.dumps({"status": "error", "message": f"Unknown strategy: {strategy}"})

        result = {
            "status": "imbalance_handled",
            "strategy": strategy,
            "before_distribution": {str(k): int(v) for k, v in before_dist.items()},
            "after_distribution": {str(k): int(v) for k, v in after_dist.items()},
        }

    except Exception as e:
        result = {"status": "error", "message": str(e)}

    logger.info(f"[PPTool] handle_imbalance | job={job_id} | strategy={strategy}")
    return json.dumps(result, default=str)


@tool
def finalize_preprocessing(
    job_id: str,
    scaler_used: str,
    encoding_map: str,
    split_summary: str,
    preprocessing_summary: str,
) -> str:
    """
    Mark preprocessing as complete.
    Call this as your FINAL action.

    Args:
        job_id: current job identifier
        scaler_used: which scaler was applied
        encoding_map: JSON string of column → encoding method
        split_summary: description of train/val/test split
        preprocessing_summary: full summary of all preprocessing decisions
    """
    df = get_df(job_id)

    result = {
        "status": "preprocessing_complete",
        "job_id": job_id,
        "final_shape": {"rows": df.shape[0], "cols": df.shape[1]},
        "scaler_used": scaler_used,
        "encoding_map": json.loads(encoding_map) if isinstance(encoding_map, str) else encoding_map,
        "split_summary": split_summary,
        "preprocessing_summary": preprocessing_summary,
        "final_columns": df.columns.tolist(),
    }

    logger.info(f"[PPTool] finalize_preprocessing | job={job_id} | shape={df.shape}")
    return json.dumps(result)
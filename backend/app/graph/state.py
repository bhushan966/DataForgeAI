"""
LangGraph shared state.
Every agent reads from and writes to this.
DataFrames live in datastore.py — state only holds metadata.
"""
from typing import TypedDict, Optional, Any


class DataForgeState(TypedDict):

    # ── Job metadata ───────────────────────────────────────
    job_id: str
    user_id: Optional[str]

    # ── File info ──────────────────────────────────────────
    file_name: str
    file_extension: str
    file_size_mb: float
    raw_file_path: str

    # ── Multi-file support ─────────────────────────────────
    additional_files: list        # [{"name": str, "path": str}]
    has_multiple_files: bool
    join_performed: bool

    # ── User config ────────────────────────────────────────
    human_in_loop: bool
    target_mode: str              # user_specified | auto_detect
    target_column: Optional[str]
    problem_type: Optional[str]   # classification | regression | clustering | anomaly_detection
    output_formats: list          # csv | python_script | sklearn_pipeline
    operations: dict              # which operations user enabled

    # ── Current data summary (lightweight — full df in datastore) ──
    current_shape: Optional[list]         # [rows, cols]
    current_columns: Optional[list]       # column names
    current_dtypes: Optional[dict]        # col → dtype string
    current_missing: Optional[dict]       # col → missing count
    current_sample: Optional[list]        # first 3 rows as records

    # ── Schema Agent output ────────────────────────────────
    schema_complete: bool
    schema_profile: Optional[list]        # full column profiles
    detected_problem_type: Optional[str]
    detected_target_column: Optional[str]
    dataset_domain: Optional[str]
    is_time_series: bool
    total_rows: Optional[int]
    total_cols: Optional[int]
    initial_missing_pct: Optional[float]
    initial_duplicate_count: Optional[int]
    data_quality_score: Optional[float]

    # ── Join Agent output ──────────────────────────────────
    join_complete: bool
    join_strategy: Optional[str]          # what the LLM decided
    tables_merged: Optional[int]

    # ── Cleaning Agent output ──────────────────────────────
    cleaning_complete: bool
    columns_dropped: list
    columns_imputed: list
    outliers_handled: list
    duplicates_removed: Optional[int]
    rows_after_cleaning: Optional[int]
    cols_after_cleaning: Optional[int]

    # ── Feature Engineering Agent output ──────────────────
    feature_engineering_complete: bool
    engineered_features: list
    features_before_engineering: Optional[int]
    features_after_engineering: Optional[int]

    # ── Feature Selection Agent output ─────────────────────
    feature_selection_complete: bool
    selected_features: list
    dropped_features: list
    feature_importance: list
    leakage_flags: list
    features_before_selection: Optional[int]
    features_after_selection: Optional[int]

    # ── Preprocessing Agent output ─────────────────────────
    preprocessing_complete: bool
    scaler_used: Optional[str]
    encoding_map: dict
    train_size: Optional[int]
    val_size: Optional[int]
    test_size_count: Optional[int]
    imbalance_handled: bool
    pipeline_steps: list

    # ── Output Agent output ────────────────────────────────
    output_complete: bool
    output_paths: dict
    python_script: Optional[str]
    eda_report_path: Optional[str]

    # ── Quality Auditor output ─────────────────────────────
    audit_complete: bool
    audit_passed: bool
    quality_issues: list
    retry_count: int

    # ── Human-in-loop ──────────────────────────────────────
    awaiting_human_input: bool
    human_checkpoint: Optional[str]
    human_decisions: dict

    # ── Decision log — every agent appends here ────────────
    decision_log: list

    # ── Agent messages — full LLM conversation per agent ───
    agent_messages: dict          # agent_name → list of messages

    # ── Control flow ───────────────────────────────────────
    current_agent: Optional[str]
    error_state: Optional[str]
    error_agent: Optional[str]
    is_complete: bool


def create_initial_state(
    job_id: str,
    raw_file_path: str,
    file_name: str,
    file_extension: str,
    file_size_mb: float,
    human_in_loop: bool,
    target_mode: str,
    target_column: Optional[str],
    output_formats: list,
    operations: dict,
    additional_files: list = None,
    user_id: str = None,
) -> DataForgeState:

    return DataForgeState(
        # Job
        job_id=job_id,
        user_id=user_id,

        # File
        file_name=file_name,
        file_extension=file_extension,
        file_size_mb=file_size_mb,
        raw_file_path=raw_file_path,

        # Multi-file
        additional_files=additional_files or [],
        has_multiple_files=bool(additional_files),
        join_performed=False,

        # User config
        human_in_loop=human_in_loop,
        target_mode=target_mode,
        target_column=target_column,
        problem_type=None,
        output_formats=output_formats,
        operations=operations,

        # Current data summary
        current_shape=None,
        current_columns=None,
        current_dtypes=None,
        current_missing=None,
        current_sample=None,

        # Schema
        schema_complete=False,
        schema_profile=None,
        detected_problem_type=None,
        detected_target_column=None,
        dataset_domain=None,
        is_time_series=False,
        total_rows=None,
        total_cols=None,
        initial_missing_pct=None,
        initial_duplicate_count=None,
        data_quality_score=None,

        # Join
        join_complete=False,
        join_strategy=None,
        tables_merged=None,

        # Cleaning
        cleaning_complete=False,
        columns_dropped=[],
        columns_imputed=[],
        outliers_handled=[],
        duplicates_removed=None,
        rows_after_cleaning=None,
        cols_after_cleaning=None,

        # Feature engineering
        feature_engineering_complete=False,
        engineered_features=[],
        features_before_engineering=None,
        features_after_engineering=None,

        # Feature selection
        feature_selection_complete=False,
        selected_features=[],
        dropped_features=[],
        feature_importance=[],
        leakage_flags=[],
        features_before_selection=None,
        features_after_selection=None,

        # Preprocessing
        preprocessing_complete=False,
        scaler_used=None,
        encoding_map={},
        train_size=None,
        val_size=None,
        test_size_count=None,
        imbalance_handled=False,
        pipeline_steps=[],

        # Output
        output_complete=False,
        output_paths={},
        python_script=None,
        eda_report_path=None,

        # Audit
        audit_complete=False,
        audit_passed=False,
        quality_issues=[],
        retry_count=0,

        # Human-in-loop
        awaiting_human_input=False,
        human_checkpoint=None,
        human_decisions={},

        # Logs
        decision_log=[],
        agent_messages={},

        # Control
        current_agent=None,
        error_state=None,
        error_agent=None,
        is_complete=False,
    )
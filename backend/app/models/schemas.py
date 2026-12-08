"""Pydantic request/response models for FastAPI endpoints."""
from pydantic import BaseModel
from typing import Optional, Literal


class Operations(BaseModel):
    missing_imputation: bool = True
    outlier_handling: bool = True
    type_fixing: bool = True
    text_cleaning: bool = True
    feature_engineering: bool = True
    feature_selection: bool = True
    scaling: bool = True
    encoding: bool = True
    train_test_split: bool = True
    imbalance_handling: bool = False
    duplicates: bool = True


class ConfigureRequest(BaseModel):
    job_id: str
    target_mode: Literal["user_specified", "auto_detect"] = "auto_detect"
    target_column: Optional[str] = None
    problem_type: Optional[str] = None
    output_formats: list[Literal["csv", "python_script", "sklearn_pipeline"]] = ["csv", "python_script"]
    human_in_loop: bool = False
    operations: Operations = Operations()


class HumanDecisionRequest(BaseModel):
    job_id: str
    checkpoint: Literal["confirm_target", "confirm_features"]
    target_column: Optional[str] = None
    problem_type: Optional[str] = None
    selected_features: Optional[list[str]] = None
    remove_features: Optional[list[str]] = None


class JobStatusResponse(BaseModel):
    job_id: str
    status: str
    current_agent: Optional[str] = None
    progress_pct: int = 0
    awaiting_human_input: bool = False
    human_checkpoint: Optional[str] = None
    error: Optional[str] = None
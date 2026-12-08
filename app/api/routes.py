"""
DataForge AI — FastAPI routes.
HTTP interface to the LangGraph agent pipeline.
"""
import uuid
import os
import shutil
import asyncio
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse
from app.graph.graph import dataforge_graph
from app.graph.state import create_initial_state
from app.core.config import settings
from app.core.datastore import cleanup_job
from app.core.logging import get_logger

logger = get_logger(__name__)
router = APIRouter(prefix="/api/v1", tags=["DataForge AI"])

# ── In-memory job store ────────────────────────────────────
# Replace with Redis in production
job_store: dict = {}

# ── Agent progress percentages ─────────────────────────────
AGENT_PROGRESS = {
    "schema_agent": 10,
    "join_agent": 18,
    "human_checkpoint_1": 20,
    "cleaning_agent": 30,
    "feature_engineering_agent": 45,
    "feature_selection_agent": 60,
    "human_checkpoint_2": 65,
    "preprocessing_agent": 75,
    "output_agent": 88,
    "quality_auditor_agent": 100,
}


# ── Upload endpoint ────────────────────────────────────────

@router.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """
    Upload a raw data file.
    Supports: CSV, Excel, JSON, SQL, Parquet, TSV, TXT
    Returns: job_id to use in subsequent requests
    """
    job_id = str(uuid.uuid4())
    upload_dir = Path(settings.UPLOAD_DIR) / job_id
    upload_dir.mkdir(parents=True, exist_ok=True)

    file_path = upload_dir / file.filename
    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    ext = Path(file.filename).suffix.strip(".").lower()
    size_mb = round(os.path.getsize(file_path) / (1024 * 1024), 3)

    job_store[job_id] = {
        "status": "uploaded",
        "file_path": str(file_path),
        "file_name": file.filename,
        "file_extension": ext,
        "file_size_mb": size_mb,
        "state": None,
        "error": None,
    }

    logger.info(f"[API] File uploaded | job_id={job_id} | file={file.filename} | size={size_mb}MB")

    return {
        "job_id": job_id,
        "file_name": file.filename,
        "size_mb": size_mb,
        "extension": ext,
        "message": "File uploaded. Call /configure to start the pipeline.",
    }


# ── Upload multiple files (for multi-table support) ────────

@router.post("/upload-multiple")
async def upload_multiple_files(files: list[UploadFile] = File(...)):
    """
    Upload multiple files for multi-table join support.
    First file is primary. Additional files will be joined.
    Returns: job_id
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")

    job_id = str(uuid.uuid4())
    upload_dir = Path(settings.UPLOAD_DIR) / job_id
    upload_dir.mkdir(parents=True, exist_ok=True)

    primary = files[0]
    primary_path = upload_dir / primary.filename
    with open(primary_path, "wb") as f:
        shutil.copyfileobj(primary.file, f)

    additional = []
    for file in files[1:]:
        file_path = upload_dir / file.filename
        with open(file_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        additional.append({"name": file.filename, "path": str(file_path)})

    ext = Path(primary.filename).suffix.strip(".").lower()
    size_mb = round(os.path.getsize(primary_path) / (1024 * 1024), 3)

    job_store[job_id] = {
        "status": "uploaded",
        "file_path": str(primary_path),
        "file_name": primary.filename,
        "file_extension": ext,
        "file_size_mb": size_mb,
        "additional_files": additional,
        "state": None,
        "error": None,
    }

    logger.info(f"[API] {len(files)} files uploaded | job_id={job_id}")

    return {
        "job_id": job_id,
        "primary_file": primary.filename,
        "additional_files": [f["name"] for f in additional],
        "message": "Files uploaded. Call /configure to start the pipeline.",
    }


# ── Configure and start pipeline ───────────────────────────

@router.post("/configure")
async def configure_job(
    job_id: str,
    background_tasks: BackgroundTasks,
    target_mode: str = "auto_detect",
    target_column: str = None,
    problem_type: str = None,
    output_formats: str = "csv,python_script",
    human_in_loop: bool = False,
):
    """
    Configure the pipeline and start execution.

    Parameters:
    - job_id: from /upload
    - target_mode: auto_detect | user_specified
    - target_column: required if target_mode=user_specified
    - problem_type: classification | regression | clustering | anomaly_detection
    - output_formats: comma-separated — csv,python_script,sklearn_pipeline
    - human_in_loop: pause at checkpoints for user review
    """
    if job_id not in job_store:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    job = job_store[job_id]

    if job["status"] == "running":
        raise HTTPException(status_code=400, detail="Job is already running")

    formats = [f.strip() for f in output_formats.split(",") if f.strip()]
    valid_formats = {"csv", "python_script", "sklearn_pipeline"}
    invalid = set(formats) - valid_formats
    if invalid:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid output formats: {invalid}. Use: csv, python_script, sklearn_pipeline"
        )

    initial_state = create_initial_state(
        job_id=job_id,
        raw_file_path=job["file_path"],
        file_name=job["file_name"],
        file_extension=job["file_extension"],
        file_size_mb=job["file_size_mb"],
        human_in_loop=human_in_loop,
        target_mode=target_mode,
        target_column=target_column,
        output_formats=formats,
        operations={},
        additional_files=job.get("additional_files", []),
    )

    job_store[job_id]["status"] = "running"
    job_store[job_id]["state"] = initial_state

    background_tasks.add_task(_run_pipeline, job_id, initial_state, human_in_loop)

    logger.info(f"[API] Pipeline started | job_id={job_id} | human_in_loop={human_in_loop}")

    return {
        "job_id": job_id,
        "status": "running",
        "human_in_loop": human_in_loop,
        "message": "Pipeline started. Poll /status/{job_id} for progress.",
    }


# ── Status polling ─────────────────────────────────────────

@router.get("/status/{job_id}")
async def get_status(job_id: str):
    """
    Poll job status and progress.
    Returns current agent, progress percentage, and human checkpoint info.
    """
    if job_id not in job_store:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    job = job_store[job_id]
    state = job.get("state") or {}

    current_agent = None
    progress = 0
    awaiting_human = False
    human_checkpoint = None
    error = None

    if isinstance(state, dict):
        current_agent = state.get("current_agent")
        progress = AGENT_PROGRESS.get(current_agent, 0) if current_agent else 0
        awaiting_human = state.get("awaiting_human_input", False)
        human_checkpoint = state.get("human_checkpoint")
        error = state.get("error_state")

    return {
        "job_id": job_id,
        "status": job["status"],
        "current_agent": current_agent,
        "progress_pct": progress,
        "awaiting_human_input": awaiting_human,
        "human_checkpoint": human_checkpoint,
        "error": error,
    }


# ── Human-in-loop decision ─────────────────────────────────

@router.post("/human-decision/{job_id}")
async def submit_human_decision(
    job_id: str,
    background_tasks: BackgroundTasks,
    checkpoint: str = None,
    target_column: str = None,
    problem_type: str = None,
    selected_features: str = None,
    remove_features: str = None,
):
    """
    Submit user decisions at a human-in-loop checkpoint and resume the pipeline.

    Checkpoint 1 (confirm_target):
    - target_column: override the detected target column
    - problem_type: override the detected problem type

    Checkpoint 2 (confirm_features):
    - selected_features: comma-separated list of features to keep
    - remove_features: comma-separated list of features to remove
    """
    if job_id not in job_store:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    job = job_store[job_id]

    if job["status"] != "awaiting_human_input":
        raise HTTPException(
            status_code=400,
            detail=f"Job is not awaiting human input. Current status: {job['status']}"
        )

    state = job.get("state", {})
    human_decisions = state.get("human_decisions", {})

    if target_column:
        human_decisions["target_column"] = target_column
    if problem_type:
        human_decisions["problem_type"] = problem_type
    if selected_features:
        human_decisions["selected_features"] = [
            f.strip() for f in selected_features.split(",") if f.strip()
        ]
    if remove_features:
        human_decisions["remove_features"] = [
            f.strip() for f in remove_features.split(",") if f.strip()
        ]

    state["human_decisions"] = human_decisions
    state["awaiting_human_input"] = False
    job_store[job_id]["state"] = state
    job_store[job_id]["status"] = "running"

    background_tasks.add_task(_resume_pipeline, job_id)

    logger.info(f"[API] Human decision submitted | job_id={job_id} | decisions={human_decisions}")

    return {
        "job_id": job_id,
        "status": "running",
        "message": "Decision submitted. Pipeline resumed.",
        "decisions_received": human_decisions,
    }


# ── Results ────────────────────────────────────────────────

@router.get("/results/{job_id}")
async def get_results(job_id: str):
    """
    Get full pipeline results once complete.
    Returns summary, feature importance, decision log, and download URLs.
    """
    if job_id not in job_store:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    job = job_store[job_id]

    if job["status"] == "running":
        raise HTTPException(status_code=202, detail="Pipeline still running. Poll /status first.")

    if job["status"] == "awaiting_human_input":
        raise HTTPException(status_code=202, detail="Waiting for human input at checkpoint.")

    if job["status"] == "failed":
        raise HTTPException(
            status_code=500,
            detail=f"Pipeline failed: {job.get('error', 'Unknown error')}"
        )

    state = job.get("state", {})

    # Build download URLs from output paths
    output_paths = state.get("output_paths", {})
    download_urls = {}
    for fmt, path in output_paths.items():
        if path:
            file_name = Path(path).name
            download_urls[fmt] = f"/api/v1/download/{job_id}/{file_name}"

    return {
        "job_id": job_id,
        "status": job["status"],
        "summary": {
            "original_shape": f"{state.get('total_rows')} x {state.get('total_cols')}",
            "final_shape": state.get("current_shape"),
            "target_column": state.get("target_column"),
            "problem_type": state.get("problem_type"),
            "domain": state.get("dataset_domain"),
            "quality_score": state.get("data_quality_score"),
            "selected_features": state.get("selected_features", []),
            "engineered_features": state.get("engineered_features", []),
            "scaler_used": state.get("scaler_used"),
            "encoding_map": state.get("encoding_map", {}),
            "audit_passed": state.get("audit_passed"),
            "quality_issues": state.get("quality_issues", []),
        },
        "feature_importance": state.get("feature_importance", []),
        "decision_log": state.get("decision_log", []),
        "output_paths": output_paths,
        "download_urls": download_urls,
    }


# ── Download ───────────────────────────────────────────────

@router.get("/download/{job_id}/{file_name}")
async def download_file(job_id: str, file_name: str):
    """Download a generated output file."""
    file_path = Path(settings.OUTPUT_DIR) / job_id / file_name

    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"File {file_name} not found for job {job_id}"
        )
    
    # Serve HTML files with correct content type so browser renders them
    if file_name.endswith(".html"):
        return FileResponse(
            path=str(file_path),
            filename=file_name,
            media_type="text/html",  # ← renders in browser instead of downloading
        )

    return FileResponse(
        path=str(file_path),
        filename=file_name,
        media_type="application/octet-stream",
    )


# ── List jobs ──────────────────────────────────────────────

@router.get("/jobs")
async def list_jobs():
    """List all jobs and their current status."""
    return {
        "jobs": [
            {
                "job_id": job_id,
                "status": job["status"],
                "file_name": job.get("file_name"),
                "size_mb": job.get("file_size_mb"),
            }
            for job_id, job in job_store.items()
        ],
        "total": len(job_store),
    }


# ── Delete / cleanup job ───────────────────────────────────

@router.delete("/job/{job_id}")
async def delete_job(job_id: str):
    """Clean up job files and state from memory and disk."""
    if job_id not in job_store:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    # Clean datastore
    cleanup_job(job_id)

    # Clean upload files
    upload_dir = Path(settings.UPLOAD_DIR) / job_id
    if upload_dir.exists():
        shutil.rmtree(upload_dir)

    # Clean output files
    output_dir = Path(settings.OUTPUT_DIR) / job_id
    if output_dir.exists():
        shutil.rmtree(output_dir)

    job_store.pop(job_id, None)

    logger.info(f"[API] Job deleted | job_id={job_id}")

    return {"job_id": job_id, "status": "deleted"}


# ── Background pipeline runners ────────────────────────────

async def _run_pipeline(job_id: str, initial_state: dict, human_in_loop: bool):
    """Run the full LangGraph pipeline in background."""
    try:
        config = {"configurable": {"thread_id": job_id}}

        for event in dataforge_graph.stream(initial_state, config=config):
            for node_name, node_state in event.items():
                if isinstance(node_state, dict):
                    job_store[job_id]["state"] = node_state

                    # Check if waiting for human input
                    if node_state.get("awaiting_human_input"):
                        job_store[job_id]["status"] = "awaiting_human_input"
                        logger.info(f"[API] Paused at checkpoint | job_id={job_id} | checkpoint={node_state.get('human_checkpoint')}")
                        return

                    # Check for errors
                    if node_state.get("error_state"):
                        logger.error(f"[API] Agent error | job_id={job_id} | error={node_state['error_state']}")

        job_store[job_id]["status"] = "complete"
        logger.info(f"[API] Pipeline complete | job_id={job_id}")

    except Exception as e:
        logger.error(f"[API] Pipeline failed | job_id={job_id} | error={e}")
        job_store[job_id]["status"] = "failed"
        job_store[job_id]["error"] = str(e)


async def _resume_pipeline(job_id: str):
    """Resume the LangGraph pipeline after a human-in-loop checkpoint."""
    try:
        config = {"configurable": {"thread_id": job_id}}

        for event in dataforge_graph.stream(None, config=config):
            for node_name, node_state in event.items():
                if isinstance(node_state, dict):
                    job_store[job_id]["state"] = node_state

                    if node_state.get("awaiting_human_input"):
                        job_store[job_id]["status"] = "awaiting_human_input"
                        logger.info(f"[API] Paused at next checkpoint | job_id={job_id}")
                        return

        job_store[job_id]["status"] = "complete"
        logger.info(f"[API] Pipeline resumed and complete | job_id={job_id}")

    except Exception as e:
        logger.error(f"[API] Pipeline resume failed | job_id={job_id} | error={e}")
        job_store[job_id]["status"] = "failed"
        job_store[job_id]["error"] = str(e)
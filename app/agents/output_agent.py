"""
Output Generation Agent — fully LLM-driven with guaranteed completion.
Generates CSV, Python script, sklearn pipeline, and EDA report.
Retries on model glitches. Falls back to ensure all outputs exist.
"""
import json
from pathlib import Path
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool as langtool
from app.graph.state import DataForgeState
from app.core.llm_router import (
    get_output_llm, invoke_with_retry,
    is_finalize_tool, clean_tool_name
)
from app.core.config import settings
from app.tools.output_tools import (
    get_output_info,
    save_csv_splits,
    generate_python_script,
    serialize_sklearn_pipeline,
    generate_eda_report,
    finalize_outputs,
)
from app.core.logging import get_logger, log_agent_action

logger = get_logger(__name__)
AGENT_NAME = "OutputAgent"


def output_agent(state: DataForgeState) -> DataForgeState:
    """LangGraph node — Output Agent. Retries on model glitches."""
    max_agent_retries = 2

    result = state
    for attempt in range(max_agent_retries):
        result = _run_output_agent(state)

        if not result.get("error_state"):
            return result

        error_msg = result.get("error_state", "")
        if (
            "tool_use_failed" in error_msg
            or "Failed to parse tool call arguments" in error_msg
            or "did not match schema" in error_msg
            or "which was not in request.tools" in error_msg
        ):
            logger.warning(
                f"[{AGENT_NAME}] Model glitch (attempt {attempt + 1}/{max_agent_retries}) — retrying fresh"
            )
            continue
        else:
            return result

    return result


def _run_output_agent(state: DataForgeState) -> DataForgeState:
    """The actual output generation logic."""
    log_agent_action(logger, AGENT_NAME, "Starting")
    state = dict(state)
    state["current_agent"] = AGENT_NAME
    job_id = state["job_id"]
    output_formats = state.get("output_formats", ["csv"])

    try:
        llm = get_output_llm()

        accumulated = {
            "output_paths": {},
        }

        # ── Pre-injected tools — job_id never exposed to LLM ────

        @langtool
        def get_output_info_tool() -> str:
            """Get info about available data for output generation. Call FIRST. No arguments."""
            return get_output_info.invoke({"job_id": job_id})

        @langtool
        def save_csv_splits_tool() -> str:
            """Save train/val/test/full CSV files. No arguments needed."""
            result = save_csv_splits.invoke({"job_id": job_id})
            try:
                data = json.loads(result)
                for split, info in data.get("saved_files", {}).items():
                    accumulated["output_paths"][f"csv_{split}"] = info.get("path")
            except Exception:
                pass
            return result

        @langtool
        def generate_python_script_tool() -> str:
            """Generate a complete runnable Python preprocessing script. No arguments needed."""
            result = generate_python_script.invoke({
                "job_id": job_id,
                "file_name": state.get("file_name", "data.csv"),
                "target_column": state.get("target_column") or "",
                "problem_type": state.get("problem_type") or "classification",
                "columns_dropped": ",".join(state.get("columns_dropped", [])),
                "columns_imputed": ",".join(state.get("columns_imputed", [])),
                "encoding_map": json.dumps(state.get("encoding_map", {})),
                "scaler_used": state.get("scaler_used") or "standard",
                "selected_features": ",".join(state.get("selected_features", [])),
                "engineered_features": ",".join(state.get("engineered_features", [])),
                "domain": state.get("dataset_domain") or "generic",
            })
            try:
                data = json.loads(result)
                if data.get("status") == "script_generated":
                    accumulated["output_paths"]["python_script"] = data.get("path")
            except Exception:
                pass
            return result

        @langtool
        def serialize_sklearn_pipeline_tool() -> str:
            """Build and save sklearn Pipeline as .pkl file. No arguments needed."""
            result = serialize_sklearn_pipeline.invoke({
                "job_id": job_id,
                "scaler_type": state.get("scaler_used") or "standard",
                "target_column": state.get("target_column") or "",
            })
            try:
                data = json.loads(result)
                if data.get("status") == "pipeline_saved":
                    accumulated["output_paths"]["sklearn_pipeline"] = data.get("path")
            except Exception:
                pass
            return result

        @langtool
        def generate_eda_report_tool() -> str:
            """Generate HTML EDA report. Always call this. No arguments needed."""
            result = generate_eda_report.invoke({
                "job_id": job_id,
                "file_name": state.get("file_name", "data.csv"),
                "target_column": state.get("target_column") or "",
                "problem_type": state.get("problem_type") or "classification",
                "domain": state.get("dataset_domain") or "generic",
                "quality_score": state.get("data_quality_score") or 0,
                "decision_log": json.dumps(state.get("decision_log", [])),
                "feature_importance": json.dumps(state.get("feature_importance", [])),
                "total_rows": state.get("total_rows") or 0,
                "total_cols": state.get("total_cols") or 0,
            })
            try:
                data = json.loads(result)
                if data.get("status") == "report_generated":
                    accumulated["output_paths"]["eda_report"] = data.get("path")
            except Exception:
                pass
            return result

        @langtool
        def finalize_outputs_tool(generation_summary: str) -> str:
            """
            Mark output generation complete. Call this LAST.
            Args:
                generation_summary: one sentence summary of what was generated
            """
            return finalize_outputs.invoke({
                "job_id": job_id,
                "output_paths": json.dumps(accumulated["output_paths"]),
                "generation_summary": generation_summary,
            })

        OUTPUT_TOOLS = [
            get_output_info_tool,
            save_csv_splits_tool,
            generate_python_script_tool,
            serialize_sklearn_pipeline_tool,
            generate_eda_report_tool,
            finalize_outputs_tool,
        ]

        TOOL_MAP = {t.name: t for t in OUTPUT_TOOLS}
        llm_with_tools = llm.bind_tools(OUTPUT_TOOLS)

        messages = [
            SystemMessage(content=OUTPUT_SYSTEM_PROMPT),
            HumanMessage(content=_build_context(state)),
        ]

        max_iterations = 15
        iteration = 0
        finalized = False

        while iteration < max_iterations:
            iteration += 1
            log_agent_action(logger, AGENT_NAME, f"ReAct iteration {iteration}")

            response = invoke_with_retry(llm_with_tools, messages)
            messages.append(response)

            if not response.tool_calls:
                log_agent_action(logger, AGENT_NAME, "No more tool calls")
                break

            for tool_call in response.tool_calls:
                tool_name = clean_tool_name(tool_call["name"])
                tool_args = tool_call["args"]

                log_agent_action(logger, AGENT_NAME, f"Calling: {tool_name}", details=str(tool_args))

                tool_fn = TOOL_MAP.get(tool_name)
                try:
                    tool_result = tool_fn.invoke(tool_args) if tool_fn else json.dumps({"error": f"Tool {tool_name} not found"})
                except Exception as e:
                    tool_result = json.dumps({"error": str(e)})

                messages.append(ToolMessage(
                    content=tool_result,
                    tool_call_id=tool_call["id"],
                ))

                if is_finalize_tool(tool_name):
                    log_agent_action(logger, AGENT_NAME, "Finalize called — exiting loop")
                    finalized = True
                    break

            if finalized:
                break

        # ── Guaranteed fallback — ensure all requested outputs exist ──
        _ensure_outputs_complete(job_id, state, output_formats, accumulated)

        decision_log = list(state.get("decision_log", []))
        decision_log.append({
            "step": AGENT_NAME,
            "column": None,
            "action": "Output generation complete",
            "reason": f"Generated: {list(accumulated['output_paths'].keys())}",
            "method": "LLM ReAct with guaranteed fallback",
        })

        state.update({
            "output_complete": True,
            "output_paths": accumulated["output_paths"],
            "decision_log": decision_log,
            "agent_messages": {
                **state.get("agent_messages", {}),
                AGENT_NAME: [_serialize_message(m) for m in messages]
            },
            "error_state": None,
            "error_agent": None,
        })

        log_agent_action(logger, AGENT_NAME, "Completed",
                         details=f"outputs={list(accumulated['output_paths'].keys())}")

    except Exception as e:
        logger.error(f"[{AGENT_NAME}] Failed: {e}")
        state.update({"error_state": str(e), "error_agent": AGENT_NAME})

    return state


def _ensure_outputs_complete(
    job_id: str,
    state: dict,
    output_formats: list,
    accumulated: dict,
):
    """Guaranteed fallback — ensures every requested output format actually exists on disk."""
    output_dir = Path(settings.OUTPUT_DIR) / job_id

    # Fallback: CSV
    if "csv" in output_formats and "csv_train" not in accumulated["output_paths"]:
        try:
            result = save_csv_splits.invoke({"job_id": job_id})
            data = json.loads(result)
            for split, info in data.get("saved_files", {}).items():
                accumulated["output_paths"][f"csv_{split}"] = info.get("path")
            log_agent_action(logger, AGENT_NAME, "Fallback: saved CSV splits")
        except Exception as e:
            logger.warning(f"[{AGENT_NAME}] Fallback CSV save failed: {e}")

    # Fallback: Python script
    if "python_script" in output_formats and "python_script" not in accumulated["output_paths"]:
        try:
            result = generate_python_script.invoke({
                "job_id": job_id,
                "file_name": state.get("file_name", "data.csv"),
                "target_column": state.get("target_column") or "",
                "problem_type": state.get("problem_type") or "classification",
                "columns_dropped": ",".join(state.get("columns_dropped", [])),
                "columns_imputed": ",".join(state.get("columns_imputed", [])),
                "encoding_map": json.dumps(state.get("encoding_map", {})),
                "scaler_used": state.get("scaler_used") or "standard",
                "selected_features": ",".join(state.get("selected_features", [])),
                "engineered_features": ",".join(state.get("engineered_features", [])),
                "domain": state.get("dataset_domain") or "generic",
            })
            data = json.loads(result)
            if data.get("status") == "script_generated":
                accumulated["output_paths"]["python_script"] = data.get("path")
            log_agent_action(logger, AGENT_NAME, "Fallback: generated Python script")
        except Exception as e:
            logger.warning(f"[{AGENT_NAME}] Fallback script generation failed: {e}")

    # Fallback: sklearn pipeline
    if "sklearn_pipeline" in output_formats and "sklearn_pipeline" not in accumulated["output_paths"]:
        try:
            result = serialize_sklearn_pipeline.invoke({
                "job_id": job_id,
                "scaler_type": state.get("scaler_used") or "standard",
                "target_column": state.get("target_column") or "",
            })
            data = json.loads(result)
            if data.get("status") == "pipeline_saved":
                accumulated["output_paths"]["sklearn_pipeline"] = data.get("path")
            log_agent_action(logger, AGENT_NAME, "Fallback: serialized sklearn pipeline")
        except Exception as e:
            logger.warning(f"[{AGENT_NAME}] Fallback pipeline serialization failed: {e}")

    # Fallback: EDA report (always required)
    if "eda_report" not in accumulated["output_paths"]:
        try:
            result = generate_eda_report.invoke({
                "job_id": job_id,
                "file_name": state.get("file_name", "data.csv"),
                "target_column": state.get("target_column") or "",
                "problem_type": state.get("problem_type") or "classification",
                "domain": state.get("dataset_domain") or "generic",
                "quality_score": state.get("data_quality_score") or 0,
                "decision_log": json.dumps(state.get("decision_log", [])),
                "feature_importance": json.dumps(state.get("feature_importance", [])),
                "total_rows": state.get("total_rows") or 0,
                "total_cols": state.get("total_cols") or 0,
            })
            data = json.loads(result)
            if data.get("status") == "report_generated":
                accumulated["output_paths"]["eda_report"] = data.get("path")
            log_agent_action(logger, AGENT_NAME, "Fallback: generated EDA report")
        except Exception as e:
            logger.warning(f"[{AGENT_NAME}] Fallback EDA report failed: {e}")


OUTPUT_SYSTEM_PROMPT = """You are an Output Generation Agent for ML pipelines.

TOOLS — USE IN ORDER:
1. get_output_info_tool — no arguments, call FIRST
2. save_csv_splits_tool — no arguments, if csv requested
3. generate_python_script_tool — no arguments, if python_script requested
4. serialize_sklearn_pipeline_tool — no arguments, if sklearn_pipeline requested
5. generate_eda_report_tool — no arguments, ALWAYS call this
6. finalize_outputs_tool — REQUIRED — pass one sentence summary

RULES:
- Only call tools for formats that were actually requested
- ALWAYS call generate_eda_report_tool regardless of requested formats
- YOU MUST call finalize_outputs_tool as your final action"""


def _build_context(state: dict) -> str:
    return f"""Generate outputs for this processed dataset.

Requested formats: {state.get('output_formats', ['csv'])}
Target: {state.get('target_column')}
Problem type: {state.get('problem_type')}
Final shape: {state.get('current_shape')}

Call get_output_info_tool first.
Generate each requested format.
Always generate EDA report.
MUST call finalize_outputs_tool at the end."""


def _serialize_message(message) -> dict:
    return {
        "type": message.__class__.__name__,
        "content": str(message.content)[:500] if message.content else "",
    }
"""
Schema Intelligence Agent — fully LLM-driven.
Exits ReAct loop immediately after finalize_schema_tool is called.
"""
import json
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool as langtool
from app.graph.state import DataForgeState
from app.core.llm_router import get_schema_llm, invoke_with_retry, is_finalize_tool, clean_tool_name
from app.core.datastore import get_df, set_df, get_df_summary, set_profile
from app.tools.file_parser import parse_any_file
from app.tools.schema_tools import (
    compute_basic_stats,
    profile_columns,
    detect_data_types,
    compute_correlations,
    detect_target_column,
    detect_problem_type,
    compute_quality_score,
    finalize_schema,
)
from app.core.logging import get_logger, log_agent_action

logger = get_logger(__name__)
AGENT_NAME = "SchemaAgent"


def schema_agent(state: DataForgeState) -> DataForgeState:
    log_agent_action(logger, AGENT_NAME, "Starting")
    state["current_agent"] = AGENT_NAME
    job_id = state["job_id"]

    try:
        df = parse_any_file(state["raw_file_path"])
        set_df(job_id, df)
        log_agent_action(logger, AGENT_NAME, "File loaded", details=f"shape={df.shape}")

        llm = get_schema_llm()

        @langtool
        def compute_basic_stats_tool() -> str:
            """Compute basic dataset statistics. Call this FIRST. No arguments needed."""
            return compute_basic_stats.invoke({"job_id": job_id})

        @langtool
        def profile_columns_tool(columns: list) -> str:
            """Profile columns in detail. Args: columns: list of all column names."""
            return profile_columns.invoke({"job_id": job_id, "columns": columns})

        @langtool
        def detect_data_types_tool() -> str:
            """Detect semantic type of every column. No arguments needed."""
            return detect_data_types.invoke({"job_id": job_id})

        @langtool
        def compute_correlations_tool() -> str:
            """Compute correlations between numeric columns. No arguments needed."""
            return compute_correlations.invoke({"job_id": job_id})

        @langtool
        def detect_target_column_tool(column_profiles: str) -> str:
            """
            Identify the target column.
            Args:
                column_profiles: JSON string of column profiles from profile_columns_tool
            """
            return detect_target_column.invoke({
                "job_id": job_id,
                "column_profiles": column_profiles,
            })

        @langtool
        def detect_problem_type_tool(
            target_column: str,
            is_time_series: bool = False,
        ) -> str:
            """
            Determine ML problem type.
            Args:
                target_column: identified target column name
                is_time_series: true if sequential time data exists
            """
            return detect_problem_type.invoke({
                "job_id": job_id,
                "target_column": target_column,
                "is_time_series": is_time_series,
            })

        @langtool
        def compute_quality_score_tool() -> str:
            """Compute 0-100 data quality score. No arguments needed."""
            return compute_quality_score.invoke({"job_id": job_id})

        @langtool
        def finalize_schema_tool(
            target_column: str,
            problem_type: str,
            domain: str,
            is_time_series: bool,
            quality_score: float,
            reasoning_summary: str,
        ) -> str:
            """
            Save final schema. Call this LAST — agent stops after this.
            Args:
                target_column: confirmed target column name
                problem_type: classification | regression | clustering | anomaly_detection
                domain: biology | financial | healthcare | ecommerce | hr | generic
                is_time_series: true or false
                quality_score: number from compute_quality_score_tool
                reasoning_summary: one sentence summary
            """
            return finalize_schema.invoke({
                "job_id": job_id,
                "target_column": target_column,
                "problem_type": problem_type,
                "domain": domain,
                "is_time_series": is_time_series,
                "quality_score": quality_score,
                "reasoning_summary": reasoning_summary,
            })

        SCHEMA_TOOLS = [
            compute_basic_stats_tool,
            profile_columns_tool,
            detect_data_types_tool,
            compute_correlations_tool,
            detect_target_column_tool,
            detect_problem_type_tool,
            compute_quality_score_tool,
            finalize_schema_tool,
        ]

        TOOL_MAP = {t.name: t for t in SCHEMA_TOOLS}
        llm_with_tools = llm.bind_tools(SCHEMA_TOOLS)

        messages = [
            SystemMessage(content=SCHEMA_SYSTEM_PROMPT),
            HumanMessage(content=_build_context(state, df)),
        ]

        max_iterations = 15
        iteration = 0

        while iteration < max_iterations:
            iteration += 1
            log_agent_action(logger, AGENT_NAME, f"ReAct iteration {iteration}")

            response = invoke_with_retry(llm_with_tools, messages)
            messages.append(response)

            if not response.tool_calls:
                log_agent_action(logger, AGENT_NAME, "Completed — no more tool calls")
                break

            finalized = False
            for tool_call in response.tool_calls:
                tool_name = clean_tool_name(tool_call["name"])
                tool_args = tool_call["args"]

                log_agent_action(
                    logger, AGENT_NAME,
                    f"Calling tool: {tool_name}",
                    details=str(tool_args)
                )

                tool_fn = TOOL_MAP.get(tool_name)
                try:
                    tool_result = tool_fn.invoke(tool_args) if tool_fn else json.dumps({"error": f"Tool {tool_name} not found"})
                except Exception as e:
                    tool_result = json.dumps({"error": str(e)})

                messages.append(ToolMessage(
                    content=tool_result,
                    tool_call_id=tool_call["id"],
                ))

                # ── EXIT IMMEDIATELY after any finalize tool ──────
                if is_finalize_tool(tool_name):
                    log_agent_action(logger, AGENT_NAME, f"Finalize tool called — exiting loop")
                    finalized = True
                    break

            if finalized:
                break

        schema_results = _extract_schema_results(messages)
        summary = get_df_summary(job_id)

        resolved_target = (
            state.get("target_column")
            or schema_results.get("target_column")
            or None
        )
        resolved_problem_type = (
            state.get("problem_type")
            or schema_results.get("problem_type")
            or None
        )

        decision_log = list(state.get("decision_log", []))
        decision_log.append({
            "step": AGENT_NAME,
            "column": resolved_target,
            "action": "Schema analysis complete",
            "reason": schema_results.get("reasoning_summary", "LLM schema analysis"),
            "method": "LLM ReAct with tools",
        })

        state.update({
            "schema_complete": True,
            "schema_profile": state.get("schema_profile") or [],
            "detected_target_column": schema_results.get("target_column"),
            "target_column": resolved_target,
            "detected_problem_type": schema_results.get("problem_type"),
            "problem_type": resolved_problem_type,
            "dataset_domain": schema_results.get("domain", "generic"),
            "is_time_series": schema_results.get("is_time_series", False),
            "data_quality_score": schema_results.get("quality_score"),
            "total_rows": summary.get("shape", [None, None])[0],
            "total_cols": summary.get("shape", [None, None])[1],
            "current_shape": summary.get("shape"),
            "current_columns": summary.get("columns"),
            "current_dtypes": summary.get("dtypes"),
            "current_missing": summary.get("missing"),
            "current_sample": summary.get("sample"),
            "decision_log": decision_log,
            "agent_messages": {
                **state.get("agent_messages", {}),
                AGENT_NAME: [_serialize_message(m) for m in messages]
            },
        })

        log_agent_action(logger, AGENT_NAME, "Completed",
                         details=f"target={resolved_target} | type={resolved_problem_type}")

    except Exception as e:
        logger.error(f"[{AGENT_NAME}] Failed: {e}")
        state.update({"error_state": str(e), "error_agent": AGENT_NAME})

    return state


SCHEMA_SYSTEM_PROMPT = """You are a Data Scientist analyzing a dataset schema.

TOOLS — USE IN THIS EXACT ORDER:
1. compute_basic_stats_tool
2. profile_columns_tool — pass all column names
3. detect_data_types_tool
4. compute_correlations_tool
5. detect_target_column_tool — pass profile output as JSON string
6. detect_problem_type_tool — pass target column name
7. compute_quality_score_tool
8. finalize_schema_tool — STOP after calling this

RULES:
- Call finalize_schema_tool ONCE then STOP immediately
- Do not call any tool after finalize_schema_tool
- Do not repeat the sequence
- Low cardinality categorical column = classification target
- Last column = likely target"""


def _build_context(state: DataForgeState, df) -> str:
    target_info = (
        f"User specified target: '{state['target_column']}'"
        if state.get("target_mode") == "user_specified" and state.get("target_column")
        else "Detect the target column automatically."
    )
    return f"""Analyze this dataset.

Job ID: {state['job_id']}
File: {state['file_name']}
Shape: {df.shape[0]} rows x {df.shape[1]} columns
Columns: {df.columns.tolist()}
{target_info}

Sample:
{df.head(3).to_string()}

Follow the tool order. Call finalize_schema_tool once and stop."""


def _extract_schema_results(messages: list) -> dict:
    for message in reversed(messages):
        if isinstance(message, ToolMessage):
            try:
                result = json.loads(message.content)
                if result.get("status") == "schema_finalized":
                    return result
            except Exception:
                continue

    # Fallback — scan all tool messages
    extracted = {
        "target_column": None,
        "problem_type": None,
        "domain": "generic",
        "is_time_series": False,
        "quality_score": 50.0,
        "reasoning_summary": "",
    }
    for message in reversed(messages):
        if isinstance(message, ToolMessage):
            try:
                result = json.loads(message.content)
                if result.get("top_candidate"):
                    extracted["target_column"] = result["top_candidate"]
                if result.get("problem_type"):
                    extracted["problem_type"] = result["problem_type"]
                if result.get("overall_score"):
                    extracted["quality_score"] = result["overall_score"]
                if result.get("domain"):
                    extracted["domain"] = result["domain"]
            except Exception:
                continue
    return extracted


def _serialize_message(message) -> dict:
    return {
        "type": message.__class__.__name__,
        "content": str(message.content)[:500] if message.content else "",
    }
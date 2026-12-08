"""
Data Cleaning Agent — fully LLM-driven.
LLM reasons about each column and decides what cleaning to apply.
Uses ReAct loop with tool calling. Retries on model glitches.
"""
import json
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage, AIMessage
from app.graph.state import DataForgeState
from app.core.llm_router import get_cleaning_llm, clean_tool_name, invoke_with_retry, is_finalize_tool
from app.core.datastore import get_df, get_df_summary
from app.tools.cleaning_tools import (
    get_dataframe_info,
    check_missing_values,
    drop_column,
    impute_column,
    add_missing_indicator,
    remove_duplicates,
    detect_and_handle_outliers,
    fix_data_type,
    normalize_text_column,
    drop_rows_where_target_null,
    finalize_cleaning,
)
from app.prompts.cleaning_prompt import CLEANING_SYSTEM_PROMPT
from app.core.logging import get_logger, log_agent_action

logger = get_logger(__name__)
AGENT_NAME = "CleaningAgent"

CLEANING_TOOLS = [
    get_dataframe_info,
    check_missing_values,
    drop_column,
    impute_column,
    add_missing_indicator,
    remove_duplicates,
    detect_and_handle_outliers,
    fix_data_type,
    normalize_text_column,
    drop_rows_where_target_null,
    finalize_cleaning,
]

TOOL_MAP = {tool.name: tool for tool in CLEANING_TOOLS}


def cleaning_agent(state: DataForgeState) -> DataForgeState:
    """
    LangGraph node — Data Cleaning Agent.
    Retries the whole agent if the model glitches (garbled tool args).
    """
    max_agent_retries = 2

    result = state
    for attempt in range(max_agent_retries):
        result = _run_cleaning_agent(state)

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
                f"[{AGENT_NAME}] Model glitch detected (attempt {attempt + 1}/{max_agent_retries}) — retrying fresh"
            )
            continue
        else:
            # Different kind of error — don't retry
            return result

    return result


def _run_cleaning_agent(state: DataForgeState) -> DataForgeState:
    """
    The actual cleaning agent logic.
    Fully LLM-driven — no hardcoded rules.
    """
    log_agent_action(logger, AGENT_NAME, "Starting")
    state = dict(state)  # work on a fresh copy each attempt
    state["current_agent"] = AGENT_NAME
    job_id = state["job_id"]

    try:
        llm = get_cleaning_llm()
        llm_with_tools = llm.bind_tools(CLEANING_TOOLS)

        context = _build_context(state)

        messages = [
            SystemMessage(content=CLEANING_SYSTEM_PROMPT),
            HumanMessage(content=context),
        ]

        max_iterations = 25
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

                if is_finalize_tool(tool_name):
                    log_agent_action(logger, AGENT_NAME, "Finalize tool called — exiting loop")
                    finalized = True
                    break

            if finalized:
                break

        cleaning_results = _extract_cleaning_results(messages)
        summary = get_df_summary(job_id)

        decision_log = list(state.get("decision_log", []))
        decision_log.append({
            "step": AGENT_NAME,
            "column": None,
            "action": "Data cleaning complete",
            "reason": cleaning_results.get("summary", "LLM cleaning agent"),
            "method": "LLM ReAct with tools",
        })

        state.update({
            "cleaning_complete": True,
            "columns_dropped": cleaning_results.get("columns_dropped", []),
            "columns_imputed": cleaning_results.get("columns_imputed", []),
            "outliers_handled": cleaning_results.get("outliers_handled", []),
            "rows_after_cleaning": cleaning_results.get("final_shape", {}).get("rows"),
            "cols_after_cleaning": cleaning_results.get("final_shape", {}).get("cols"),
            "current_shape": summary.get("shape"),
            "current_columns": summary.get("columns"),
            "current_dtypes": summary.get("dtypes"),
            "current_missing": summary.get("missing"),
            "decision_log": decision_log,
            "agent_messages": {
                **state.get("agent_messages", {}),
                AGENT_NAME: [_serialize_message(m) for m in messages]
            },
            "error_state": None,
            "error_agent": None,
        })

        log_agent_action(
            logger, AGENT_NAME, "Completed",
            details=f"shape={summary.get('shape')} | dropped={cleaning_results.get('columns_dropped')} | imputed={cleaning_results.get('columns_imputed')}"
        )

    except Exception as e:
        logger.error(f"[{AGENT_NAME}] Failed: {e}")
        state.update({
            "error_state": str(e),
            "error_agent": AGENT_NAME,
        })

    return state


def _build_context(state: DataForgeState) -> str:
    return f"""Clean this dataset for machine learning.

Job ID: {state['job_id']}
File: {state['file_name']}
Target column: {state.get('target_column') or 'Not specified'}
Problem type: {state.get('problem_type') or 'Not specified'}
Domain: {state.get('dataset_domain') or 'generic'}

Current data shape: {state.get('current_shape')}
Columns: {state.get('current_columns')}
Known missing values: {state.get('current_missing')}

Schema profile summary:
{json.dumps(state.get('schema_profile', [])[:10], indent=2, default=str)}

Start by calling get_dataframe_info to see the current state.
Then check_missing_values for detailed analysis.
Work through every column systematically.
Remember: NEVER impute the target column '{state.get('target_column')}' — drop rows instead.
Call finalize_cleaning when all steps are complete."""


def _extract_cleaning_results(messages: list) -> dict:
    for message in reversed(messages):
        if isinstance(message, ToolMessage):
            try:
                result = json.loads(message.content)
                if result.get("status") == "cleaning_complete":
                    return result
            except Exception:
                continue
    return {}


def _serialize_message(message) -> dict:
    return {
        "type": message.__class__.__name__,
        "content": str(message.content)[:500] if message.content else "",
    }
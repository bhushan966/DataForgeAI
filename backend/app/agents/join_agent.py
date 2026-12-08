"""
Join Agent — fully LLM-driven.
Merges multiple uploaded tables into one clean dataset.
Only runs when multiple files are uploaded.
"""
import json
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from app.graph.state import DataForgeState
from app.core.llm_router import invoke_with_retry, is_finalize_tool, clean_tool_name
from app.core.llm_router import get_join_llm
from app.core.datastore import (
    get_df_summary, set_secondary_frames,
    has_secondary_frames
)
from app.tools.join_tools import (
    inspect_all_tables,
    find_join_keys,
    preview_join,
    execute_join,
    validate_join_result,
    drop_redundant_columns,
    finalize_join,
)
from app.tools.file_parser import parse_multiple_files
from app.prompts.join_prompt import JOIN_SYSTEM_PROMPT
from app.core.logging import get_logger, log_agent_action

logger = get_logger(__name__)
AGENT_NAME = "JoinAgent"

JOIN_TOOLS = [
    inspect_all_tables,
    find_join_keys,
    preview_join,
    execute_join,
    validate_join_result,
    drop_redundant_columns,
    finalize_join,
]

TOOL_MAP = {tool.name: tool for tool in JOIN_TOOLS}


def join_agent(state: DataForgeState) -> DataForgeState:
    """
    LangGraph node — Join Agent.
    Only runs when has_multiple_files is True.
    Skips automatically if only one file uploaded.
    """
    log_agent_action(logger, AGENT_NAME, "Starting")
    state["current_agent"] = AGENT_NAME
    job_id = state["job_id"]

    # Skip if no additional files
    if not state.get("has_multiple_files"):
        log_agent_action(logger, AGENT_NAME, "Skipped — single file upload")
        state.update({
            "join_complete": True,
            "join_strategy": "single_file_no_join_needed",
            "tables_merged": 1,
        })
        return state

    try:
        # Parse and store additional files
        additional_files = state.get("additional_files", [])
        if additional_files:
            parsed = parse_multiple_files(additional_files)
            set_secondary_frames(job_id, parsed)
            log_agent_action(
                logger, AGENT_NAME,
                f"Loaded {len(parsed)} secondary tables"
            )

        llm = get_join_llm()
        llm_with_tools = llm.bind_tools(JOIN_TOOLS)

        messages = [
            SystemMessage(content=JOIN_SYSTEM_PROMPT),
            HumanMessage(content=_build_context(state)),
        ]

        max_iterations = 20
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

        join_results = _extract_join_results(messages)
        summary = get_df_summary(job_id)

        decision_log = list(state.get("decision_log", []))
        decision_log.append({
            "step": AGENT_NAME,
            "column": None,
            "action": f"Joined {join_results.get('tables_merged', 1)} tables",
            "reason": join_results.get("join_summary", "LLM join agent"),
            "method": "LLM ReAct with tools",
        })

        state.update({
            "join_complete": True,
            "join_performed": True,
            "join_strategy": join_results.get("join_strategy", ""),
            "tables_merged": join_results.get("tables_merged", 1),
            "current_shape": summary.get("shape"),
            "current_columns": summary.get("columns"),
            "decision_log": decision_log,
            "agent_messages": {
                **state.get("agent_messages", {}),
                AGENT_NAME: [_serialize_message(m) for m in messages]
            },
        })

        log_agent_action(
            logger, AGENT_NAME, "Completed",
            details=f"tables={join_results.get('tables_merged')} | shape={summary.get('shape')}"
        )

    except Exception as e:
        logger.error(f"[{AGENT_NAME}] Failed: {e}")
        state.update({"error_state": str(e), "error_agent": AGENT_NAME})

    return state


def _build_context(state: DataForgeState) -> str:
    additional = state.get("additional_files", [])
    file_names = [f.get("name", "unknown") for f in additional]

    return f"""Merge multiple uploaded tables into one clean dataset.

Job ID: {state['job_id']}
Primary file: {state['file_name']}
Additional files: {file_names}
Total tables to merge: {1 + len(additional)}

Target column hint: {state.get('target_column') or 'Not specified yet — Schema Agent will detect it after join'}
Problem type hint: {state.get('problem_type') or 'Not specified yet'}

Start with inspect_all_tables to understand all tables.
Find join keys between tables.
Preview the join before executing.
Validate the result.
Call finalize_join when done."""


def _extract_join_results(messages: list) -> dict:
    for message in reversed(messages):
        if isinstance(message, ToolMessage):
            try:
                result = json.loads(message.content)
                if result.get("status") == "join_complete":
                    return result
            except Exception:
                continue
    return {}


def _serialize_message(message) -> dict:
    return {
        "type": message.__class__.__name__,
        "content": str(message.content)[:500] if message.content else "",
    }
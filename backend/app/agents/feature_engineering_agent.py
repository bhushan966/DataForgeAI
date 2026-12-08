"""
Feature Engineering Agent — fully LLM-driven.
LLM creates meaningful features. job_id pre-injected into all tools.
Retries on model glitches.
"""
import json
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool as langtool
from app.graph.state import DataForgeState
from app.core.llm_router import (
    get_feature_engineering_llm, invoke_with_retry,
    clean_tool_name, is_finalize_tool
)
from app.core.datastore import get_df_summary
from app.tools.feature_engineering_tools import (
    get_current_features,
    decompose_datetime_column,
    create_interaction_features,
    apply_log_transform,
    create_polynomial_features,
    create_binning_features,
    extract_text_features,
    create_date_diff_feature,
    create_aggregation_features,
    drop_engineered_feature,
    finalize_feature_engineering,
)
from app.core.logging import get_logger, log_agent_action

logger = get_logger(__name__)
AGENT_NAME = "FeatureEngineeringAgent"


def feature_engineering_agent(state: DataForgeState) -> DataForgeState:
    """LangGraph node — Feature Engineering Agent. Retries on model glitches."""
    max_agent_retries = 3

    result = state
    for attempt in range(max_agent_retries):
        result = _run_feature_engineering_agent(state)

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


def _run_feature_engineering_agent(state: DataForgeState) -> DataForgeState:
    """The actual feature engineering logic."""
    log_agent_action(logger, AGENT_NAME, "Starting")
    state = dict(state)
    state["current_agent"] = AGENT_NAME
    job_id = state["job_id"]

    try:
        llm = get_feature_engineering_llm()

        # ── Pre-inject job_id into all tools ──────────────

        @langtool
        def get_current_features_tool() -> str:
            """Get current feature list. Call this FIRST. No arguments needed."""
            return get_current_features.invoke({"job_id": job_id})

        @langtool
        def create_interaction_features_tool(
            column_a: str,
            column_b: str,
            operation: str,
        ) -> str:
            """
            Create interaction feature between two numeric columns.
            Args:
                column_a: first numeric column name
                column_b: second numeric column name
                operation: multiply | divide | add | subtract
            """
            return create_interaction_features.invoke({
                "job_id": job_id,
                "column_a": column_a,
                "column_b": column_b,
                "operation": operation,
            })

        @langtool
        def apply_log_transform_tool(column: str) -> str:
            """
            Apply log1p transform to a right-skewed numeric column.
            Only use when skewness > 1.0 AND all values are non-negative.
            Args:
                column: numeric column to transform
            """
            return apply_log_transform.invoke({"job_id": job_id, "column": column})

        @langtool
        def create_polynomial_features_tool(column: str, degree: int) -> str:
            """
            Create squared or cubed features for a numeric column.
            Args:
                column: numeric column name
                degree: 2 for squared, 3 for cubed
            """
            return create_polynomial_features.invoke({
                "job_id": job_id,
                "column": column,
                "degree": degree,
            })

        @langtool
        def create_binning_features_tool(
            column: str,
            n_bins: int,
            strategy: str,
        ) -> str:
            """
            Bin a continuous column into discrete categories.
            Args:
                column: numeric column to bin
                n_bins: number of bins (3, 4, or 5)
                strategy: quantile | uniform
            """
            return create_binning_features.invoke({
                "job_id": job_id,
                "column": column,
                "n_bins": n_bins,
                "strategy": strategy,
            })

        @langtool
        def decompose_datetime_column_tool(column: str) -> str:
            """
            Extract year, month, day, weekday etc from a datetime column.
            Args:
                column: datetime column name
            """
            return decompose_datetime_column.invoke({
                "job_id": job_id,
                "column": column,
            })

        @langtool
        def extract_text_features_tool(column: str) -> str:
            """
            Extract char_count, word_count etc from a text column.
            Args:
                column: text/string column name
            """
            return extract_text_features.invoke({
                "job_id": job_id,
                "column": column,
            })

        @langtool
        def drop_engineered_feature_tool(column: str, reason: str) -> str:
            """
            Drop a feature that was created but adds no value.
            Args:
                column: column to drop
                reason: why dropping this feature
            """
            return drop_engineered_feature.invoke({
                "job_id": job_id,
                "column": column,
                "reason": reason,
            })

        @langtool
        def finalize_feature_engineering_tool(features_created: str) -> str:
            """
            Mark feature engineering complete. Call this LAST.
            Args:
                features_created: comma-separated list of new feature names created
            """
            return finalize_feature_engineering.invoke({
                "job_id": job_id,
                "summary": f"Created features: {features_created}",
                "features_created": features_created,
            })

        FE_TOOLS = [
            get_current_features_tool,
            create_interaction_features_tool,
            apply_log_transform_tool,
            create_polynomial_features_tool,
            create_binning_features_tool,
            decompose_datetime_column_tool,
            extract_text_features_tool,
            drop_engineered_feature_tool,
            finalize_feature_engineering_tool,
        ]

        TOOL_MAP = {t.name: t for t in FE_TOOLS}
        llm_with_tools = llm.bind_tools(FE_TOOLS)

        messages = [
            SystemMessage(content=_build_system_prompt()),
            HumanMessage(content=_build_context(state)),
        ]

        max_iterations = 20
        iteration = 0
        finalized = False

        while iteration < max_iterations:
            iteration += 1
            log_agent_action(logger, AGENT_NAME, f"ReAct iteration {iteration}")

            response = invoke_with_retry(llm_with_tools, messages)
            messages.append(response)

            if not response.tool_calls:
                log_agent_action(logger, AGENT_NAME, "Completed — no more tool calls")
                break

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

        fe_results = _extract_fe_results(messages)
        summary = get_df_summary(job_id)

        decision_log = list(state.get("decision_log", []))
        decision_log.append({
            "step": AGENT_NAME,
            "column": None,
            "action": "Feature engineering complete",
            "reason": f"Created: {fe_results.get('features_created', [])}",
            "method": "LLM ReAct with tools",
        })

        state.update({
            "feature_engineering_complete": True,
            "engineered_features": fe_results.get("features_created", []),
            "features_before_engineering": state.get("cols_after_cleaning"),
            "features_after_engineering": summary.get("shape", [None, None])[1],
            "current_shape": summary.get("shape"),
            "current_columns": summary.get("columns"),
            "decision_log": decision_log,
            "agent_messages": {
                **state.get("agent_messages", {}),
                AGENT_NAME: [_serialize_message(m) for m in messages]
            },
            "error_state": None,
            "error_agent": None,
        })

        log_agent_action(logger, AGENT_NAME, "Completed",
                         details=f"new features={len(fe_results.get('features_created', []))}")

    except Exception as e:
        logger.error(f"[{AGENT_NAME}] Failed: {e}")
        state.update({"error_state": str(e), "error_agent": AGENT_NAME})

    return state


def _build_system_prompt() -> str:
    return """You are a Feature Engineering Agent. Create useful ML features from existing columns.

RULES — FOLLOW STRICTLY:
1. Call get_current_features_tool FIRST — no arguments needed
2. Look at the columns and domain — decide what to create
3. Call each feature creation tool IMMEDIATELY — do not plan first
4. After creating 3-5 good features, call finalize_feature_engineering_tool
5. NEVER write long explanations — call tools directly

WHAT TO CREATE:
- Interaction features: multiply or divide related numeric columns
- Polynomial: squared terms for important numeric columns
- Log transform: only if skewness > 1.0 and all values positive
- Datetime decomposition: only if datetime columns exist
- Text features: only if text columns exist

STOP after creating 5-8 features maximum.
Call finalize_feature_engineering_tool with comma-separated feature names.
Do NOT overthink — act immediately."""


def _build_context(state: DataForgeState) -> str:
    return f"""Create features for this dataset.

File: {state['file_name']}
Domain: {state.get('dataset_domain', 'generic')}
Target: {state.get('target_column', 'unknown')}
Problem type: {state.get('problem_type', 'classification')}
Current columns: {state.get('current_columns')}
Current shape: {state.get('current_shape')}

IMPORTANT:
- Do NOT pass job_id to any tool — it is pre-configured
- Call get_current_features_tool first
- Create 3-5 features maximum
- Call finalize_feature_engineering_tool when done
- Do NOT write long planning text — call tools directly"""


def _extract_fe_results(messages: list) -> dict:
    for message in reversed(messages):
        if isinstance(message, ToolMessage):
            try:
                result = json.loads(message.content)
                if result.get("status") == "feature_engineering_complete":
                    return result
            except Exception:
                continue
    return {}


def _serialize_message(message) -> dict:
    return {
        "type": message.__class__.__name__,
        "content": str(message.content)[:500] if message.content else "",
    }
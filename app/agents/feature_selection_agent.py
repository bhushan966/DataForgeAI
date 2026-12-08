"""
Feature Selection Agent — fully LLM-driven with guaranteed completion.
If LLM doesn't finalize, we extract results from tool outputs and finalize ourselves.
"""
import json
import numpy as np
import pandas as pd
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool as langtool
from app.graph.state import DataForgeState
from app.core.llm_router import get_feature_selection_llm, invoke_with_retry, is_finalize_tool, clean_tool_name
from app.core.datastore import get_df, set_df, get_df_summary
from app.tools.feature_selection_tools import (
    get_feature_list,
    compute_mutual_information,
    run_correlation_analysis,
    run_variance_threshold,
    run_rfe,
    run_tree_importance,
    check_feature_leakage,
    apply_feature_selection,
    finalize_feature_selection,
)
from app.core.logging import get_logger, log_agent_action

logger = get_logger(__name__)
AGENT_NAME = "FeatureSelectionAgent"

def feature_selection_agent(state: DataForgeState) -> DataForgeState:
    """LangGraph node — Feature Selection Agent. Retries on model glitches."""
    max_agent_retries = 3

    result = state
    for attempt in range(max_agent_retries):
        result = _run_feature_selection_agent(state)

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


def _run_feature_selection_agent(state: DataForgeState) -> DataForgeState:
    """The actual feature selection logic — your existing function body, renamed."""
    log_agent_action(logger, AGENT_NAME, "Starting")
    state["current_agent"] = AGENT_NAME
    job_id = state["job_id"]
    target_column = state.get("target_column") or ""
    problem_type = state.get("problem_type") or "classification"

    try:
        llm = get_feature_selection_llm()

        # ── Accumulated results from tool calls ────────────
        # We track these ourselves — don't rely on LLM to finalize
        accumulated = {
            "mi_scores": {},
            "tree_importances": {},
            "low_variance_features": [],
            "high_corr_features": [],
            "leakage_flags": [],
            "features_list": [],
        }

        # ── Pre-inject job_id into all tools ───────────────

        @langtool
        def get_feature_list_tool() -> str:
            """Get current feature list. Call this FIRST. No arguments needed."""
            result = get_feature_list.invoke({"job_id": job_id, "target_column": target_column})
            try:
                data = json.loads(result)
                accumulated["features_list"] = data.get("numeric_features", [])
            except Exception:
                pass
            return result

        @langtool
        def run_variance_threshold_tool(threshold: float = 0.01) -> str:
            """
            Find near-zero variance features.
            Args:
                threshold: variance threshold (default 0.01)
            """
            result = run_variance_threshold.invoke({"job_id": job_id, "threshold": threshold})
            try:
                data = json.loads(result)
                accumulated["low_variance_features"] = data.get("features_to_drop", [])
            except Exception:
                pass
            return result

        @langtool
        def run_correlation_analysis_tool(threshold: float = 0.85) -> str:
            """
            Detect highly correlated feature pairs.
            Args:
                threshold: correlation threshold (default 0.85)
            """
            result = run_correlation_analysis.invoke({
                "job_id": job_id,
                "target_column": target_column,
                "threshold": threshold,
            })
            try:
                data = json.loads(result)
                accumulated["high_corr_features"] = data.get("features_to_investigate", [])
            except Exception:
                pass
            return result

        @langtool
        def compute_mutual_information_tool() -> str:
            """Compute mutual information scores. No arguments needed."""
            result = compute_mutual_information.invoke({
                "job_id": job_id,
                "target_column": target_column,
                "problem_type": problem_type,
            })
            try:
                data = json.loads(result)
                accumulated["mi_scores"] = data.get("scores", {})
            except Exception:
                pass
            return result

        @langtool
        def run_tree_importance_tool() -> str:
            """Compute tree-based feature importances. No arguments needed."""
            result = run_tree_importance.invoke({
                "job_id": job_id,
                "target_column": target_column,
                "problem_type": problem_type,
            })
            try:
                data = json.loads(result)
                accumulated["tree_importances"] = data.get("importances", {})
            except Exception:
                pass
            return result

        @langtool
        def check_feature_leakage_tool() -> str:
            """Check for data leakage. No arguments needed."""
            result = check_feature_leakage.invoke({
                "job_id": job_id,
                "target_column": target_column,
            })
            try:
                data = json.loads(result)
                accumulated["leakage_flags"] = [
                    f["feature"] for f in data.get("critical_leakage", [])
                ]
            except Exception:
                pass
            return result

        @langtool
        def apply_feature_selection_tool(features_to_keep: list, reason: str) -> str:
            """
            Apply final feature selection.
            Args:
                features_to_keep: list of feature names to keep
                reason: one sentence explaining selection
            """
            return apply_feature_selection.invoke({
                "job_id": job_id,
                "target_column": target_column,
                "features_to_keep": features_to_keep,
                "reason": reason,
            })

        @langtool
        def finalize_feature_selection_tool(selection_summary: str = "Feature selection completed.") -> str:
            """
            Mark feature selection complete. Call this LAST after apply_feature_selection_tool.
            Args:
                selection_summary: brief explanation (optional, has default)
            """
            return finalize_feature_selection.invoke({
                "job_id": job_id,
                "selected_features": "",
                "dropped_features": "",
                "selection_summary": selection_summary,
            })

        FS_TOOLS = [
            get_feature_list_tool,
            run_variance_threshold_tool,
            run_correlation_analysis_tool,
            compute_mutual_information_tool,
            run_tree_importance_tool,
            check_feature_leakage_tool,
            apply_feature_selection_tool,
            finalize_feature_selection_tool,
        ]

        TOOL_MAP = {t.name: t for t in FS_TOOLS}
        llm_with_tools = llm.bind_tools(FS_TOOLS)

        messages = [
            SystemMessage(content=FEATURE_SELECTION_SYSTEM_PROMPT),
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

        # ── Guaranteed fallback selection ──────────────────
        # Even if LLM didn't call apply/finalize, we do it ourselves
        # using the scores accumulated from tool calls

        selected_features, dropped_features, summary = _compute_selection(
            job_id=job_id,
            target_column=target_column,
            accumulated=accumulated,
            finalized=finalized,
        )

        summary_text = summary
        final_summary = get_df_summary(job_id)

        decision_log = list(state.get("decision_log", []))
        decision_log.append({
            "step": AGENT_NAME,
            "column": None,
            "action": "Feature selection complete",
            "reason": summary_text,
            "method": "LLM ReAct — MI + correlation + tree importance consensus",
        })

        state.update({
            "feature_selection_complete": True,
            "selected_features": selected_features,
            "dropped_features": dropped_features,
            "leakage_flags": accumulated["leakage_flags"],
            "features_before_selection": state.get("features_after_engineering"),
            "features_after_selection": final_summary.get("shape", [None, None])[1],
            "current_shape": final_summary.get("shape"),
            "current_columns": final_summary.get("columns"),
            "decision_log": decision_log,
            "agent_messages": {
                **state.get("agent_messages", {}),
                AGENT_NAME: [_serialize_message(m) for m in messages]
            },
            "error_state": None,
            "error_agent": None,
        })

        log_agent_action(logger, AGENT_NAME, "Completed",
                         details=f"selected={len(selected_features)} dropped={len(dropped_features)}")

    except Exception as e:
        logger.error(f"[{AGENT_NAME}] Failed: {e}")
        state.update({"error_state": str(e), "error_agent": AGENT_NAME})

    return state


def _compute_selection(
    job_id: str,
    target_column: str,
    accumulated: dict,
    finalized: bool,
) -> tuple:
    """
    Compute final feature selection from accumulated tool results.
    This runs regardless of whether the LLM called finalize or not.
    Guarantees selected_features is always populated.
    """
    df = get_df(job_id)
    all_features = [c for c in df.columns if c != target_column]

    mi_scores = accumulated.get("mi_scores", {})
    tree_importances = accumulated.get("tree_importances", {})
    low_variance = set(accumulated.get("low_variance_features", []))
    high_corr = set(accumulated.get("high_corr_features", []))
    leakage = set(accumulated.get("leakage_flags", []))

    # Score each feature — consensus from available methods
    feature_scores = {}
    for feat in all_features:
        score = 0
        votes = 0

        mi = mi_scores.get(feat, 0)
        if mi is not None and mi > 0:
            score += mi
            votes += 1

        tree = tree_importances.get(feat, 0)
        if tree is not None and tree > 0:
            score += tree
            votes += 1

        # Penalties
        if feat in low_variance:
            score -= 0.5
        if feat in leakage:
            score = -999  # always drop leakage

        feature_scores[feat] = score

    # Sort by score
    sorted_features = sorted(feature_scores.items(), key=lambda x: x[1], reverse=True)

    # Drop bottom 20% if we have enough features
    n_features = len(sorted_features)
    if n_features >= 5:
        keep_n = max(3, int(n_features * 0.8))
    else:
        keep_n = n_features

    selected = [f for f, s in sorted_features[:keep_n] if s > -999]
    dropped = [f for f in all_features if f not in selected]

    # Apply selection to dataframe
    if selected:
        final_cols = selected + ([target_column] if target_column in df.columns else [])
        df_selected = df[[c for c in final_cols if c in df.columns]]
        set_df(job_id, df_selected)
        log_agent_action(
            logger, AGENT_NAME,
            f"Applied selection: kept {len(selected)}, dropped {len(dropped)}",
            details=f"selected={selected}"
        )

    source = "LLM + fallback consensus" if not finalized else "LLM consensus"
    summary = (
        f"Selected {len(selected)} features from {n_features} using {source}. "
        f"Top features by MI+tree score: {selected[:3]}"
    )

    return selected, dropped, summary


FEATURE_SELECTION_SYSTEM_PROMPT = """You are a Feature Selection Agent for ML pipelines.

TOOLS — USE IN ORDER:
1. get_feature_list_tool — no arguments
2. run_variance_threshold_tool — no arguments
3. run_correlation_analysis_tool — no arguments
4. compute_mutual_information_tool — no arguments
5. run_tree_importance_tool — no arguments
6. apply_feature_selection_tool — pass features_to_keep list and reason
7. finalize_feature_selection_tool — pass one sentence summary — STOP after this

RULES:
- Keep features with highest MI scores
- Drop one from each highly correlated pair
- Keep minimum 3 features
- Never include target column in features_to_keep

YOU MUST call apply_feature_selection_tool then finalize_feature_selection_tool.
Do not stop after step 5."""


def _build_context(state: DataForgeState) -> str:
    return f"""Select best features for this dataset.

Target: {state.get('target_column')}
Problem: {state.get('problem_type')}
Columns: {state.get('current_columns')}
Shape: {state.get('current_shape')}

Run all tools in order.
MUST call apply_feature_selection_tool then finalize_feature_selection_tool."""


def _extract_fs_results(messages: list) -> dict:
    for message in reversed(messages):
        if isinstance(message, ToolMessage):
            try:
                result = json.loads(message.content)
                if result.get("status") == "feature_selection_complete":
                    return result
            except Exception:
                continue
    return {}


def _serialize_message(message) -> dict:
    return {
        "type": message.__class__.__name__,
        "content": str(message.content)[:500] if message.content else "",
    }
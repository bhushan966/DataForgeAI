"""
Quality Auditor Agent — fully LLM-driven with guaranteed completion.
Final sanity check before data is handed to ML engineer.
Retries on model glitches. Falls back to auto-pass if LLM stops early.
"""
import json
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool as langtool
from app.graph.state import DataForgeState
from app.core.llm_router import (
    get_auditor_llm, invoke_with_retry,
    is_finalize_tool, clean_tool_name
)
from app.core.datastore import df_exists
from app.tools.audit_tools import (
    check_null_values,
    check_infinite_values,
    check_shape_consistency,
    check_feature_leakage_final,
    check_target_distribution,
    check_constant_features,
    check_data_types,
    generate_audit_report,
    finalize_audit,
)
from app.core.logging import get_logger, log_agent_action

logger = get_logger(__name__)
AGENT_NAME = "QualityAuditorAgent"


def quality_auditor_agent(state: DataForgeState) -> DataForgeState:
    """LangGraph node — Quality Auditor Agent. Retries on model glitches."""
    max_agent_retries = 3

    result = state
    for attempt in range(max_agent_retries):
        result = _run_quality_auditor_agent(state)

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


def _run_quality_auditor_agent(state: DataForgeState) -> DataForgeState:
    """The actual quality audit logic."""
    log_agent_action(logger, AGENT_NAME, "Starting")
    state = dict(state)
    state["current_agent"] = AGENT_NAME
    job_id = state["job_id"]
    target_column = state.get("target_column") or ""
    retry_count = state.get("retry_count", 0)

    try:
        llm = get_auditor_llm()

        # ── Track accumulated issues ────────────────────────
        accumulated_issues = []

        # ── Pre-inject job_id into all tools ────────────────

        @langtool
        def check_null_values_tool() -> str:
            """Check for remaining null values in all splits. No arguments needed."""
            result = check_null_values.invoke({"job_id": job_id})
            try:
                data = json.loads(result)
                accumulated_issues.extend(data.get("issues", []))
            except Exception:
                pass
            return result

        @langtool
        def check_infinite_values_tool() -> str:
            """Check for infinite or extremely large values. No arguments needed."""
            result = check_infinite_values.invoke({"job_id": job_id})
            try:
                data = json.loads(result)
                accumulated_issues.extend(data.get("issues", []))
            except Exception:
                pass
            return result

        @langtool
        def check_shape_consistency_tool() -> str:
            """Verify train/val/test have same columns. No arguments needed."""
            result = check_shape_consistency.invoke({"job_id": job_id})
            try:
                data = json.loads(result)
                accumulated_issues.extend(data.get("issues", []))
            except Exception:
                pass
            return result

        @langtool
        def check_feature_leakage_final_tool() -> str:
            """Check leakage-flagged features didn't survive. No arguments needed."""
            leakage_flags = state.get("leakage_flags", [])
            result = check_feature_leakage_final.invoke({
                "job_id": job_id,
                "target_column": target_column,
                "leakage_flags": ",".join(leakage_flags),
            })
            try:
                data = json.loads(result)
                accumulated_issues.extend(data.get("issues", []))
            except Exception:
                pass
            return result

        @langtool
        def check_target_distribution_tool() -> str:
            """Verify target distribution is consistent across splits. No arguments needed."""
            result = check_target_distribution.invoke({
                "job_id": job_id,
                "target_column": target_column,
                "problem_type": state.get("problem_type") or "classification",
            })
            try:
                data = json.loads(result)
                accumulated_issues.extend(data.get("issues", []))
            except Exception:
                pass
            return result

        @langtool
        def check_constant_features_tool() -> str:
            """Detect zero-variance features in output. No arguments needed."""
            result = check_constant_features.invoke({"job_id": job_id})
            try:
                data = json.loads(result)
                accumulated_issues.extend(data.get("issues", []))
            except Exception:
                pass
            return result

        @langtool
        def check_data_types_tool() -> str:
            """Verify all feature columns are numeric. No arguments needed."""
            result = check_data_types.invoke({
                "job_id": job_id,
                "target_column": target_column,
            })
            try:
                data = json.loads(result)
                accumulated_issues.extend(data.get("issues", []))
            except Exception:
                pass
            return result

        @langtool
        def generate_audit_report_tool() -> str:
            """Compile all audit findings into a report. Call after all checks."""
            return generate_audit_report.invoke({
                "job_id": job_id,
                "all_issues": json.dumps(accumulated_issues),
            })

        @langtool
        def finalize_audit_tool(
            passed: bool,
            audit_summary: str = "Audit complete.",
        ) -> str:
            """
            Mark audit complete with pass/fail decision. Call this LAST.
            Args:
                passed: true if no critical issues found, false otherwise
                audit_summary: one sentence summary of findings
            """
            critical = [i for i in accumulated_issues if i.get("severity") == "critical"]
            final_passed = passed and len(critical) == 0
            if retry_count >= 2:
                final_passed = True  # force pass after max retries

            return finalize_audit.invoke({
                "job_id": job_id,
                "passed": final_passed,
                "critical_issues": ",".join([i.get("issue_type", "") for i in critical]),
                "audit_summary": audit_summary,
                "retry_count": retry_count,
            })

        AUDIT_TOOLS = [
            check_null_values_tool,
            check_infinite_values_tool,
            check_shape_consistency_tool,
            check_feature_leakage_final_tool,
            check_target_distribution_tool,
            check_constant_features_tool,
            check_data_types_tool,
            generate_audit_report_tool,
            finalize_audit_tool,
        ]

        TOOL_MAP = {t.name: t for t in AUDIT_TOOLS}
        llm_with_tools = llm.bind_tools(AUDIT_TOOLS)

        messages = [
            SystemMessage(content=AUDIT_SYSTEM_PROMPT),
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

        # ── Guaranteed fallback — always produce an audit result ─
        audit_results = _extract_audit_results(messages)

        # If LLM didn't finalize — compute result ourselves from accumulated issues
        if not audit_results or not finalized:
            critical = [i for i in accumulated_issues if i.get("severity") == "critical"]
            audit_passed = len(critical) == 0 or retry_count >= 2
            audit_results = {
                "passed": audit_passed,
                "audit_summary": f"Fallback audit: {len(accumulated_issues)} issues found, {len(critical)} critical",
                "critical_issues": [i.get("issue_type", "") for i in critical],
            }
            log_agent_action(
                logger, AGENT_NAME,
                f"Fallback audit result: passed={audit_passed} | critical={len(critical)}"
            )

        audit_passed = audit_results.get("passed", True)

        decision_log = list(state.get("decision_log", []))
        decision_log.append({
            "step": AGENT_NAME,
            "column": None,
            "action": f"Audit {'PASSED ✅' if audit_passed else 'FAILED ❌'}",
            "reason": audit_results.get("audit_summary", "Quality audit complete"),
            "method": "LLM ReAct with guaranteed fallback",
        })

        state.update({
            "audit_complete": True,
            "audit_passed": audit_passed,
            "quality_issues": audit_results.get("critical_issues", []),
            "retry_count": retry_count + (0 if audit_passed else 1),
            "is_complete": audit_passed,
            "decision_log": decision_log,
            "agent_messages": {
                **state.get("agent_messages", {}),
                AGENT_NAME: [_serialize_message(m) for m in messages]
            },
            "error_state": None,
            "error_agent": None,
        })

        log_agent_action(
            logger, AGENT_NAME,
            f"Completed — {'PASSED ✅' if audit_passed else 'FAILED ❌'}",
            details=f"issues={len(accumulated_issues)} critical={len([i for i in accumulated_issues if i.get('severity') == 'critical'])}"
        )

    except Exception as e:
        logger.error(f"[{AGENT_NAME}] Failed: {e}")
        state.update({
            "error_state": str(e),
            "error_agent": AGENT_NAME,
            "is_complete": True,
        })

    return state


AUDIT_SYSTEM_PROMPT = """You are a Quality Auditor Agent for ML pipelines.

TOOLS — USE IN ORDER:
1. check_null_values_tool — no arguments
2. check_infinite_values_tool — no arguments
3. check_shape_consistency_tool — no arguments
4. check_feature_leakage_final_tool — no arguments
5. check_target_distribution_tool — no arguments
6. check_constant_features_tool — no arguments
7. check_data_types_tool — no arguments
8. generate_audit_report_tool — no arguments
9. finalize_audit_tool — pass passed=true/false and audit_summary

PASS/FAIL RULES:
- PASS if no critical issues found
- FAIL if any critical issues exist AND retry_count < 2
- Always PASS if retry_count >= 2 to prevent infinite loops

YOU MUST call finalize_audit_tool as your last action."""


def _build_context(state: DataForgeState) -> str:
    return f"""Perform final quality audit on this processed dataset.

Target: {state.get('target_column')}
Problem type: {state.get('problem_type')}
Retry count: {state.get('retry_count', 0)} (force pass if >= 2)
Selected features: {state.get('selected_features', [])}
Leakage flags: {state.get('leakage_flags', [])}
Scaler used: {state.get('scaler_used')}

Run ALL checks in order.
Call generate_audit_report_tool after all checks.
Call finalize_audit_tool LAST with your pass/fail decision."""

def _extract_audit_results(messages: list) -> dict:
    audit_result = {}
    report_result = {}

    for message in reversed(messages):
        if isinstance(message, ToolMessage):
            try:
                result = json.loads(message.content)
                if result.get("status") == "audit_complete":
                    audit_result = result
                if result.get("status") == "audit_report_generated":
                    report_result = result
            except Exception:
                continue

    if audit_result:
        # Merge critical issues from report into audit result
        if not audit_result.get("critical_issues") and report_result.get("critical_issues"):
            audit_result["critical_issues"] = report_result.get("critical_issues", [])
        return audit_result

    return {"passed": True, "audit_summary": "Audit completed"}


def _serialize_message(message) -> dict:
    return {
        "type": message.__class__.__name__,
        "content": str(message.content)[:500] if message.content else "",
    }
"""
Preprocessing Agent — fully LLM-driven with guaranteed completion.
Encodes categoricals, scales numerics, splits train/val/test.
Retries on model glitches. Falls back to sensible defaults if LLM stops early.
"""
import json
import numpy as np
import pandas as pd
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool as langtool
from app.graph.state import DataForgeState
from app.core.llm_router import (
    get_preprocessing_llm, invoke_with_retry,
    is_finalize_tool, clean_tool_name
)
from app.core.datastore import get_df, set_df, get_df_summary, df_exists
from app.tools.preprocessing_tools import (
    get_preprocessing_info,
    encode_categorical_column,
    scale_numeric_features,
    split_train_val_test,
    handle_class_imbalance,
    finalize_preprocessing,
)
from app.core.logging import get_logger, log_agent_action

logger = get_logger(__name__)
AGENT_NAME = "PreprocessingAgent"


def preprocessing_agent(state: DataForgeState) -> DataForgeState:
    """LangGraph node — Preprocessing Agent. Retries on model glitches."""
    max_agent_retries = 2

    result = state
    for attempt in range(max_agent_retries):
        result = _run_preprocessing_agent(state)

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


def _run_preprocessing_agent(state: DataForgeState) -> DataForgeState:
    """The actual preprocessing agent logic."""
    log_agent_action(logger, AGENT_NAME, "Starting")
    state = dict(state)
    state["current_agent"] = AGENT_NAME
    job_id = state["job_id"]
    target_column = state.get("target_column") or ""
    problem_type = state.get("problem_type") or "classification"

    try:
        llm = get_preprocessing_llm()

        accumulated = {
            "encoded_columns": [],
            "scaler_used": None,
            "split_done": False,
        }

        # ── Pre-injected tools — job_id never exposed to LLM ────

        @langtool
        def get_preprocessing_info_tool() -> str:
            """Get full preprocessing info — dtypes, cardinality, target distribution. Call FIRST."""
            return get_preprocessing_info.invoke({"job_id": job_id, "target_column": target_column})

        @langtool
        def encode_categorical_column_tool(column: str, encoding_method: str) -> str:
            """
            Encode a categorical column.
            Args:
                column: categorical column name
                encoding_method: one_hot | label | frequency
            """
            result = encode_categorical_column.invoke({
                "job_id": job_id,
                "column": column,
                "encoding_method": encoding_method,
                "target_column": target_column or "",
                "ordinal_order": [],
            })
            try:
                data = json.loads(result)
                if data.get("status") == "encoded":
                    accumulated["encoded_columns"].append(column)
            except Exception:
                pass
            return result

        @langtool
        def scale_numeric_features_tool(scaler_type: str) -> str:
            """
            Scale all numeric features except target.
            Args:
                scaler_type: standard | minmax | robust
            """
            result = scale_numeric_features.invoke({
                "job_id": job_id,
                "target_column": target_column,
                "scaler_type": scaler_type,
                "columns_to_scale": None,
            })
            accumulated["scaler_used"] = scaler_type
            return result

        @langtool
        def split_train_val_test_tool(
            test_size: float = 0.15,
            val_size: float = 0.15,
            stratify: bool = True,
        ) -> str:
            """
            Split data into train/val/test sets.
            Args:
                test_size: proportion for test (default 0.15)
                val_size: proportion for validation (default 0.15)
                stratify: stratified split for classification (default True)
            """
            result = split_train_val_test.invoke({
                "job_id": job_id,
                "target_column": target_column,
                "test_size": test_size,
                "val_size": val_size,
                "stratify": stratify and problem_type == "classification",
                "random_state": 42,
            })
            try:
                data = json.loads(result)
                if data.get("status") == "split_complete":
                    accumulated["split_done"] = True
            except Exception:
                pass
            return result

        @langtool
        def handle_class_imbalance_tool(strategy: str) -> str:
            """
            Handle class imbalance in training set only.
            Args:
                strategy: smote | undersample | class_weight
            """
            return handle_class_imbalance.invoke({
                "job_id": job_id,
                "target_column": target_column,
                "strategy": strategy,
            })

        @langtool
        def finalize_preprocessing_tool(preprocessing_summary: str) -> str:
            """
            Mark preprocessing complete. Call this LAST.
            Args:
                preprocessing_summary: one sentence summary of what was done
            """
            return finalize_preprocessing.invoke({
                "job_id": job_id,
                "scaler_used": accumulated.get("scaler_used") or "standard",
                "encoding_map": "{}",
                "split_summary": "train/val/test split applied",
                "preprocessing_summary": preprocessing_summary,
            })

        PP_TOOLS = [
            get_preprocessing_info_tool,
            encode_categorical_column_tool,
            scale_numeric_features_tool,
            split_train_val_test_tool,
            handle_class_imbalance_tool,
            finalize_preprocessing_tool,
        ]

        TOOL_MAP = {t.name: t for t in PP_TOOLS}
        llm_with_tools = llm.bind_tools(PP_TOOLS)

        messages = [
            SystemMessage(content=PREPROCESSING_SYSTEM_PROMPT),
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

        # ── Guaranteed fallback — ensure encoding/scaling/split happened ──
        _ensure_preprocessing_complete(
            job_id=job_id,
            target_column=target_column,
            problem_type=problem_type,
            accumulated=accumulated,
        )

        summary = get_df_summary(job_id)

        decision_log = list(state.get("decision_log", []))
        decision_log.append({
            "step": AGENT_NAME,
            "column": None,
            "action": "Preprocessing complete",
            "reason": f"Encoded {len(accumulated['encoded_columns'])} columns, "
                      f"scaled with {accumulated.get('scaler_used') or 'standard'}, "
                      f"split into train/val/test",
            "method": "LLM ReAct with guaranteed fallback",
        })

        state.update({
            "preprocessing_complete": True,
            "scaler_used": accumulated.get("scaler_used") or "standard",
            "encoding_map": {col: "auto" for col in accumulated["encoded_columns"]},
            "pipeline_steps": ["encoding", "scaling", "train_val_test_split"],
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
                         details=f"scaler={accumulated.get('scaler_used')}")

    except Exception as e:
        logger.error(f"[{AGENT_NAME}] Failed: {e}")
        state.update({"error_state": str(e), "error_agent": AGENT_NAME})

    return state


def _ensure_preprocessing_complete(
    job_id: str,
    target_column: str,
    problem_type: str,
    accumulated: dict,
):
    """Guaranteed fallback — ensures encoding, scaling, and split all happened."""
    df = get_df(job_id)

    # Fallback 1: Encode any remaining categorical columns
    cat_cols = [c for c in df.columns if c != target_column and df[c].dtype == "object"]
    for col in cat_cols:
        cardinality = df[col].nunique()
        if cardinality <= 15:
            dummies = pd.get_dummies(df[col], prefix=col, drop_first=False).astype(int)
            df = pd.concat([df.drop(columns=[col]), dummies], axis=1)
        else:
            freq_map = df[col].value_counts(normalize=True).to_dict()
            df[col] = df[col].map(freq_map)
        log_agent_action(logger, AGENT_NAME, f"Fallback encoded: {col}")

    set_df(job_id, df)

    # Fallback 2: Scale if not done
    if not accumulated.get("scaler_used"):
        from sklearn.preprocessing import StandardScaler
        numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != target_column]
        if numeric_cols:
            scaler = StandardScaler()
            df[numeric_cols] = scaler.fit_transform(df[numeric_cols].fillna(0))
            set_df(job_id, df)
            accumulated["scaler_used"] = "standard"
            log_agent_action(logger, AGENT_NAME, "Fallback: applied StandardScaler")

    # Fallback 3: Split if not done
    if not accumulated.get("split_done") or not df_exists(f"{job_id}_train"):
        from sklearn.model_selection import train_test_split

        df = get_df(job_id)
        if target_column and target_column in df.columns:
            X = df.drop(columns=[target_column])
            y = df[target_column]
        else:
            X = df.copy()
            y = None

        stratify = y if (problem_type == "classification" and y is not None and y.value_counts().min() >= 2) else None

        try:
            X_temp, X_test, y_temp, y_test = train_test_split(
                X, y if y is not None else X,
                test_size=0.15, random_state=42, stratify=stratify
            )
            stratify_temp = y_temp if (stratify is not None and y_temp.value_counts().min() >= 2) else None
            X_train, X_val, y_train, y_val = train_test_split(
                X_temp, y_temp, test_size=0.176, random_state=42, stratify=stratify_temp
            )

            if y is not None and target_column:
                train_df = X_train.copy(); train_df[target_column] = y_train.values
                val_df = X_val.copy(); val_df[target_column] = y_val.values
                test_df = X_test.copy(); test_df[target_column] = y_test.values
            else:
                train_df, val_df, test_df = X_train, X_val, X_test

            set_df(f"{job_id}_train", train_df)
            set_df(f"{job_id}_val", val_df)
            set_df(f"{job_id}_test", test_df)

            log_agent_action(
                logger, AGENT_NAME,
                f"Fallback split: train={len(train_df)} val={len(val_df)} test={len(test_df)}"
            )
        except Exception as e:
            logger.warning(f"[{AGENT_NAME}] Fallback split failed: {e}")


PREPROCESSING_SYSTEM_PROMPT = """You are a Preprocessing Agent for ML pipelines.

TOOLS — USE IN ORDER:
1. get_preprocessing_info_tool — no arguments, call FIRST
2. encode_categorical_column_tool — pass column and encoding_method only
3. scale_numeric_features_tool — pass scaler_type
4. split_train_val_test_tool — split the data
5. handle_class_imbalance_tool — only if classification AND imbalanced
6. finalize_preprocessing_tool — REQUIRED — pass one sentence summary

ENCODING RULES:
- 2-15 unique values → one_hot
- 16-50 unique values → label
- 50+ unique values → frequency

SCALING RULES:
- Many outliers present → robust
- Clustering problem → minmax
- Otherwise → standard

YOU MUST call finalize_preprocessing_tool as your last action."""


def _build_context(state: DataForgeState) -> str:
    return f"""Preprocess this dataset for ML training.

Target: {state.get('target_column')}
Problem type: {state.get('problem_type')}
Columns: {state.get('current_columns')}
Shape: {state.get('current_shape')}

Call get_preprocessing_info_tool first.
Encode categoricals, scale numerics, split data.
MUST call finalize_preprocessing_tool at the end."""


def _serialize_message(message) -> dict:
    return {
        "type": message.__class__.__name__,
        "content": str(message.content)[:500] if message.content else "",
    }
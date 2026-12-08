import time
import re
from langchain_groq import ChatGroq
from langchain_core.language_models import BaseChatModel
from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)

# Available models on this Groq account
GPT_OSS_120B = "openai/gpt-oss-120b"          # strongest — schema, FE, output
GPT_OSS_20B = "openai/gpt-oss-20b"            # strong + fast — cleaning, selection
LLAMA_70B = "llama-3.3-70b-versatile"         # reliable — auditor
QWEN_32B = "qwen/qwen3-32b"                   # good tool use — backup
LLAMA_8B = "llama-3.1-8b-instant"             # fast — only for simple tasks

# DEV_MODE — flip to False for production
# In dev, use GPT_OSS_20B for all agents (balance of speed + capability)
DEV_MODE = True


def _get_model(prod_model: str) -> str:
    if DEV_MODE:
        return GPT_OSS_20B
    return prod_model


def get_groq_llm(model: str = GPT_OSS_20B) -> BaseChatModel:
    if not settings.GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY not set in .env")
    logger.info(f"[LLMRouter] Groq | model={model} | dev_mode={DEV_MODE}")
    return ChatGroq(
        model=model,
        temperature=0.0,
        api_key=settings.GROQ_API_KEY,
    )


def invoke_with_retry(llm, messages, max_retries: int = 5):
    """
    Invoke LLM with automatic retry on rate limits (both TPM and TPD).
    """
    for attempt in range(max_retries):
        try:
            return llm.invoke(messages)
        except Exception as e:
            error_msg = str(e)

            if "rate_limit_exceeded" in error_msg:
                # Extract wait time
                wait_seconds = 15  # default
                try:
                    match = re.search(r"try again in (\d+)m(\d+\.?\d*)s", error_msg)
                    if match:
                        wait_seconds = int(match.group(1)) * 60 + float(match.group(2)) + 2
                    else:
                        match = re.search(r"try again in (\d+\.?\d*)s", error_msg)
                        if match:
                            wait_seconds = float(match.group(1)) + 2
                except Exception:
                    pass

                limit_type = "TPD" if "per day" in error_msg else "TPM"

                # TPD — long wait, not worth retrying in a loop
                if "per day" in error_msg:
                    logger.warning(
                        f"[LLMRouter] {limit_type} daily limit hit — "
                        f"wait {wait_seconds:.0f}s ({wait_seconds/60:.1f} min) "
                        f"then retry (attempt {attempt + 1}/{max_retries})"
                    )
                    # For TPD only wait once then raise — user should wait and re-run
                    raise Exception(
                        f"Daily token limit (TPD) hit. "
                        f"Please wait {wait_seconds/60:.1f} minutes then run again. "
                        f"Error: {error_msg}"
                    )

                # TPM — short wait, auto-retry
                logger.warning(
                    f"[LLMRouter] TPM rate limit — waiting {wait_seconds:.1f}s "
                    f"(attempt {attempt + 1}/{max_retries})"
                )
                time.sleep(wait_seconds)
                continue

            else:
                raise e

    raise Exception(f"Max retries ({max_retries}) exceeded on rate limit")


# ── Per-agent getters ──────────────────────────────────────
# Production: each agent uses the best model for its task
# Dev: all agents use GPT_OSS_20B

def get_schema_llm() -> BaseChatModel:
    # Use llama for schema to save gpt-oss quota
    return get_groq_llm(LLAMA_70B if DEV_MODE else GPT_OSS_120B)

def get_join_llm() -> BaseChatModel:
    # Needs to reason about table relationships
    return get_groq_llm(_get_model(GPT_OSS_120B))

def get_cleaning_llm() -> BaseChatModel:
    # Column-by-column decisions — 20b is enough
    return get_groq_llm(GPT_OSS_20B if DEV_MODE else GPT_OSS_20B)

def get_feature_engineering_llm() -> BaseChatModel:
    # Creative feature reasoning — needs strong model
    return get_groq_llm(LLAMA_70B if DEV_MODE else GPT_OSS_120B)

def get_feature_selection_llm() -> BaseChatModel:
    # Interprets sklearn results — 20b is enough
    return get_groq_llm(LLAMA_70B if DEV_MODE else GPT_OSS_20B)

def get_preprocessing_llm() -> BaseChatModel:
    # Encoding + scaling decisions — 20b is enough
    return get_groq_llm(LLAMA_70B if DEV_MODE else GPT_OSS_20B)

def get_output_llm() -> BaseChatModel:
    # Generates full Python scripts — needs strongest
    return get_groq_llm(LLAMA_70B if DEV_MODE else GPT_OSS_20B)

def get_auditor_llm() -> BaseChatModel:
    # Validation checks — 70b is reliable and fast
    return get_groq_llm(LLAMA_70B if DEV_MODE else LLAMA_70B)


# ── Finalize tool detection ────────────────────────────────

FINALIZE_TOOL_NAMES = {
    "finalize_schema_tool",
    "finalize_schema",
    "finalize_cleaning",
    "finalize_cleaning_tool",
    "finalize_feature_engineering",
    "finalize_feature_engineering_tool",
    "finalize_feature_selection",
    "finalize_feature_selection_tool",
    "finalize_preprocessing",
    "finalize_preprocessing_tool",
    "finalize_outputs",
    "finalize_outputs_tool",
    "finalize_audit",
    "finalize_audit_tool",
    "finalize_join",
    "finalize_join_tool",
}


def is_finalize_tool(tool_name: str) -> bool:
    """Returns True if this tool marks the agent as complete — exit loop immediately."""
    return tool_name in FINALIZE_TOOL_NAMES

def clean_tool_name(tool_name: str) -> str:
    """
    Strip model-specific artifacts from tool names.
    Some models append tokens like <|channel|>commentary to tool names.
    """
    # Strip anything after <| or | characters
    for separator in ["<|", "|>"]:
        if separator in tool_name:
            tool_name = tool_name.split(separator)[0]
    return tool_name.strip()

def is_garbage_response(error_msg: str) -> bool:
    """Detect if the error is from garbled/corrupted model output."""
    garbage_indicators = [
        "Failed to parse tool call arguments",
        "tool_use_failed",
        "Failed to call a function",
    ]
    return any(indicator in error_msg for indicator in garbage_indicators)
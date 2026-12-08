"""
DataForge AI — LangGraph Agent Graph.
Wires all 8 agents with conditional routing,
human-in-loop checkpoints, and self-healing retry loop.
"""
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from app.graph.state import DataForgeState
from app.graph.checkpoints import human_checkpoint_1, human_checkpoint_2
from app.agents.schema_agent import schema_agent
from app.agents.join_agent import join_agent
from app.agents.cleaning_agent import cleaning_agent
from app.agents.feature_engineering_agent import feature_engineering_agent
from app.agents.feature_selection_agent import feature_selection_agent
from app.agents.preprocessing_agent import preprocessing_agent
from app.agents.output_agent import output_agent
from app.agents.quality_auditor_agent import quality_auditor_agent
from app.core.logging import get_logger

logger = get_logger(__name__)


# ── Routing functions ──────────────────────────────────────

def route_after_schema(state: DataForgeState) -> str:
    """After schema — go to join if multi-file, else human checkpoint or cleaning."""
    if state.get("error_state"):
        logger.error(f"[Graph] Schema agent failed — ending: {state['error_state']}")
        return END

    if state.get("has_multiple_files") and not state.get("join_complete"):
        return "join_agent"

    if state.get("human_in_loop"):
        return "human_checkpoint_1"

    return "cleaning_agent"


def route_after_join(state: DataForgeState) -> str:
    """After join — go to human checkpoint or cleaning."""
    if state.get("error_state"):
        return END

    if state.get("human_in_loop"):
        return "human_checkpoint_1"

    return "cleaning_agent"


def route_after_feature_selection(state: DataForgeState) -> str:
    """After feature selection — human checkpoint or preprocessing."""
    if state.get("error_state"):
        return END

    if state.get("human_in_loop"):
        return "human_checkpoint_2"

    return "preprocessing_agent"


def route_after_audit(state: DataForgeState) -> str:
    """After audit — complete or retry cleaning."""
    if state.get("audit_passed"):
        return END

    retry_count = state.get("retry_count", 0)
    if retry_count >= 2:
        logger.warning("[Graph] Max retries reached — forcing completion")
        return END

    logger.info(f"[Graph] Audit failed — retrying pipeline (retry {retry_count})")
    return "cleaning_agent"


def route_on_error(state: DataForgeState) -> str:
    """Generic error handler — go to end."""
    if state.get("error_state"):
        return END
    return END


# ── Graph builder ──────────────────────────────────────────

def build_graph() -> StateGraph:
    """Build and compile the full DataForge AI agent graph."""

    graph = StateGraph(DataForgeState)

    # ── Register all nodes ─────────────────────────────────
    graph.add_node("schema_agent", schema_agent)
    graph.add_node("join_agent", join_agent)
    graph.add_node("human_checkpoint_1", human_checkpoint_1)
    graph.add_node("cleaning_agent", cleaning_agent)
    graph.add_node("feature_engineering_agent", feature_engineering_agent)
    graph.add_node("feature_selection_agent", feature_selection_agent)
    graph.add_node("human_checkpoint_2", human_checkpoint_2)
    graph.add_node("preprocessing_agent", preprocessing_agent)
    graph.add_node("output_agent", output_agent)
    graph.add_node("quality_auditor_agent", quality_auditor_agent)

    # ── Entry point ────────────────────────────────────────
    graph.set_entry_point("schema_agent")

    # ── Edges ──────────────────────────────────────────────

    # Schema → join | human_checkpoint_1 | cleaning
    graph.add_conditional_edges(
        "schema_agent",
        route_after_schema,
        {
            "join_agent": "join_agent",
            "human_checkpoint_1": "human_checkpoint_1",
            "cleaning_agent": "cleaning_agent",
            END: END,
        }
    )

    # Join → human_checkpoint_1 | cleaning
    graph.add_conditional_edges(
        "join_agent",
        route_after_join,
        {
            "human_checkpoint_1": "human_checkpoint_1",
            "cleaning_agent": "cleaning_agent",
            END: END,
        }
    )

    # Human checkpoint 1 → cleaning (always)
    graph.add_edge("human_checkpoint_1", "cleaning_agent")

    # Cleaning → feature engineering (always)
    graph.add_edge("cleaning_agent", "feature_engineering_agent")

    # Feature engineering → feature selection (always)
    graph.add_edge("feature_engineering_agent", "feature_selection_agent")

    # Feature selection → human_checkpoint_2 | preprocessing
    graph.add_conditional_edges(
        "feature_selection_agent",
        route_after_feature_selection,
        {
            "human_checkpoint_2": "human_checkpoint_2",
            "preprocessing_agent": "preprocessing_agent",
            END: END,
        }
    )

    # Human checkpoint 2 → preprocessing (always)
    graph.add_edge("human_checkpoint_2", "preprocessing_agent")

    # Preprocessing → output (always)
    graph.add_edge("preprocessing_agent", "output_agent")

    # Output → quality auditor (always)
    graph.add_edge("output_agent", "quality_auditor_agent")

    # Quality auditor → END or retry loop back to cleaning
    graph.add_conditional_edges(
        "quality_auditor_agent",
        route_after_audit,
        {
            "cleaning_agent": "cleaning_agent",
            END: END,
        }
    )

    # ── Compile with memory checkpointer ──────────────────
    memory = MemorySaver()
    compiled = graph.compile(
        checkpointer=memory,
        interrupt_before=[
            "human_checkpoint_1",
            "human_checkpoint_2",
        ]
    )

    logger.info("[Graph] DataForge AI graph compiled successfully")
    return compiled


# ── Singleton — built once on startup ─────────────────────
dataforge_graph = build_graph()
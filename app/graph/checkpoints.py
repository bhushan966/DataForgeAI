"""
Human-in-loop checkpoint handlers.
Graph pauses here and waits for user input before continuing.
"""
from app.graph.state import DataForgeState
from app.core.logging import get_logger

logger = get_logger(__name__)


def human_checkpoint_1(state: DataForgeState) -> DataForgeState:
    """
    Checkpoint 1 — After Schema Agent.
    User confirms or overrides:
    - target column
    - problem type

    Graph is interrupted BEFORE this node via interrupt_before.
    When resumed, human_decisions contains user responses.
    """
    decisions = state.get("human_decisions", {})

    confirmed_target = decisions.get(
        "target_column",
        state.get("detected_target_column")
    )
    confirmed_problem_type = decisions.get(
        "problem_type",
        state.get("detected_problem_type")
    )

    decision_log = list(state.get("decision_log", []))
    decision_log.append({
        "step": "HumanCheckpoint1",
        "column": confirmed_target,
        "action": f"User confirmed target='{confirmed_target}' problem_type='{confirmed_problem_type}'",
        "reason": "Human-in-loop checkpoint 1",
    })

    logger.info(f"[Checkpoint1] target={confirmed_target} | type={confirmed_problem_type}")

    state.update({
        "target_column": confirmed_target,
        "problem_type": confirmed_problem_type,
        "awaiting_human_input": False,
        "human_checkpoint": None,
        "decision_log": decision_log,
    })

    return state


def human_checkpoint_2(state: DataForgeState) -> DataForgeState:
    """
    Checkpoint 2 — After Feature Selection Agent.
    User confirms or overrides:
    - selected features list
    - features to explicitly remove

    Graph is interrupted BEFORE this node via interrupt_before.
    """
    decisions = state.get("human_decisions", {})

    user_features = decisions.get("selected_features")
    features_to_remove = decisions.get("remove_features", [])

    final_features = user_features if user_features else state.get("selected_features", [])
    final_features = [f for f in final_features if f not in features_to_remove]

    decision_log = list(state.get("decision_log", []))
    decision_log.append({
        "step": "HumanCheckpoint2",
        "column": None,
        "action": f"User confirmed {len(final_features)} features",
        "reason": f"Removed {len(features_to_remove)} features by user request",
    })

    logger.info(f"[Checkpoint2] confirmed {len(final_features)} features | removed {len(features_to_remove)}")

    state.update({
        "selected_features": final_features,
        "awaiting_human_input": False,
        "human_checkpoint": None,
        "decision_log": decision_log,
    })

    return state
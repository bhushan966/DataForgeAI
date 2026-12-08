import logging
import sys
from typing import Any


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)

    if not logger.handlers:
        logger.setLevel(logging.DEBUG)
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(logging.DEBUG)
        formatter = logging.Formatter(
            "[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


def log_agent_action(
    logger: logging.Logger,
    agent_name: str,
    action: str,
    column: str = None,
    reason: str = None,
    details: Any = None
):
    msg = f"[{agent_name}]"
    if column:
        msg += f" col={column}"
    msg += f" | {action}"
    if reason:
        msg += f" | reason: {reason}"
    if details:
        msg += f" | details: {details}"
    logger.info(msg)
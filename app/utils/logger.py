"""Logging configuration for RAG Forge."""

import logging
import sys


def setup_logger(name: str = "rag_forge", level: int = logging.INFO) -> logging.Logger:
    """Set up and configure a structured logger.

    Args:
        name: Logger name.
        level: Logging level.

    Returns:
        Configured Logger instance.
    """
    custom_logger = logging.getLogger(name)
    if not custom_logger.handlers:
        custom_logger.setLevel(level)
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(level)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s:%(funcName)s:%(lineno)d - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        custom_logger.addHandler(handler)
        custom_logger.propagate = False
    return custom_logger


logger = setup_logger()
get_logger = setup_logger


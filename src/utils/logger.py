"""
logger.py

Central logging utility for the voice triage system.

Responsibilities:
- Provide consistent logging across modules
- Support console and file logging
- Format logs with timestamps and levels
"""

import logging
import os
from datetime import datetime


class LoggerFactory:
    """
    Factory for creating configured loggers.
    """

    @staticmethod
    def create_logger(
        name: str,
        log_dir: str = "logs",
        level: int = logging.INFO
    ):
        """
        Create a logger with file + console handlers.

        Args:
            name: module name
            log_dir: directory where logs will be stored
            level: logging level

        Returns:
            configured logger
        """

        os.makedirs(log_dir, exist_ok=True)

        logger = logging.getLogger(name)
        logger.setLevel(level)

        if logger.handlers:
            return logger

        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            "%Y-%m-%d %H:%M:%S"
        )

        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        # File handler
        timestamp = datetime.now().strftime("%Y%m%d")
        log_file = os.path.join(log_dir, f"{timestamp}.log")

        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        return logger


def get_logger(module_name: str):
    """
    Convenience function for modules.

    Example:
        logger = get_logger(__name__)
    """

    return LoggerFactory.create_logger(module_name)
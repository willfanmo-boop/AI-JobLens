"""Fixtures shared across test packages."""
import io
import logging

import pytest

from core.logging_config import NOISY_LOGGERS, UVICORN_LOGGERS, configure_logging


@pytest.fixture
def log_output():
    """Configure logging onto an in-memory stream; restore every logger it touches."""
    names = ["", *UVICORN_LOGGERS, *NOISY_LOGGERS]
    saved = {
        n: (logging.getLogger(n).handlers[:], logging.getLogger(n).level, logging.getLogger(n).propagate)
        for n in names
    }
    stream = io.StringIO()
    configure_logging(stream=stream)
    yield stream
    for n, (handlers, level, propagate) in saved.items():
        logger = logging.getLogger(n)
        logger.handlers[:] = handlers
        logger.setLevel(level)
        logger.propagate = propagate

import logging
from .logging_config import setup_logging

def setup_uvicorn_logger() -> None:

    setup_logging(logger_name="flower_server")
    app_logger = logging.getLogger("flower_server")

    uvicorn_logger = logging.getLogger("uvicorn")
    uvicorn_logger.handlers[:] = app_logger.handlers
    uvicorn_logger.setLevel(logging.INFO)
    uvicorn_logger.propagate = True

    for name in ("uvicorn.error", "uvicorn.access"):
        logger = logging.getLogger(name)
        logger.handlers.clear()
        logger.setLevel(logging.NOTSET)
        logger.propagate = True

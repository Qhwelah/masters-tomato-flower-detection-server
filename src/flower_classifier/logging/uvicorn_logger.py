import logging
from .logging_config import setup_logging
from flower_classifier.config_IO import LOG_FILE_ROOT

def setup_uvicorn_logger() -> None:

    log_file = str(LOG_FILE_ROOT / "detector_server.log")
    setup_logging(log_file=log_file, logger_name="flower_server")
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

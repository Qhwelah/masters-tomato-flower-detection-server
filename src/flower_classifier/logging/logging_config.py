import logging
import sys
from pathlib import Path
from flower_classifier.config_IO import LOG_FILE_ROOT
from flower_classifier.run_directories import create_run_directory

_yolo_file_handler: logging.FileHandler | None = None

def setup_logging(
    log_file: str | None = None, *, logger_name: str
) -> None:
    global _yolo_file_handler

    # Define a default log name if not specified by caller.
    if not log_file:
        log_file = str(create_run_directory(LOG_FILE_ROOT / logger_name) / "run.log")

    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(filename)s:%(lineno)d - %(levelname)s - %(message)s'
    )

    # Main app logger
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    if logger_name in ("flower_training", "flower_server"):
        from ultralytics.utils import LOGGER as yolo_logger

        # Ultralytics uses one process-wide logger. Route it to the active model workflow.
        if _yolo_file_handler is not None:
            yolo_logger.removeHandler(_yolo_file_handler)

    # Detach the previous run's handlers for this workflow.
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()

    file_handler = logging.FileHandler(log_file, mode='w', encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    # Route shared helpers to the most recently configured workflow.
    shared_logger = logging.getLogger("flower_shared")
    shared_logger.setLevel(logger.level)
    shared_logger.propagate = False
    shared_logger.handlers[:] = logger.handlers

    if logger_name in ("flower_training", "flower_server"):
        yolo_logger.addHandler(file_handler)
        _yolo_file_handler = file_handler

    logger.info("Writing log to: '%s'", log_file)

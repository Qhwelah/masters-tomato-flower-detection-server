import gc
import logging
from pathlib import Path

import flower_classifier.state as state
from flower_classifier.config_IO import MODELS_DIRECTORY

logger = logging.getLogger(f"flower_server.{__name__}")


def list_model_versions() -> list[str]:
    """Return local checkpoint filenames accepted by the model loader."""
    return sorted(
        checkpoint.name
        for checkpoint in MODELS_DIRECTORY.glob("*.pt")
        if checkpoint.is_file()
    )


def get_active_model():
    active_model = state.active_model
    logger.info("Retrieved active YOLO model: %s", active_model)
    return active_model


def load_model(which_model: str) -> str | None:
    """Load a local checkpoint by filename, stem, or training run name."""
    if which_model in {"", ".", ".."} or Path(which_model).name != which_model:
        logger.info("Rejected invalid YOLO model name %r", which_model)
        return None

    filename = which_model
    if not filename.endswith(".pt"):
        filename += ".pt" if filename.endswith("_best") else "_best.pt"

    with state.model_lock:
        checkpoint = MODELS_DIRECTORY / filename
        if not checkpoint.is_file():
            logger.info("YOLO checkpoint not found: %s", filename)
            return None

        logger.info("Loading YOLO checkpoint %s", filename)
        from ultralytics import YOLO

        state.active_model = None
        state.loaded_model = None
        gc.collect()

        state.loaded_model = YOLO(str(checkpoint))
        state.active_model = checkpoint.name
        logger.info("Loaded YOLO checkpoint %s", checkpoint.name)
        return checkpoint.name

import gc
from pathlib import Path
from threading import Lock

import flower_classifier.state as state
from flower_classifier.config_IO import MODELS_DIRECTORY

_load_lock = Lock()


def get_active_model():
    return state.active_model


def load_model(which_model: str) -> str | None:
    """Load a local checkpoint by filename, stem, or training run name."""
    if which_model in {"", ".", ".."} or Path(which_model).name != which_model:
        return None

    filename = which_model
    if not filename.endswith(".pt"):
        filename += ".pt" if filename.endswith("_best") else "_best.pt"

    with _load_lock:
        checkpoint = MODELS_DIRECTORY / filename
        if not checkpoint.is_file():
            return None

        from ultralytics import YOLO

        state.active_model = None
        state.loaded_model = None
        gc.collect()

        state.loaded_model = YOLO(str(checkpoint))
        state.active_model = checkpoint.name
        return checkpoint.name

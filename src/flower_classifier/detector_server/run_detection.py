from dataclasses import dataclass
from time import perf_counter
from typing import Any

from PIL.Image import Image

import flower_classifier.state as state


class NoModelLoadedError(RuntimeError):
    pass


@dataclass(frozen=True)
class DetectionResult:
    boxes: list[dict[str, Any]]
    inference_latency_ms: float
    classification_latency_ms: float
    active_model: str | None


def run_detection_on_image(target_image: Image) -> DetectionResult:
    """Predict on a decoded image and measure inference and total prediction time."""
    with state.model_lock:
        model = state.loaded_model
        if model is None:
            raise NoModelLoadedError("Load a YOLO model before classifying an image.")

        start_time = perf_counter()
        result = model.predict(target_image, verbose=False)[0]
        boxes = result.summary() if result.boxes is not None else []
        classification_latency_ms = (perf_counter() - start_time) * 1000

        return DetectionResult(
            boxes=boxes,
            inference_latency_ms=result.speed["inference"],
            classification_latency_ms=classification_latency_ms,
            active_model=state.active_model,
        )

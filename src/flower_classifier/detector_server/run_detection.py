import logging
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from PIL.Image import Image

import flower_classifier.state as state

logger = logging.getLogger(__name__)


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
            logger.debug("Skipping image classification because no YOLO model is loaded")
            raise NoModelLoadedError("Load a YOLO model before classifying an image.")

        logger.debug(
            "Classifying %d x %d image with YOLO model %s",
            target_image.width,
            target_image.height,
            state.active_model,
        )
        start_time = perf_counter()
        result = model.predict(target_image, verbose=False)[0]
        boxes = result.summary() if result.boxes is not None else []
        classification_latency_ms = (perf_counter() - start_time) * 1000
        inference_latency_ms = result.speed["inference"]
        logger.debug(
            "YOLO model %s returned %d boxes in %.3f ms (inference %.3f ms)",
            state.active_model,
            len(boxes),
            classification_latency_ms,
            inference_latency_ms,
        )

        return DetectionResult(
            boxes=boxes,
            inference_latency_ms=inference_latency_ms,
            classification_latency_ms=classification_latency_ms,
            active_model=state.active_model,
        )

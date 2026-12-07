import logging
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from PIL.Image import Image

from flower_classifier.evaluation_parameters import EvaluationParameters
import flower_classifier.state as state

logger = logging.getLogger(f"flower_server.{__name__}")


class NoModelLoadedError(RuntimeError):
    pass


class UnsupportedModelTaskError(RuntimeError):
    pass


@dataclass(frozen=True)
class DetectionResult:
    boxes: list[dict[str, Any]]
    detection_txt: str
    evaluation_parameters: EvaluationParameters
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

        if model.task != "detect":
            raise UnsupportedModelTaskError("Load a YOLO object-detection checkpoint to classify images.")

        logger.debug(
            "Classifying %d x %d image with YOLO model %s",
            target_image.width,
            target_image.height,
            state.active_model,
        )
        parameters = state.evaluation_parameters
        start_time = perf_counter()
        result = model.predict(target_image, verbose=False, **parameters.model_dump())[0]
        boxes = result.summary() if result.boxes is not None else []
        detection_txt = ""
        if result.boxes is not None and len(result.boxes):
            detections = result.boxes.cpu()
            detection_txt = "".join(
                "%d %g %g %g %g %g\n" % (class_id, *xywhn, confidence)
                for class_id, xywhn, confidence in zip(
                    detections.cls.tolist(), detections.xywhn.tolist(), detections.conf.tolist()
                )
            )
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
            detection_txt=detection_txt,
            evaluation_parameters=parameters,
            inference_latency_ms=inference_latency_ms,
            classification_latency_ms=classification_latency_ms,
            active_model=state.active_model,
        )

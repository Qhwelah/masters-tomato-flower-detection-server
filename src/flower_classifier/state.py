from threading import Lock
from typing import TYPE_CHECKING

from flower_classifier.evaluation_parameters import EvaluationParameters

if TYPE_CHECKING:
    from ultralytics import YOLO

active_model: str | None = None
loaded_model: "YOLO | None" = None
model_lock = Lock()
evaluation_parameters = EvaluationParameters()

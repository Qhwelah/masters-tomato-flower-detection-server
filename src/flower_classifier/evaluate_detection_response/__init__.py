"""Evaluate YOLO detection TXT responses on the edge device."""

from .evaluator import TextDetectionEvaluator, evaluate_saved_predictions

__all__ = ["TextDetectionEvaluator", "evaluate_saved_predictions"]

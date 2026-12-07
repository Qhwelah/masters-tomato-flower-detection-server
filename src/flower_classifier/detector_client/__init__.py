"""Client workflow for remote object-detection evaluation."""

from .artifacts import save_detection_response
from .evaluation import run_client_evaluation, run_client_model_evaluations

__all__ = ["run_client_evaluation", "run_client_model_evaluations", "save_detection_response"]

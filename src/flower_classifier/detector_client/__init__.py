"""Client workflow for remote object-detection evaluation."""

from .artifacts import save_detection_response
from .evaluation import run_client_evaluation

__all__ = ["run_client_evaluation", "save_detection_response"]

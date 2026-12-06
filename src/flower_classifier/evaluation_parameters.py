"""Inference settings for the remote evaluation run."""

from pydantic import BaseModel, ConfigDict, Field


class EvaluationParameters(BaseModel):
    """Prediction parameters with defaults matching checkpoint validation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    imgsz: int = Field(default=640, gt=0)
    conf: float = Field(default=0.001, ge=0, le=1)
    iou: float = Field(default=0.7, ge=0, le=1)
    max_det: int = Field(default=300, gt=0)
    augment: bool = False
    half: bool = False

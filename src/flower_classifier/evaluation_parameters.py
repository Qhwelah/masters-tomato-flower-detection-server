"""Shared prediction settings for checkpoint validation and remote evaluation."""

from pydantic import BaseModel, ConfigDict, Field


TEST_IMAGE_SIZE = 640


class EvaluationParameters(BaseModel):
    """Prediction parameters with defaults matching checkpoint validation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    workers: int = Field(default=8, ge=0)
    batch: int = Field(default=16, gt=0)
    device: str | int | None = None
    imgsz: int = Field(default=TEST_IMAGE_SIZE, gt=0)
    conf: float = Field(default=0.001, ge=0, le=1)
    iou: float = Field(default=0.7, ge=0, le=1)
    max_det: int = Field(default=300, gt=0)
    augment: bool = False
    half: bool = False


DEFAULT_EVALUATION_PARAMETERS = EvaluationParameters()

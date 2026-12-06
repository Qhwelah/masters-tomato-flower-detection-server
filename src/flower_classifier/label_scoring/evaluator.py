"""Replay post-NMS YOLO detections with the Ultralytics 8.4.99 metrics."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from ultralytics.data.utils import IMG_FORMATS, exif_size
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.utils.metrics import DetMetrics
from ultralytics.utils.ops import xywh2xyxy


class TextDetectionEvaluator:
    """Accumulate one detection response per test image, then score the split.

    The caller must generate predictions with the desired validation settings
    (the repository uses conf=0.001, NMS iou=0.7, augment=False, and half=False).
    Evaluation uses the validator's IoU thresholds of 0.50 through 0.95.

    Pass class names in dataset ID order or as an ID-to-name mapping. Pass the
    test directory containing images/ and labels/. A successful no-detection
    response is an empty string. Missing labels raise unless explicitly allowed.
    """

    def __init__(
        self,
        test_dir: str | Path,
        names: Mapping[int, str] | Sequence[str],
        *,
        allow_missing_labels: bool = False,
        labels_dir: str | Path | None = None,
    ) -> None:
        self._names = dict(names) if isinstance(names, Mapping) else dict(enumerate(names))
        if not self._names or isinstance(names, str):
            raise ValueError("Provide the dataset class names.")
        test_dir = Path(test_dir)
        images_dir = test_dir / "images"
        labels_dir = Path(labels_dir) if labels_dir is not None else test_dir / "labels"
        self._images_dir = images_dir
        self.images = tuple(
            sorted(
                path for path in images_dir.iterdir()
                if path.is_file() and path.suffix[1:].lower() in IMG_FORMATS
            )
        )
        if not self.images:
            raise ValueError(f"No test images found in {images_dir}")
        if len({path.stem for path in self.images}) != len(self.images):
            raise ValueError(f"Duplicate image stems in {images_dir} would share label files.")
        self._labels = {image.name: labels_dir / f"{image.stem}.txt" for image in self.images}
        self._allow_missing_labels = allow_missing_labels
        self._validator = DetectionValidator(save_dir=Path.cwd())
        self._stats: dict[str, dict] = {}

    def _parse(self, body: str, *, prediction: bool, source: str) -> torch.Tensor:
        columns = 6 if prediction else 5
        rows = []
        for number, line in enumerate(body.splitlines(), start=1):
            fields = line.split()
            if not fields:
                continue
            try:
                values = [float(field) for field in fields]
            except ValueError as exc:
                raise ValueError(f"{source}:{number}: expected numeric YOLO fields") from exc
            if len(values) != columns or not all(np.isfinite(values)):
                raise ValueError(f"{source}:{number}: expected {columns} finite YOLO fields")
            if values[0] not in self._names:
                raise ValueError(f"{source}:{number}: unknown class ID {values[0]:g}")
            if any(value < 0 for value in values[1:5]) or any(value > 1.01 for value in values[1:5]):
                raise ValueError(f"{source}:{number}: expected normalized xywh coordinates")
            if prediction and not 0 <= values[5] <= 1:
                raise ValueError(f"{source}:{number}: confidence must be between 0 and 1")
            rows.append(values)
        return torch.tensor(rows, dtype=torch.float32).reshape(-1, columns)

    def add_prediction(self, image_name: str, prediction_text: str) -> None:
        """Score one successful response using the original image basename."""
        label = self._labels[image_name]
        if image_name in self._stats:
            raise ValueError(f"Already evaluated {image_name}")
        try:
            label_text = label.read_text(encoding="utf-8")
        except FileNotFoundError:
            if not self._allow_missing_labels:
                raise
            label_text = ""
        truth = self._parse(label_text, prediction=False, source=str(label))
        predictions = self._parse(prediction_text, prediction=True, source=f"prediction for {image_name}")

        # Use the same pixel coordinate system for IoU as the exported boxes.
        # The evaluator only needs image dimensions, so it never decodes pixels.
        image_path = self._images_dir / image_name
        with Image.open(image_path) as image:
            width, height = exif_size(image)
        scale = torch.tensor([width, height, width, height])
        target_cls = truth[:, 0].numpy()
        pred_cls = predictions[:, 0].numpy()
        matches = self._validator._process_batch(
            {"cls": predictions[:, 0], "bboxes": xywh2xyxy(predictions[:, 1:5]) * scale},
            {"cls": truth[:, 0], "bboxes": xywh2xyxy(truth[:, 1:5]) * scale},
        )
        self._stats[image_name] = {
            **matches,
            "target_cls": target_cls,
            "target_img": np.unique(target_cls),
            "pred_cls": pred_cls,
            "conf": predictions[:, 5].numpy(),
            "im_name": image_name,
        }

    def compute(self) -> DetMetrics:
        """Return Ultralytics metrics once every test image has a response."""
        missing = self._labels.keys() - self._stats.keys()
        if missing:
            raise ValueError(f"Missing responses for {len(missing)} images, including {min(missing)}")
        metrics = DetMetrics(names=self._names)
        for image in self.images:
            metrics.update_stats(self._stats[image.name])
        # AP requires at least one ground-truth object in the split.
        if any(classes.size for classes in metrics.stats["target_cls"]):
            metrics.process()
        return metrics


def evaluate_saved_predictions(
    test_dir: str | Path,
    predictions_dir: str | Path,
    names: Mapping[int, str] | Sequence[str],
    *,
    allow_missing_labels: bool = False,
    missing_predictions_are_empty: bool = False,
    labels_dir: str | Path | None = None,
) -> DetMetrics:
    """Replay one TXT per image. Opt in to omitted files for validator exports."""
    evaluator = TextDetectionEvaluator(
        test_dir, names, allow_missing_labels=allow_missing_labels, labels_dir=labels_dir
    )
    predictions_dir = Path(predictions_dir)
    if not predictions_dir.is_dir():
        raise NotADirectoryError(predictions_dir)
    for image in evaluator.images:
        prediction = predictions_dir / f"{image.stem}.txt"
        try:
            body = prediction.read_text(encoding="utf-8")
        except FileNotFoundError:
            if not missing_predictions_are_empty:
                raise
            body = ""
        evaluator.add_prediction(image.name, body)
    return evaluator.compute()

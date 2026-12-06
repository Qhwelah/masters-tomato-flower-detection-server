"""Collect remote detections and score a completed evaluation run."""

import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from shutil import copyfile
from time import perf_counter
from typing import TextIO

import httpx

from flower_classifier.config_IO.project_paths import TEST_DATASET_DIRECTORY
from flower_classifier.evaluation_parameters import EvaluationParameters
from flower_classifier.label_scoring import TextDetectionEvaluator

from .artifacts import create_run_directory, save_detection_response


def _collect_responses(
    client: httpx.Client,
    images: Sequence[Path],
    source_labels: Path,
    output_dir: Path,
    log: TextIO,
    parameters: EvaluationParameters,
) -> None:
    """Upload images one at a time and save predictions, labels, and timings."""

    labels_dir = output_dir / "labels"
    predictions_dir = output_dir / "predictions"
    responses_dir = output_dir / "responses"
    labels_dir.mkdir()
    responses_dir.mkdir()
    active_model = None
    expected_parameters = parameters.model_dump()

    CLASSIFY_ENDPOINT = "/classify-image"

    for image in images:
        # Send the image to the API and record the response
        try:
            with image.open("rb") as upload:
                start = perf_counter()
                response = client.post(CLASSIFY_ENDPOINT, files={"image": (image.name, upload)})
                round_trip_ms = (perf_counter() - start) * 1000
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise RuntimeError(f"Classification request failed for {image.name}: {exc}") from exc

        # Check the requested settings and keep one model throughout the run.
        payload = response.json()
        if payload["evaluation_parameters"] != expected_parameters:
            raise RuntimeError(f"Server evaluation parameters differ at {image.name}.")
        if active_model is None:
            active_model = payload["active_model"]
        elif payload["active_model"] != active_model:
            raise RuntimeError(f"Server model changed at {image.name}.")

        save_detection_response(image, payload, predictions_dir)
        print(f"{image.name}: received in {round_trip_ms:.3f} ms", file=log, flush=True)
        label_name = f"{image.stem}.txt"
        copyfile(source_labels / label_name, labels_dir / label_name)
        record = {"image": image.name, "round_trip_ms": round_trip_ms, "response": payload}
        (responses_dir / f"{image.stem}.json").write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf-8"
        )


def run_client_evaluation(
    server_url: str,
    test_dir: str | Path = TEST_DATASET_DIRECTORY,
    output_dir: str | Path | None = None,
    names: Mapping[int, str] | Sequence[str] | None = None,
    *,
    timeout: float = 120.0,
    parameters: EvaluationParameters | None = None,
) -> dict[str, float]:
    """Collect the full test split, then score the saved predictions."""
    if names is None:
        raise ValueError("Provide class names in YOLO class ID order.")
    
    parameters = parameters if parameters is not None else EvaluationParameters()

    # Prepare a fresh run directory.
    test_dir = Path(test_dir)
    if output_dir is None:
        output_dir = create_run_directory()
    else:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=False)
    labels_dir = output_dir / "labels"
    predictions_dir = output_dir / "predictions"

    with (output_dir / "run.log").open("x", encoding="utf-8") as log:
        print(f"Started {datetime.now(timezone.utc).isoformat()}", file=log, flush=True)
        try:
            # Check that every image has a truth label.
            evaluator = TextDetectionEvaluator(test_dir, names, labels_dir=labels_dir)
            for image in evaluator.images:
                label = test_dir / "labels" / f"{image.stem}.txt"
                if not label.is_file():
                    raise FileNotFoundError(f"Missing ground-truth label for {image.name}: {label}")

            with httpx.Client(base_url=server_url, timeout=timeout) as client:
                # Configure inference before uploading any images.
                requested = parameters.model_dump()
                response = client.put("/evaluation-parameters", json=requested)
                response.raise_for_status()
                if response.json() != requested:
                    raise RuntimeError("Server did not confirm the requested evaluation parameters.")
                print(f"Evaluation parameters: {json.dumps(requested)}", file=log, flush=True)

                # Upload images one at a time and save each response.
                _collect_responses(client, evaluator.images, test_dir / "labels", output_dir, log, parameters)

            # After all detections finish, match the saved predictions to the labels.
            for image in evaluator.images:
                prediction = predictions_dir / f"{image.stem}.txt"
                evaluator.add_prediction(image.name, prediction.read_text(encoding="utf-8"))

            # Compute and save metrics for the full test split.
            metrics = {name: float(value) for name, value in evaluator.compute().results_dict.items()}
            (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
            print("Scoring complete. See metrics.json.", file=log)
            return metrics
        
        except Exception as exc:
            print(f"Run failed: {exc}", file=log)
            raise

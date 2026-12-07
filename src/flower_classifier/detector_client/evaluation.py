"""Collect remote detections and score a completed evaluation run."""

import json
import logging
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from shutil import copyfile
from time import perf_counter

import httpx

from flower_classifier.config_IO.project_paths import TEST_DATASET_DIRECTORY
from flower_classifier.evaluation_parameters import EvaluationParameters
from flower_classifier.label_scoring import TextDetectionEvaluator
from flower_classifier.logging import setup_logging

from .artifacts import create_run_directory, save_detection_response
from .reporting import write_evaluation_report


logger = logging.getLogger(f"flower_client.{__name__}")


def _collect_responses(
    client: httpx.Client,
    images: Sequence[Path],
    source_labels: Path,
    output_dir: Path,
    parameters: EvaluationParameters,
    active_model: str | None = None,
) -> str | None:
    """Save each image response and return the model that classified the split."""

    labels_dir = output_dir / "labels"
    predictions_dir = output_dir / "predictions"
    responses_dir = output_dir / "responses"
    labels_dir.mkdir()
    responses_dir.mkdir()
    expected_parameters = parameters.model_dump()

    CLASSIFY_ENDPOINT = "/classify-image"

    for index, image in enumerate(images, start=1):
        # Send the image to the API and record the response
        try:
            with image.open("rb") as upload:
                start = perf_counter()
                response = client.post(CLASSIFY_ENDPOINT, files={"image": (image.name, upload)})
                round_trip_ms = (perf_counter() - start) * 1000
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            detail = None
            try:
                error_payload = exc.response.json()
            except ValueError:
                pass
            else:
                if isinstance(error_payload, dict):
                    detail = error_payload.get("detail")
            message = f"Classification request failed for {image.name}: {exc}"
            if detail:
                message += f"\nServer detail: {detail}"
            raise RuntimeError(message) from exc
        except httpx.HTTPError as exc:
            raise RuntimeError(f"Classification request failed for {image.name}: {exc}") from exc

        # Check the requested settings and keep one model throughout the run.
        payload = response.json()
        if payload["evaluation_parameters"] != expected_parameters:
            raise RuntimeError(f"Server evaluation parameters differ at {image.name}.")
        if active_model is None:
            active_model = payload["active_model"]
        elif payload["active_model"] != active_model:
            raise RuntimeError(
                f"Expected model {active_model!r} at {image.name}, "
                f"received {payload['active_model']!r}."
            )

        save_detection_response(image, payload, predictions_dir)
        label_name = f"{image.stem}.txt"
        copyfile(source_labels / label_name, labels_dir / label_name)
        record = {"image": image.name, "round_trip_ms": round_trip_ms, "response": payload}
        (responses_dir / f"{image.stem}.json").write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf-8"
        )
        logger.info("Image %d/%d %s received in %.3f ms", index, len(images), image.name, round_trip_ms)

    return active_model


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
    return _run_evaluations(
        server_url, test_dir, output_dir, names, timeout, parameters, discover_models=False,
    )[0]


def run_client_model_evaluations(
    server_url: str,
    test_dir: str | Path = TEST_DATASET_DIRECTORY,
    output_dir: str | Path | None = None,
    names: Mapping[int, str] | Sequence[str] | None = None,
    *,
    timeout: float = 120.0,
    parameters: EvaluationParameters | None = None,
    model: str | None = None,
    max_models: int | None = None,
    first_trial_only: bool = False,
) -> list[dict[str, float]]:
    """Discover, load, and evaluate selected checkpoints in filename order."""
    if max_models is not None and max_models < 1:
        raise ValueError("max_models must be positive.")
    if model is not None and (max_models is not None or first_trial_only):
        raise ValueError("Use a specific model or batch filters.")
    return _run_evaluations(
        server_url, test_dir, output_dir, names, timeout, parameters,
        discover_models=True, model=model, max_models=max_models, first_trial_only=first_trial_only,
    )


def _select_models(
    client: httpx.Client, model: str | None, max_models: int | None, first_trial_only: bool,
) -> list[str]:
    response = client.get("/model-versions")
    response.raise_for_status()
    payload = response.json()
    versions = payload.get("model_versions") if isinstance(payload, dict) else None
    if not isinstance(versions, list) or any(
        not isinstance(name, str) or not name.endswith(".pt") or Path(name).name != name
        for name in versions
    ):
        raise RuntimeError("Server returned an invalid model list.")

    available = sorted(set(versions))
    logger.info("Available models: %s", ", ".join(available) or "(none)")
    if model is not None:
        for candidate in (model, f"{model}.pt", f"{model}_best.pt"):
            if candidate in available:
                return [candidate]
        raise RuntimeError(f"Requested model is unavailable: {model!r}.")

    if first_trial_only:
        available = [
            name for name in available if re.fullmatch(r".+_0*1(?:_best)?\.pt", name)
        ]
    if not available:
        raise RuntimeError("No available models match the selection.")
    return available[:max_models]


def _run_evaluations(
    server_url: str,
    test_dir: str | Path,
    output_dir: str | Path | None,
    names: Mapping[int, str] | Sequence[str] | None,
    timeout: float,
    parameters: EvaluationParameters | None,
    *,
    discover_models: bool,
    model: str | None = None,
    max_models: int | None = None,
    first_trial_only: bool = False,
) -> list[dict[str, float]]:
    if names is None:
        raise ValueError("Provide class names in YOLO class ID order.")

    parameters = parameters if parameters is not None else EvaluationParameters()

    # Prepare a fresh run directory.
    test_dir = Path(test_dir)
    if output_dir is None:
        output_dir = create_run_directory(server_url)
    else:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=False)
    setup_logging(log_file=str(output_dir / "run.log"), logger_name="flower_client")
    logger.info("Started client evaluation")
    run_started = perf_counter()
    try:
        with httpx.Client(base_url=server_url, timeout=timeout) as client:
            active_model = None
            if not discover_models:
                response = client.get("/get-active-model")
                response.raise_for_status()
                active_model = response.json()["active_model"]
                if active_model is None:
                    raise RuntimeError(
                        "No YOLO model is loaded on the server. "
                        "Use --model CHECKPOINT to load and evaluate one. "
                        "GET /model-versions lists available checkpoints."
                    )

            # Configure inference before uploading any images.
            requested = parameters.model_dump()
            response = client.put("/evaluation-parameters", json=requested)
            response.raise_for_status()
            if response.json() != requested:
                raise RuntimeError("Server did not confirm the requested evaluation parameters.")
            logger.info("Evaluation parameters: %s", json.dumps(requested))

            if not discover_models:
                return [_evaluate_model(client, test_dir, output_dir, names, parameters, active_model)]

            selected = _select_models(client, model, max_models, first_trial_only)
            logger.info("Models selected for evaluation: %s", ", ".join(selected))
            metrics = []
            for index, checkpoint in enumerate(selected, start=1):
                logger.info("Loading model %d/%d %s", index, len(selected), checkpoint)
                response = client.post("/load-yolo-model", params={"which_model": checkpoint})
                response.raise_for_status()
                loaded = response.json()
                if not loaded.get("model_found") or loaded.get("active_model") != checkpoint:
                    raise RuntimeError(f"Server did not activate model {checkpoint!r}.")

                model_dir = output_dir
                if model is None:
                    model_dir = output_dir / checkpoint
                    model_dir.mkdir()
                metrics.append(
                    _evaluate_model(client, test_dir, model_dir, names, parameters, checkpoint)
                )
            logger.info(
                "Finished evaluating %d model(s) in %.2f s. Results saved to %s",
                len(metrics), perf_counter() - run_started, output_dir,
            )
            return metrics

    except Exception:
        logger.exception("Run failed")
        raise


def _evaluate_model(
    client: httpx.Client,
    test_dir: Path,
    output_dir: Path,
    names: Mapping[int, str] | Sequence[str],
    parameters: EvaluationParameters,
    active_model: str | None = None,
) -> dict[str, float]:
    started = perf_counter()
    evaluator = TextDetectionEvaluator(test_dir, names, labels_dir=output_dir / "labels")
    image_count = len(evaluator.images)
    logger.info(
        "Starting evaluation for %s with %d test image(s)",
        active_model if active_model is not None else "the server's active model",
        image_count,
    )
    source_labels = test_dir / "labels"
    for image in evaluator.images:
        label = source_labels / f"{image.stem}.txt"
        if not label.is_file():
            raise FileNotFoundError(f"Missing ground-truth label for {image.name}: {label}")

    evaluated_model = _collect_responses(
        client, evaluator.images, source_labels, output_dir, parameters, active_model,
    )

    logger.info("Scoring %d saved prediction file(s) for %s", image_count, evaluated_model)
    for image in evaluator.images:
        prediction = output_dir / "predictions" / f"{image.stem}.txt"
        evaluator.add_prediction(image.name, prediction.read_text(encoding="utf-8"))

    results = evaluator.compute()
    metrics = {name: float(value) for name, value in results.results_dict.items()}
    report = write_evaluation_report(output_dir, metrics, results.box.image_metrics)
    logger.info(
        "Finished evaluation for %s on %d image(s) in %.2f s",
        evaluated_model, image_count, perf_counter() - started,
    )
    logger.info(
        "Evaluation metrics for %s: %s",
        evaluated_model,
        ", ".join(f"{name}={value:.4f}" for name, value in metrics.items()),
    )
    logger.info("Report saved to %s", report)
    return metrics

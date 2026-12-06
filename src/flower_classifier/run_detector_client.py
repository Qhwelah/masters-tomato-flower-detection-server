"""Send a test split to the detector server and score the saved responses."""

import argparse
import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from shutil import copyfile
from time import perf_counter

import httpx

from flower_classifier.config_IO.project_paths import CLIENT_RESULTS_DIRECTORY, TEST_DATASET_DIRECTORY
from flower_classifier.detector_client import save_detection_response
from flower_classifier.label_scoring import TextDetectionEvaluator


def _create_run_directory() -> Path:
    CLIENT_RESULTS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    numbers = []
    for path in CLIENT_RESULTS_DIRECTORY.iterdir():
        prefix, _, suffix = path.name.partition("-")
        number, separator, _ = suffix.partition("-")
        if prefix == "run" and separator and number.isascii() and number.isdecimal():
            numbers.append(int(number))

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    # Reserve the number independently of the timestamp so concurrent runs cannot share it.
    reservations = CLIENT_RESULTS_DIRECTORY / ".run-numbers"
    reservations.mkdir(exist_ok=True)
    number = max(numbers, default=0) + 1
    while True:
        try:
            (reservations / str(number)).mkdir()
        except FileExistsError:
            number += 1
            continue
        output_dir = CLIENT_RESULTS_DIRECTORY / f"run-{number:04d}-{timestamp}"
        output_dir.mkdir()
        return output_dir


def run_client_evaluation(
    server_url: str,
    test_dir: str | Path = TEST_DATASET_DIRECTORY,
    output_dir: str | Path | None = None,
    names: Mapping[int, str] | Sequence[str] | None = None,
    *,
    timeout: float = 120.0,
) -> dict[str, float]:
    """Evaluate the server's active model and settings in a new run directory."""
    if names is None:
        raise ValueError("Provide class names in YOLO class ID order.")
    test_dir = Path(test_dir)
    if output_dir is None:
        output_dir = _create_run_directory()
    else:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=False)
    labels_dir = output_dir / "labels"
    predictions_dir = output_dir / "predictions"
    responses_dir = output_dir / "responses"
    with (output_dir / "run.log").open("x", encoding="utf-8") as log:
        print(f"Started {datetime.now(timezone.utc).isoformat()}", file=log, flush=True)
        try:
            evaluator = TextDetectionEvaluator(test_dir, names, labels_dir=labels_dir)
            for image in evaluator.images:
                label = test_dir / "labels" / f"{image.stem}.txt"
                if not label.is_file():
                    raise FileNotFoundError(f"Missing ground-truth label for {image.name}: {label}")

            labels_dir.mkdir()
            responses_dir.mkdir()
            run_configuration = None
            with httpx.Client(base_url=server_url, timeout=timeout) as client:
                for image in evaluator.images:
                    try:
                        with image.open("rb") as upload:
                            start = perf_counter()
                            response = client.post("/classify-image", files={"image": (image.name, upload)})
                            round_trip_ms = (perf_counter() - start) * 1000
                        response.raise_for_status()
                    except httpx.HTTPError as exc:
                        raise RuntimeError(f"Classification request failed for {image.name}: {exc}") from exc

                    payload = response.json()
                    configuration = (payload["active_model"], payload["evaluation_parameters"])
                    if run_configuration is None:
                        run_configuration = configuration
                    elif configuration != run_configuration:
                        raise RuntimeError(f"Server model or evaluation parameters changed at {image.name}.")

                    save_detection_response(image, payload, predictions_dir)
                    print(f"{image.name}: received in {round_trip_ms:.3f} ms", file=log, flush=True)
                    label_name = f"{image.stem}.txt"
                    copyfile(test_dir / "labels" / label_name, labels_dir / label_name)
                    record = {"image": image.name, "round_trip_ms": round_trip_ms, "response": payload}
                    (responses_dir / f"{image.stem}.json").write_text(
                        json.dumps(record, indent=2) + "\n", encoding="utf-8"
                    )

            for image in evaluator.images:
                prediction = predictions_dir / f"{image.stem}.txt"
                evaluator.add_prediction(image.name, prediction.read_text(encoding="utf-8"))
            metrics = {name: float(value) for name, value in evaluator.compute().results_dict.items()}
            (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
            print("Scoring complete. See metrics.json.", file=log)
            return metrics
        except Exception as exc:
            print(f"Run failed: {exc}", file=log)
            raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server_url", help="Base URL of the detector server")
    parser.add_argument(
        "test_dir", nargs="?", type=Path, default=TEST_DATASET_DIRECTORY,
        help="Test directory containing images/ and labels/ (default: %(default)s)",
    )
    parser.add_argument(
        "output_dir", nargs="?", type=Path,
        help=f"New evaluation run directory (default: a numbered, timestamped folder under {CLIENT_RESULTS_DIRECTORY})",
    )
    parser.add_argument("--names", nargs="+", required=True, help="Class names in YOLO class ID order")
    parser.add_argument("--timeout", type=float, default=120.0, help="HTTP timeout in seconds")
    args = parser.parse_args()
    metrics = run_client_evaluation(
        args.server_url, args.test_dir, args.output_dir, args.names, timeout=args.timeout
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

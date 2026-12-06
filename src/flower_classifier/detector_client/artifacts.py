"""Allocate run directories and save detector responses on the edge device."""

from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path

from flower_classifier.config_IO.project_paths import CLIENT_RESULTS_DIRECTORY


def save_detection_response(
    image_path: str | Path,
    response: Mapping[str, object],
    predictions_dir: str | Path,
) -> Path:
    """Save a successful /classify-image JSON payload under the image's stem.

    Check HTTP status before passing the decoded payload here. Use a separate
    predictions directory per run. Empty detection TXT produces an empty file.
    """
    detection_txt = response.get("detection_txt")
    if not isinstance(detection_txt, str):
        raise ValueError("The response must contain a string detection_txt field.")

    output = Path(predictions_dir) / f"{Path(image_path).stem}.txt"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(detection_txt, encoding="utf-8")
    return output


def create_run_directory() -> Path:
    """Reserve the next run number and create its timestamped directory."""
    CLIENT_RESULTS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    numbers = []
    for path in CLIENT_RESULTS_DIRECTORY.iterdir():
        prefix, _, suffix = path.name.partition("-")
        number, separator, _ = suffix.partition("-")
        if prefix == "run" and separator and number.isascii() and number.isdecimal():
            numbers.append(int(number))

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%HZ")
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

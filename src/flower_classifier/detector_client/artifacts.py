"""Allocate run directories and save detector responses on the edge device."""

from collections.abc import Mapping
from ipaddress import ip_address
from pathlib import Path
from urllib.parse import urlsplit

from flower_classifier.config_IO.project_paths import CLIENT_RESULTS_DIRECTORY
from flower_classifier.run_directories import create_run_directory as _create_run_directory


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


def create_run_directory(server_url: str = "") -> Path:
    """Allocate a run under local-evaluation for a loopback server URL."""
    hostname = urlsplit(server_url).hostname or ""
    try:
        is_loopback = ip_address(hostname).is_loopback
    except ValueError:
        is_loopback = hostname.rstrip(".") == "localhost"
    parent = CLIENT_RESULTS_DIRECTORY
    if is_loopback:
        parent = parent.with_name("local-evaluation")
    return _create_run_directory(parent)

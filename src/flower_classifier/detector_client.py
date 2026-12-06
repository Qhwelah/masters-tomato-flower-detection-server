"""Save detector API results on the edge device for later scoring."""

from collections.abc import Mapping
from pathlib import Path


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

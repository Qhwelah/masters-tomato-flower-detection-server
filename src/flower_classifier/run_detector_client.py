"""Send a test split to the detector server and score the saved responses."""

import argparse
import json
from pathlib import Path

from flower_classifier.config_IO.project_paths import CLIENT_RESULTS_DIRECTORY, TEST_DATASET_DIRECTORY
from flower_classifier.detector_client import run_client_evaluation


def main() -> None:
    """Parse CLI arguments, run the evaluation, and print the metrics."""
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

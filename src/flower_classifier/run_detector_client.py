"""Send a test split to the detector server and score the saved responses."""

import argparse
import json
import yaml
from pathlib import Path

from flower_classifier.config_IO import load_class_names
from flower_classifier.config_IO.project_paths import (
    CLIENT_RESULTS_DIRECTORY,
    DATASET_CONFIG_PATH,
    TEST_DATASET_DIRECTORY,
)
from flower_classifier.detector_client import run_client_evaluation


def main() -> None:
    """Parse CLI arguments, run the evaluation, and print the metrics."""

    # Process all script arguments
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
    parser.add_argument("--data-yaml", type=Path, default=DATASET_CONFIG_PATH,
                        help="Dataset YAML for class names (default: %(default)s)")
    parser.add_argument("--names", nargs="+", help="Override class names in YOLO class ID order")
    parser.add_argument("--timeout", type=float, default=120.0, help="HTTP timeout in seconds")
    args = parser.parse_args()

    # Run detector evaluation through the API server
    try:
        names = args.names if args.names is not None else load_class_names(args.data_yaml)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(f"Could not read class names from {args.data_yaml}: {exc}")
    metrics = run_client_evaluation(
        args.server_url, args.test_dir, args.output_dir, names, timeout=args.timeout
    )

    # Write performance metrics
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

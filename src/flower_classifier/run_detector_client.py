"""Send a test split to the detector server and score the saved responses."""

import argparse
import yaml
from pathlib import Path

from flower_classifier.config_IO import load_class_names
from flower_classifier.config_IO.project_paths import (
    CLIENT_RESULTS_DIRECTORY,
    DATASET_CONFIG_PATH,
    TEST_DATASET_DIRECTORY,
)
from flower_classifier.detector_client import run_client_evaluation
from flower_classifier.evaluation_parameters import DEFAULT_EVALUATION_PARAMETERS, EvaluationParameters


def main() -> None:
    """Parse CLI arguments, run the evaluation, and save its report."""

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
    parser.add_argument("--workers", type=int, default=DEFAULT_EVALUATION_PARAMETERS.workers)
    parser.add_argument("--batch", type=int, default=DEFAULT_EVALUATION_PARAMETERS.batch)
    parser.add_argument("--device", default=DEFAULT_EVALUATION_PARAMETERS.device,
                        help="Server inference device, for example cpu or 0 (default: auto)")
    args = parser.parse_args()
    try:
        parameters = EvaluationParameters(workers=args.workers, batch=args.batch, device=args.device)
    except ValueError as exc:
        parser.error(str(exc))

    # Run detector evaluation through the API server
    try:
        names = args.names if args.names is not None else load_class_names(args.data_yaml)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(f"Could not read class names from {args.data_yaml}: {exc}")

    # Run metric evaluations and save reports to target directory
    run_client_evaluation(
        server_url=args.server_url,
        test_dir=args.test_dir,
        output_dir=args.output_dir,
        names=names,
        timeout=args.timeout,
        parameters=parameters,
    )


if __name__ == "__main__":
    main()

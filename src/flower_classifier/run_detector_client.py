"""Send a test split to the detector server and score the saved responses."""

import argparse
from pathlib import Path

import yaml

from flower_classifier.config_IO import load_class_names
from flower_classifier.config_IO.project_paths import (
    DATASET_CONFIG_PATH,
    TEST_DATASET_DIRECTORY,
)
from flower_classifier.detector_client import run_client_evaluation, run_client_model_evaluations
from flower_classifier.evaluation_parameters import DEFAULT_EVALUATION_PARAMETERS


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
        help="New evaluation run directory (default: a numbered, timestamped folder under "
        "results/local-evaluation for loopback URLs or results/remote-evaluation for other URLs)",
    )
    parser.add_argument("--timeout", type=float, default=120.0, help="HTTP timeout in seconds")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--all-models", action="store_true",
        help="Discover and evaluate server checkpoints (the default mode)",
    )
    selection.add_argument("--model", help="Evaluate one checkpoint by filename or run name")
    selection.add_argument(
        "--active-model", action="store_true",
        help="Evaluate the model already loaded on the server",
    )
    parser.add_argument(
        "--max-models", type=int, metavar="N",
        help="Evaluate at most N server checkpoints in filename order, after trial filtering (default: all matching checkpoints)",
    )
    parser.add_argument(
        "--first-trial-only", action="store_true",
        help="Evaluate only trial 1 checkpoints, such as yolo26n_1_best.pt",
    )
    args = parser.parse_args()
    if args.max_models is not None and args.max_models < 1:
        parser.error("--max-models must be positive")
    if args.model is not None and (args.max_models is not None or args.first_trial_only):
        parser.error("--model cannot be combined with --max-models or --first-trial-only")
    if args.active_model and (args.max_models is not None or args.first_trial_only):
        parser.error("--active-model cannot be combined with --max-models or --first-trial-only")

    # Run detector evaluation through the API server
    try:
        names = load_class_names(DATASET_CONFIG_PATH)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(f"Could not read class names from {DATASET_CONFIG_PATH}: {exc}")

    # Run metric evaluations and save reports to target directory
    evaluation_options = dict(
        server_url=args.server_url,
        test_dir=args.test_dir,
        output_dir=args.output_dir,
        names=names,
        timeout=args.timeout,
        parameters=DEFAULT_EVALUATION_PARAMETERS,
    )
    if args.active_model:
        run_client_evaluation(**evaluation_options)
        return

    run_client_model_evaluations(
        **evaluation_options,
        model=args.model,
        max_models=args.max_models,
        first_trial_only=args.first_trial_only,
    )


if __name__ == "__main__":
    main()

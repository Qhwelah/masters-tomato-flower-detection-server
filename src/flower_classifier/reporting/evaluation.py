"""Sequential held-out evaluation of Ultralytics detection checkpoints."""

import csv
import gc
import json
import logging
import shutil
from datetime import datetime
from pathlib import Path

from flower_classifier.evaluation_parameters import DEFAULT_EVALUATION_PARAMETERS, EvaluationParameters

logger = logging.getLogger(f"flower_training.{__name__}")


def _json_default(value):
    """Convert NumPy report values while preserving JSON numeric types."""
    import numpy as np

    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _copy_evaluation_logs(report_dir: Path) -> None:
    """Snapshot active log files after the current checkpoint has been logged."""
    current = logger
    copied = set()
    while current is not None:
        for handler in current.handlers:
            if isinstance(handler, logging.FileHandler):
                handler.flush()
                source = Path(handler.baseFilename)
                if source not in copied:
                    report_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, report_dir / source.name)
                    copied.add(source)
        current = current.parent if current.propagate else None


def evaluate_best_checkpoints(
    runs_dir: str | Path,
    data_yaml: str | Path,
    *,
    batch: int = DEFAULT_EVALUATION_PARAMETERS.batch,
    device: str | int | None = DEFAULT_EVALUATION_PARAMETERS.device,
    imgsz: int = DEFAULT_EVALUATION_PARAMETERS.imgsz,
    workers: int = DEFAULT_EVALUATION_PARAMETERS.workers,
) -> list[dict]:
    """Test immediate exp_* runs only; save a fresh report directory per call.

    Outputs: summary.csv (including failures/missing checkpoints), per-run
    metrics.json (aggregate and per-class metrics, speed, evaluation settings),
    Ultralytics plots, and a snapshot of the active log in each run folder.
    Results live in test_results/ beside runs_dir. Returns the summary rows. Interrupts propagate;
    ordinary model failures are recorded and evaluation continues.
    """
    import torch
    import yaml
    from ultralytics import YOLO

    prediction_settings = EvaluationParameters(
        batch=batch, device=device, imgsz=imgsz, workers=workers
    ).model_dump()
    runs_dir = Path(runs_dir).expanduser().resolve()
    data_yaml = Path(data_yaml).expanduser().resolve()
    if not runs_dir.is_dir():
        raise NotADirectoryError(runs_dir)
    with data_yaml.open() as handle:
        dataset = yaml.safe_load(handle)
    if not isinstance(dataset, dict) or not dataset.get("test"):
        raise ValueError(f"Dataset YAML must define a nonempty 'test' split: {data_yaml}")

    # Deliberately do not recurse into archive/, before_patience/, or other non-experimental trial folders.
    runs = sorted(p for p in runs_dir.iterdir() if p.is_dir() and p.name.startswith("exp_"))
    if not runs:
        raise FileNotFoundError(f"No exp_* directories found in {runs_dir}")
    output_dir = runs_dir.parent / "test_results" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir.mkdir(parents=True, exist_ok=False)
    print(f"Evaluating {len(runs)} runs. Results: {output_dir}", flush=True)
    rows = []

    def save_summary():
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with (output_dir / "summary.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    for index, run in enumerate(runs, start=1):
        checkpoint = run / "weights" / "best.pt"
        row = {"run": run.name, "checkpoint": str(checkpoint), "status": "", "error": ""}
        model = metrics = None
        report_dir = output_dir / run.name
        print(f"[{index}/{len(runs)}] {run.name}", flush=True)
        try:
            if not checkpoint.is_file():
                row.update(status="missing", error="weights/best.pt not found")
                logger.warning("Skipping missing checkpoint: %s", checkpoint)
                continue
            model = YOLO(str(checkpoint))
            settings = dict(
                data=str(data_yaml), split="test", project=str(output_dir),
                name=run.name, exist_ok=False, plots=True, save_json=False,
                **prediction_settings,
            )
            metrics = model.val(**settings)
            aggregate = {key: float(value) for key, value in metrics.results_dict.items()}
            speed = {key: float(value) for key, value in metrics.speed.items()}
            report_dir = Path(metrics.save_dir)
            report = {
                "run": run.name, "checkpoint": str(checkpoint),
                "settings": settings, "metrics": aggregate,
                "per_class": metrics.summary(), "speed_ms_per_image": speed,
            }
            serialized_report = json.dumps(report, indent=2, default=_json_default)
            (report_dir / "metrics.json").write_text(serialized_report)
            row.update(status="ok", results_dir=str(report_dir), **aggregate)
            row.update({f"speed_{key}_ms": value for key, value in speed.items()})
        except Exception as exc:
            row.update(status="error", error=str(exc))
            logger.exception("Test evaluation failed for %s", checkpoint)
        finally:
            rows.append(row)
            save_summary()  # Preserve progress after every checkpoint.
            logger.info("Test evaluation %s: %s", run.name, row["status"])
            try:
                _copy_evaluation_logs(report_dir)
            except OSError:
                logger.exception("Could not copy evaluation logs to %s", report_dir)
            model = metrics = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    counts = {status: sum(row["status"] == status for row in rows) for status in ("ok", "missing", "error")}
    print(f"Finished: {counts}. Summary: {output_dir / 'summary.csv'}", flush=True)
    return rows

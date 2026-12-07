"""Export a completed remote detection run for review and analysis."""

import csv
import json
from pathlib import Path
from statistics import mean, median


_LATENCY_FIELDS = ("round_trip_ms", "inference_ms", "classification_ms")


def write_evaluation_report(
    output_dir: Path,
    metrics: dict[str, float],
    image_metrics: dict[str, dict],
) -> Path:
    """Write split-level metrics, per-image scores, and a Markdown summary."""
    rows = []
    devices = set()
    for image, scores in image_metrics.items():
        record_path = output_dir / "responses" / f"{Path(image).stem}.json"
        record = json.loads(record_path.read_text(encoding="utf-8"))
        response = record["response"]
        devices.add(response.get("inference_device") or "unreported")
        rows.append({
            "image": image,
            "model": response["active_model"],
            "round_trip_ms": record["round_trip_ms"],
            "inference_ms": response["inference_latency"],
            "classification_ms": response["classification_latency"],
            **scores,
        })

    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    with (output_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=metrics.keys())
        writer.writeheader()
        writer.writerow(metrics)

    fields = ("image", "model", *_LATENCY_FIELDS, "precision", "recall", "f1", "tp", "fp", "fn")
    with (output_dir / "per_image.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Remote detection evaluation",
        "",
        f"- Run `{output_dir.name}`",
        f"- Model `{rows[0]['model']}`",
        f"- Inference device {', '.join(sorted(devices))}",
        f"- Test images {len(rows)}",
        "",
        "## Test split metrics",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
    ]
    lines.extend(f"| {name} | {value:.4f} |" for name, value in metrics.items())
    lines.extend([
        "",
        "## Latency",
        "",
        "| Measurement | Mean (ms) | Median (ms) |",
        "| --- | ---: | ---: |",
    ])
    for field in _LATENCY_FIELDS:
        values = [row[field] for row in rows]
        label = field.removesuffix("_ms").replace("_", " ").capitalize()
        lines.append(f"| {label} | {mean(values):.3f} | {median(values):.3f} |")
    lines.extend([
        "",
        "See [metrics.csv](metrics.csv) for aggregate results and [per_image.csv](per_image.csv) "
        "for timings and image-level scores at IoU 0.50.",
        "",
    ])
    report = output_dir / "report.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    return report

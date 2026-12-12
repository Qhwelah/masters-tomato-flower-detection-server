"""Build latency reports from completed client-server evaluations."""

import argparse
import re
from pathlib import Path

from flower_classifier.config_IO.project_paths import CLIENT_RESULTS_DIRECTORY
from .comparison import (
    SCALE_COLORS,
    _model_version_and_scale,
    _version_sort_key,
)
from flower_classifier.run_directories import create_run_directory

_TIMINGS = ["inference_ms", "classification_ms", "round_trip_ms"]
_MODES = {"local": "Detection-local", "remote": "Detection-remote"}


def _read_trials(source: Path, mode: str, statistic: str):
    import numpy as np
    import pandas as pd

    if source.is_file():
        files = [source]
    else:
        files = sorted(path for path in source.rglob("per_image.csv") if path.is_file())
    if not files:
        raise ValueError(f"No completed per_image.csv reports found at {source}")

    trials = []
    for path in files:
        rows = pd.read_csv(path)
        if not {"model", *_TIMINGS}.issubset(rows.columns) or rows.empty:
            raise ValueError(f"{path} must contain model names and all three latency measurements.")
        checkpoints = rows["model"].dropna().unique()
        if len(checkpoints) != 1 or rows["model"].isna().any() or not str(checkpoints[0]).strip():
            raise ValueError(f"{path} must contain exactly one checkpoint.")
        timings = rows[_TIMINGS].apply(pd.to_numeric, errors="raise")
        if (not np.isfinite(timings).all().all() or timings.lt(0).any().any()
                or timings["inference_ms"].gt(timings["round_trip_ms"]).any()):
            raise ValueError(f"{path} contains invalid timings or inference greater than round trip.")

        checkpoint = str(checkpoints[0])
        model = re.sub(r"(?:_\d+)?(?:_best)?$", "", Path(checkpoint).stem)
        version, scale = _model_version_and_scale(model)
        trials.append({
            "mode": mode,
            "version": version,
            "scale": scale,
            "checkpoint": checkpoint,
            "images": len(rows),
            **timings.agg(statistic).to_dict(),
            "source": str(path),
        })
    return trials


def write_latency_comparison(
    *,
    local: str | Path | None = None,
    remote: str | Path | None = None,
    statistic: str = "mean",
    combined: bool = False,
    output_dir: str | Path | None = None,
) -> Path:
    """Export CSV summaries, per-mode PNG/SVG graphs, and a PDF slide per mode.

    Each source may be a per-image CSV, a single run directory, or a directory
    of runs. Aggregate across images within each checkpoint run, then across
    runs of the same model, giving each run equal weight.
    """
    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.patches import Patch

    if statistic not in {"mean", "median"}:
        raise ValueError("statistic must be mean or median.")
    sources = {"local": local, "remote": remote}
    if combined and (local is None or remote is None):
        raise ValueError("--combined requires both --local and --remote.")
    if all(source is None for source in sources.values()):
        raise ValueError("Provide a local or remote evaluation source.")

    trials = pd.DataFrame([
        trial
        for mode, source in sources.items()
        if source is not None
        for trial in _read_trials(Path(source).expanduser().resolve(), mode, statistic)
    ])
    groups = trials.groupby(["mode", "version", "scale"], sort=False)
    stats = groups[_TIMINGS].agg(statistic)
    stats.insert(0, "images", groups["images"].sum())
    stats.insert(0, "runs", groups.size())
    stats = stats.reset_index()

    versions = sorted(stats["version"].unique(), key=_version_sort_key)
    scales = [scale for scale in SCALE_COLORS if scale in set(stats["scale"])]
    positions_by_column = {
        "version": {version: index for index, version in enumerate(versions)},
        "scale": {scale: index for index, scale in enumerate(scales)},
    }
    stats = stats.sort_values(
        ["mode", "version", "scale"],
        key=lambda column: column.map(positions_by_column[column.name])
        if column.name in positions_by_column else column,
    )
    positions_by_version = positions_by_column["version"]
    width = 0.8 / len(scales)
    y_max = stats["round_trip_ms"].max() * 1.1 or 1

    if output_dir is None:
        destination = create_run_directory(CLIENT_RESULTS_DIRECTORY.parent / "client-comparisons")
    else:
        destination = Path(output_dir).expanduser().resolve()
        destination.mkdir(parents=True, exist_ok=False)

    trials.to_csv(destination / "trial_latency.csv", index=False)
    stats.to_csv(destination / "model_latency.csv", index=False)
    with PdfPages(destination / "latency_slides.pdf") as slides:
        charts = [(mode, label, [mode]) for mode, label in _MODES.items() if sources[mode] is not None]
        if combined:
            charts.append(("combined", "Local vs remote", list(_MODES)))
        for name, label, modes in charts:
            paired = len(modes) == 2
            bar_width = width * 0.44 if paired else width
            fig, ax = plt.subplots(figsize=(12.8, 7.2), layout="constrained")
            try:
                for mode, center in zip(modes, (-0.21, 0.21) if paired else (0,)):
                    rows = stats.loc[stats["mode"] == mode]
                    if paired:
                        for x in positions_by_version.values():
                            ax.text(x + center, -0.025, mode.title(), ha="center", va="top",
                                    transform=ax.get_xaxis_transform())
                    for index, scale in enumerate(scales):
                        scale_rows = rows.loc[rows["scale"] == scale]
                        offset = center + (index - (len(scales) - 1) / 2) * bar_width
                        positions = scale_rows["version"].map(positions_by_version) + offset
                        totals = ax.bar(positions, scale_rows["round_trip_ms"], width=bar_width,
                                        color=SCALE_COLORS[scale], alpha=0.35, edgecolor=SCALE_COLORS[scale])
                        ax.bar(positions, scale_rows["inference_ms"], width=bar_width, color=SCALE_COLORS[scale])
                        if paired:
                            ax.bar_label(totals, fmt="%.0f", fontsize=8, padding=3)
                            for missing in set(versions) - set(scale_rows["version"]):
                                ax.text(positions_by_version[missing] + offset, y_max * 0.01,
                                        "N/A", ha="center", fontsize=8)

                ax.set_xticks(range(len(versions)), versions)
                if paired:
                    ax.tick_params(axis="x", pad=26, length=0, labelsize=12)
                    for x in range(len(versions) - 1):
                        ax.axvline(x + 0.5, color="0.88", linewidth=1)
                ax.set_ylabel("Latency (ms/image)")
                metric = "round-trip and inference latency" if paired else "classification latency"
                ax.set_title(f"{label} — {statistic.capitalize()} {metric}")
                ax.set_ylim(0, y_max)
                ax.set_axisbelow(True)
                ax.grid(axis="y", alpha=0.2)
                scale_handles = [
                    Patch(facecolor=SCALE_COLORS[scale], label=f"Scale {scale}" if scale else "Unspecified scale")
                    for scale in scales
                ]
                timing_handles = [
                    Patch(facecolor="dimgray", label="Solid portion: YOLO inference"),
                    Patch(facecolor="lightgray", edgecolor="dimgray", label="Full height: client round trip"),
                ]
                ax.legend(handles=[*scale_handles, *timing_handles], loc="lower center",
                          bbox_to_anchor=(0.5, -0.22), ncols=min(4, len(scale_handles) + 2))
                for extension in ("png", "svg"):
                    fig.savefig(destination / f"detection-{name}_latency.{extension}", dpi=200)
                slides.savefig(fig)
            finally:
                plt.close(fig)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, help="Local run directory, results tree, or per-image CSV")
    parser.add_argument("--remote", type=Path, help="Remote run directory, results tree, or per-image CSV")
    parser.add_argument("--combined", action="store_true",
                        help="Add a grouped chart comparing local and remote results on one axis")
    parser.add_argument("--statistic", choices=("mean", "median"), default="mean")
    parser.add_argument("--output-dir", type=Path, help="New directory for the graphs, CSVs, and slide PDF")
    args = parser.parse_args()
    try:
        destination = write_latency_comparison(**vars(args))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(destination)


if __name__ == "__main__":
    main()

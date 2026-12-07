"""Allocate sequential, timestamped output directories."""

from datetime import datetime, timezone
from pathlib import Path


def create_run_directory(parent: Path) -> Path:
    """Reserve the next run number and create its timestamped directory."""
    parent.mkdir(parents=True, exist_ok=True)
    numbers = []
    for path in parent.iterdir():
        prefix, _, suffix = path.name.partition("-")
        number, separator, _ = suffix.partition("-")
        if prefix == "run" and separator and number.isascii() and number.isdecimal():
            numbers.append(int(number))

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%HZ")
    # Reserve the number independently of the timestamp so concurrent runs cannot share it.
    reservations = parent / ".run-numbers"
    reservations.mkdir(exist_ok=True)
    number = max(numbers, default=0) + 1
    while True:
        try:
            (reservations / str(number)).mkdir()
        except FileExistsError:
            number += 1
            continue
        output_dir = parent / f"run-{number:04d}-{timestamp}"
        output_dir.mkdir()
        return output_dir

import argparse
from pathlib import Path
from typing import Literal

import uvicorn

from flower_classifier.logging import setup_uvicorn_logger

HOST_PORT_NUM = 8000


def run_api(transport: Literal["ipv4", "sock"] = "ipv4") -> None:
    """Start the Flower Classifier FastAPI service."""
    setup_uvicorn_logger()

    if transport == "sock":
        socket_directory = Path.home() / ".local" / "run" / "flower-detector"
        socket_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        bind_options = {"uds": str(socket_directory / "api.sock")}
    else:
        bind_options = {"host": "127.0.0.1", "port": HOST_PORT_NUM}

    uvicorn.run(
        "flower_classifier.detector_server.api:app",
        log_config=None,
        **bind_options,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=run_api.__doc__)
    parser.add_argument(
        "--transport",
        choices=("ipv4", "sock"),
        default="ipv4",
        help="Listen on IPv4 loopback (default) or the smolvm Unix socket.",
    )
    args = parser.parse_args()
    run_api(args.transport)


if __name__ == "__main__":
    main()

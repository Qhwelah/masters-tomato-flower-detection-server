from pathlib import Path
import logging


logger = logging.getLogger(f"flower_classifier.{__name__}")

path = Path(__file__).resolve().parent
while path.name != "src" and path != path.parent:
    path = path.parent
if path.name == "src":
    path = path.parent

logger.info(f"Path to project parent directory: '{path}'")
PROJECT_ROOT: Path = path

LOG_FILE_ROOT = PROJECT_ROOT / "logs"
MODELS_DIRECTORY: Path = PROJECT_ROOT / "models"
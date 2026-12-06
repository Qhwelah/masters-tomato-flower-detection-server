from pathlib import Path
import logging


logger = logging.getLogger(f"flower_classifier.{__name__}")

# Get project root directory
path = Path(__file__).resolve().parent
while path.name != "src" and path != path.parent:
    path = path.parent
if path.name == "src":
    path = path.parent

logger.info(f"Path to project parent directory: '{path}'")
PROJECT_ROOT: Path = path


# Define relative paths
LOG_FILE_ROOT: Path = PROJECT_ROOT / "logs"
MODELS_DIRECTORY: Path = PROJECT_ROOT / "models"
DATASET_CONFIG_PATH: Path = PROJECT_ROOT / "config" / "data.yaml"
TEST_DATASET_DIRECTORY: Path = PROJECT_ROOT / "data" / "data_set" / "tomato-flower" / "test"
CLIENT_RESULTS_DIRECTORY: Path = PROJECT_ROOT / "results" / "remote-evaluation"


# Create relevant subdirectories if they do not already exist
LOG_FILE_ROOT.parent.mkdir(parents=True, exist_ok=True)
MODELS_DIRECTORY.parent.mkdir(parents=True, exist_ok=True)

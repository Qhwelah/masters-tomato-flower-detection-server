from pathlib import Path
import json
import logging
import re

import yaml

from .project_paths import DATASET_CONFIG_PATH, PROJECT_ROOT


logger = logging.getLogger(f"flower_classifier.{__name__}")

DEFAULT_LOCATION = PROJECT_ROOT / "config/YOLO26_config.json"


def format_config_string(config: dict) -> str:
    return json.dumps(config, indent=4)

def save_json_config(config: dict, file_path: str | Path = DEFAULT_LOCATION):
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "w") as f:
        json.dump(config, f, indent=2)
    logger.info(f"DONE! Saved config to {file_path}")


def load_json_config(file_path: str | Path = DEFAULT_LOCATION) -> dict:
    file_path = Path(file_path)
    with open(file_path, "r") as f:
        config = json.load(f)
    logger.info(f"DONE! Loaded config from {file_path}")
    logger.info(f"Loaded config set: \n{json.dumps(config, indent=4)}")
    return config


def load_class_names(path: str | Path = DATASET_CONFIG_PATH) -> list[str] | dict[int, str]:
    """Read the YOLO class names from the dataset configuration."""
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    names = config.get("names") if isinstance(config, dict) else None
    if isinstance(names, dict):
        if any(type(class_id) is not int or class_id < 0 for class_id in names):
            raise ValueError("The names mapping must use nonnegative integer class IDs.")
        values = names.values()
    elif isinstance(names, list):
        values = names
    else:
        raise ValueError("Expected names as a list or class-ID mapping.")
    if not values or any(not isinstance(name, str) or not name.strip() for name in values):
        raise ValueError("Expected at least one nonempty class name.")
    return names


def make_YOLO_config(file_path: str | Path = DEFAULT_LOCATION):
    """
    Creates a config file at the specified file path with only the YOLO config fields with values changed from default.

    All train_params that are NOT included in this object will take the default YOLO values.

    `model_cfg` and `run_name`, for example, will be assigned directly prior to training when a specific YOLO model and version is selected.

    Note, this does NOT include the manually-adjusted values later in the `flower_classifier.ipynb` file,
    only the settings that are changed by default for the most consistency across models/versions.
    """

    TRAIN_CONFIG = {
        "data_yaml": str(PROJECT_ROOT / "config/data.yaml"),
        "project_dir": str(PROJECT_ROOT / "runs"),
        "train_params": {
            "batch": -1,
            "device": -1,
            "pretrained": False,
        }
    }


    logger.info(f"Creating default config set at location '{file_path}'")
    try:
        file_path = Path(file_path)
        logger.info(f"Default config set: \n{json.dumps(TRAIN_CONFIG, indent=4)}")
        with open(file_path, 'w') as json_file:
            json.dump(TRAIN_CONFIG, json_file, indent=4)
        logger.info(f"Data successfully saved to {file_path}")
    except IOError as e:
        logger.info(f"Error saving file: {e}")


def get_highest_numbered_run(
        parent_path: str|Path,
        model_name: str
    ) -> int:
    """
    Helper function which gets the highest-number folder for this model in the runs subdirectory and returns it.
    """
    path = Path(parent_path)
    
    # Get all subdirectories in the location
    subdirs = [d for d in path.iterdir() if d.is_dir()]

    # Find the folder matching this model with the maximum numeric suffix
    this_model_run_nums: list[int] = [0]
    for subdir in subdirs:
        match = re.search(rf'{model_name}_(\d+)$', subdir.name)
        run_num = int(match.group(1)) if match else 0
        this_model_run_nums.append(run_num)

    return max(this_model_run_nums)
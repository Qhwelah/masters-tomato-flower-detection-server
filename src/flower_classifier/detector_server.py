from fastapi import FastAPI
from typing import List
import logging

from flower_classifier.config_IO import MODELS_DIRECTORY

logger = logging.getLogger(f"flower_classifier.{__name__}")
app = FastAPI()

# Load the specified model.pt file
@app.post("/load-yolo-model")
def post_mean(which_model: str):
    """
    If the model exists, initialize it and return the exact file name.
    """

    # find model
    file_name: str|None = None
    #file_name = get_model_from_name(which_model) 

    return {
        "model_found": True if file_name is not None else False,
        "model_file": file_name,
    }

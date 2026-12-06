import logging

from fastapi import FastAPI, HTTPException, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

from flower_classifier.detector_server import run_detection_on_image
import flower_classifier.state as state

logger = logging.getLogger(f"flower_classifier.{__name__}")
app = FastAPI()


@app.get(
    "/get-active-model",
    operation_id="get_active_model",
    summary="Returns the YOLO model currently active.",
    description=(
        "This server will only have one YOLO model active at a time. "
        "This API endpoint checks the current state of the server to see "
        "which one is active and returns its file name."
    )
)
def get_active_model():
    logger.info(f"active model: {state.active_model}")
    return {"active_model": state.active_model}


# Load the specified model.pt file
@app.post(
    "/load-yolo-model",
    operation_id="load_yolo_model",
    summary="Load specified YOLO model in the server.",
    description=(
        "Find the specified YOLO model on the server device, and load it "
        "and its respective weights into running memory. This prepares the "
        "server to classify images sent to it using other API endpoints. "
        "Returns the exact file name of the .pt file, if it was found. "
    )
)
def post_load_yolo_model(which_model: str):
    """
    If the model exists, initialize it and return the exact file name.
    """

    # find model
    file_name: str|None = None
    #active_model = get_model_from_name(which_model) 


    return {
        "model_found": True if file_name is not None else False,
        "model_file": file_name,
        "active_model": state.active_model
    }


@app.post(
    "/classify-image",
    operation_id="classify_image",
    summary="Run detection on an uploaded image.",
    description=(
        "Upload a file in the multipart form field 'image'. The response "
        "includes the detection result, inference latency, and active model."
    )
)
def post_classify_image(image: UploadFile):
    try:
        with Image.open(image.file) as uploaded_image:
            rgb_image = ImageOps.exif_transpose(uploaded_image).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(
            status_code=400, detail="Could not decode the uploaded image."
        ) from exc

    with rgb_image:
        detection_result, detection_latency = run_detection_on_image(rgb_image)

    return {
        "detection_result": detection_result,
        "inference_latency": detection_latency,
        "active_model": state.active_model
    }

import logging
from time import perf_counter

from fastapi import FastAPI, HTTPException, Request, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

from flower_classifier.evaluation_parameters import EvaluationParameters
import flower_classifier.state as state

from .load_model import get_active_model as retrieve_active_model
from .load_model import list_model_versions, load_model
from .run_detection import (
    NoModelLoadedError,
    UnsupportedModelTaskError,
    run_detection_on_image,
)

logger = logging.getLogger(f"flower_server.{__name__}")
app = FastAPI()


@app.middleware("http")
async def log_request(request: Request, call_next):
    method = request.method
    path = request.url.path
    logger.info("Received %s %r", method, path)
    started = perf_counter()
    response = await call_next(request)
    logger.debug(
        "Processed %s %r with status %d in %.3f ms",
        method,
        path,
        response.status_code,
        (perf_counter() - started) * 1000,
    )
    return response


@app.get("/health/cuda", summary="Run a CUDA smoke test.")
def check_cuda() -> dict[str, str]:
    """Execute a CUDA operation and read its result back on the host."""
    import torch

    try:
        if not torch.cuda.is_available():
            raise HTTPException(status_code=503, detail="CUDA is unavailable to PyTorch.")

        device = torch.device("cuda", torch.cuda.current_device())
        value = torch.ones(1, device=device)
        if (value + value).item() != 2:
            raise RuntimeError("CUDA smoke test returned an unexpected result.")
        return {"status": "ok", "device": str(device), "name": torch.cuda.get_device_name(device)}
    except RuntimeError as exc:
        logger.exception("CUDA smoke test failed")
        raise HTTPException(status_code=503, detail="CUDA smoke test failed. See server logs.") from exc


@app.get(
    "/model-versions",
    operation_id="list_model_versions",
    summary="List the YOLO model versions available on the server.",
    description="Each filename can be passed as which_model to POST /load-yolo-model.",
)
def get_model_versions() -> dict[str, list[str]]:
    return {"model_versions": list_model_versions()}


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
    return {"active_model": retrieve_active_model()}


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

    file_name = load_model(which_model)

    return {
        "model_found": file_name is not None,
        "model_file": file_name,
        "active_model": state.active_model
    }


@app.put("/evaluation-parameters", summary="Set prediction parameters for evaluation.")
def set_evaluation_parameters(parameters: EvaluationParameters) -> EvaluationParameters:
    """Replace the server-wide settings. Omitted fields use evaluation defaults."""
    with state.model_lock:
        state.evaluation_parameters = parameters
        return parameters


@app.post(
    "/classify-image",
    operation_id="classify_image",
    summary="Run detection on an uploaded image.",
    description=(
        "Upload a file in the multipart form field 'image'. The response "
        "includes detection boxes, YOLO detection TXT, the active model, evaluation "
        "parameters, and two timings in milliseconds. "
        "Inference latency comes from YOLO. Classification latency covers prediction "
        "and box conversion after the image has been decoded."
    )
)
def post_classify_image(image: UploadFile):
    logger.debug("Received image file %r for classification", image.filename)
    try:
        with Image.open(image.file) as uploaded_image:
            rgb_image = ImageOps.exif_transpose(uploaded_image).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        logger.debug("Could not decode image file %r (%s)", image.filename, type(exc).__name__)
        raise HTTPException(
            status_code=400, detail="Could not decode the uploaded image."
        ) from exc

    with rgb_image:
        try:
            result = run_detection_on_image(rgb_image)
        except NoModelLoadedError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except UnsupportedModelTaskError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    logger.debug(
        "Classified image file %r with model %r, returning %d detections "
        "(classification %.3f ms, inference %.3f ms)",
        image.filename,
        result.active_model,
        len(result.boxes),
        result.classification_latency_ms,
        result.inference_latency_ms,
    )
    return {
        "detection_result": result.boxes,
        "detection_txt": result.detection_txt,
        "evaluation_parameters": result.evaluation_parameters.model_dump(),
        "inference_latency": result.inference_latency_ms,
        "classification_latency": result.classification_latency_ms,
        "active_model": result.active_model,
        "inference_device": result.inference_device,
    }

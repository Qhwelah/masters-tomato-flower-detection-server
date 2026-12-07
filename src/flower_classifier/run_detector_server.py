import uvicorn

from flower_classifier.logging import setup_uvicorn_logger

HOST_PORT_NUM = 8000

def run_api():
    """
    Start the Flower Classifier FastAPI service.
    """
    setup_uvicorn_logger()

    uvicorn.run(
        "flower_classifier.detector_server.api:app",
        host="127.0.0.1",
        port=HOST_PORT_NUM,
        #reload=False,
        log_config=None,
    )

if __name__ == "__main__":
    run_api()
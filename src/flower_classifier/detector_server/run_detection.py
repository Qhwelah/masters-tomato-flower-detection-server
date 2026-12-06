from datetime import datetime
from PIL.Image import Image

def run_detection_on_image(target_image: Image) -> tuple[str, float]:

    start_time = datetime.now()

    a: int = 0

    for i in range(100):
        a += i

    end_time = datetime.now()

    detection_results: str = "some-flower-findings"
    inference_latency: float = end_time-start_time
    
    return detection_results, inference_latency

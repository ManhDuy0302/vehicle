import cv2
import numpy as np
import base64
from loguru import logger


def base64_2_img(data)  -> np.ndarray:
    data = base64.b64decode(data.encode('ascii'))
    array_px = np.frombuffer(data, np.uint8)
    f = cv2.imdecode(array_px, cv2.IMREAD_COLOR)
    return f


def img_2_base64(data) -> str:
    img_to_byte = cv2.imencode('.jpg', data)[1].tobytes()
    byte_to_base64 = base64.b64encode(img_to_byte)
    return byte_to_base64.decode('ascii')  # chuyển về string
    # return byte_to_base64


def set_logger(key=None):
    task = f"api_logger_{key}"
    api_logger = logger.bind(task=task)
    logger_file = f"resources/logs/api_logger_{key}_{{time:YYYY_MM_DD}}.log"
    api_logger.add(logger_file, rotation="00:00", retention="3 days", level="INFO",
                        filter=lambda record: record["extra"]["task"] == task)
    return api_logger

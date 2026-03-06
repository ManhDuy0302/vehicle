from fastapi.responses import JSONResponse
from loguru import logger
from ..util.common import base64_2_img
from ..models import DataRequest
from sources.controller.detect import DetectVehicle
from sources.controller.thread.thread_plate import ThreadPlate
from sources.controller.thread.thread_digit import ThreadDigit
from sources.controller.recognize.brand_recognize import BrandRecognizer


class APIController:
    def __init__(self):
        super().__init__()
        self.detect_vehicle = DetectVehicle()
        self.detect_plate = ThreadPlate()
        self.detect_digit = ThreadDigit()
        self.brand_recognizer = BrandRecognizer()
        self.api_logger = logger.bind(task="api")

    def _format_boxes(self, detections, include_type=False):
        boxes = []
        for det in detections:
            if len(det) < 5:
                continue
            x1, y1, x2, y2 = det[:4]
            conf_idx = 4
            if len(det) >= 6 and not isinstance(det[4], (int, float)):
                conf_idx = 5
            conf = det[conf_idx]
            type_plate = -1
            if include_type:
                if len(det) > conf_idx + 1 and isinstance(det[conf_idx + 1], (int, float)):
                    type_plate = int(det[conf_idx + 1])
                elif len(det) > 4 and isinstance(det[4], str):
                    type_plate = 0
            if not isinstance(conf, (int, float)):
                try:
                    conf = float(conf)
                except Exception:
                    conf = 0.0
            item = {
                "bbox": [int(x1), int(y1), int(x2), int(y2)],
                "confidence": float(conf),
            }
            if include_type:
                item["typePlate"] = type_plate
            boxes.append(item)
        return boxes

    async def detect_car(self, data: DataRequest):
        try:
            if not isinstance(data.image, str):
                return JSONResponse({"boxes": []})
            image = base64_2_img(data.image)
            detections = self.detect_vehicle.detect(image, class_filter=[0]) or []
            boxes = self._format_boxes(detections)
            return JSONResponse({"boxes": boxes})
        except Exception as e:
            self.api_logger.error(f"detect_car error: {e}")
            return JSONResponse({"boxes": []})

    async def detect_moto(self, data: DataRequest):
        try:
            if not isinstance(data.image, str):
                return JSONResponse({"boxes": []})
            image = base64_2_img(data.image)
            detections = self.detect_vehicle.detect(image, class_filter=[3]) or []
            boxes = self._format_boxes(detections)
            return JSONResponse({"boxes": boxes})
        except Exception as e:
            self.api_logger.error(f"detect_moto error: {e}")
            return JSONResponse({"boxes": []})

    async def detect_plate_api(self, data: DataRequest):
        try:
            if not isinstance(data.image, str):
                return JSONResponse({"plates": []})
            image = base64_2_img(data.image)
            detections = self.detect_plate.detect_plate(image) or []
            plates = self._format_boxes(detections, include_type=True)
            return JSONResponse({"plates": plates})
        except Exception as e:
            self.api_logger.error(f"detect_plate_api error: {e}")
            return JSONResponse({"plates": []})

    async def ocr_plate(self, data: DataRequest):
        try:
            if not isinstance(data.image, str):
                return JSONResponse({"text": "", "typePlate": -1, "confidence": 0.0})
            image = base64_2_img(data.image)
            text, type_plate, _, conf = self.detect_digit.reg_digit(image)
            return JSONResponse({"text": text, "typePlate": int(type_plate), "confidence": float(conf)})
        except Exception as e:
            self.api_logger.error(f"ocr_plate error: {e}")
            return JSONResponse({"text": "", "typePlate": -1, "confidence": 0.0})

    async def recognize_brand(self, data: DataRequest):
        try:
            if not isinstance(data.image, str):
                return JSONResponse({"brand": "unknow", "confidence": 0.0, "threshold": 0.0, "infer_ms": 0.0})
            image = base64_2_img(data.image)
            result = self.brand_recognizer.predict(image)
            return JSONResponse(result)
        except Exception as e:
            self.api_logger.error(f"recognize_brand error: {e}")
            try:
                threshold = float(self.brand_recognizer.config.THRESHOLD)
            except Exception:
                threshold = 0.0
            return JSONResponse({"brand": "unknow", "confidence": 0.0, "threshold": threshold, "infer_ms": 0.0})


api_controller = APIController()

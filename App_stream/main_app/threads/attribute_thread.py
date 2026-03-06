import cv2
import base64
import requests
from queue import Queue
from concurrent.futures import ThreadPoolExecutor
from threading import Thread
import torch
from torchvision import transforms
from PIL import Image


class AttributeThread:
    def __init__(self, detect_queue, config, queue_size=3):
        self.detect_queue = detect_queue
        self.config = config
        self.queue = Queue(maxsize=queue_size)
        self.running = True
        self.executor = ThreadPoolExecutor(max_workers=4)
        self.brand_model = None
        self.transform = None
        self.class_names = []
        self.device = None
        self.vehicle_cache = {}
        self._thread = None

    def setup_brand_model(self):
        if self.config.brand_device.lower() == "cpu":
            self.device = torch.device("cpu")
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        checkpoint = torch.load(self.config.brand_weight, map_location=self.device, weights_only=False)
        self.brand_model = checkpoint["model"]
        self.brand_model.eval()
        self.class_names = checkpoint.get("class_names", [])

        transform_info = checkpoint.get("transform_info", {}) or {}
        image_size = transform_info.get("image_size", 224)
        mean = transform_info.get("normalize_mean", [0.485, 0.456, 0.406])
        std = transform_info.get("normalize_std", [0.229, 0.224, 0.225])

        self.transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])

    def predict_brand(self, crop):
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        tensor = self.transform(img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            output = self.brand_model(tensor)
            prob = torch.softmax(output, dim=1)
            conf, pred = torch.max(prob, 1)

        conf_f = float(conf.item())
        pred_idx = int(pred.item())

        if conf_f < self.config.brand_threshold:
            return self.config.brand_unknown_label, conf_f

        label = self.class_names[pred_idx] if 0 <= pred_idx < len(self.class_names) else ""
        return label, conf_f

    def detect_plate_api(self, vehicle_crop):
        try:
            _, buffer = cv2.imencode(".jpg", vehicle_crop)
            img_base64 = base64.b64encode(buffer).decode("utf-8")

            response = requests.post(
                f"{self.config.api_url}/detect/plate",
                json={"image": img_base64},
                timeout=10
            )

            if response.status_code == 200:
                return response.json()
        except Exception:
            pass
        return None

    def ocr_plate_api(self, plate_crop):
        try:
            _, buffer = cv2.imencode(".jpg", plate_crop)
            img_base64 = base64.b64encode(buffer).decode("utf-8")

            response = requests.post(
                f"{self.config.api_url}/ocr/plate",
                json={"image": img_base64},
                timeout=10
            )

            if response.status_code == 200:
                return response.json()
        except Exception:
            pass
        return None

    def process_vehicle(self, frame, vehicle):
        x1, y1, x2, y2 = vehicle["bbox"]
        track_id = vehicle.get("track_id", -1)

        if track_id != -1 and track_id in self.vehicle_cache:
            cached = self.vehicle_cache[track_id]
            vehicle["brand"] = cached.get("brand", "")
            vehicle["brand_conf"] = cached.get("brand_conf", 0)
            vehicle["plate_text"] = cached.get("plate_text", "")
            vehicle["plate_conf"] = cached.get("plate_conf", 0)
            return vehicle

        if not vehicle.get("in_polygon"):
            return vehicle
        if not vehicle.get("first_in_polygon"):
            return vehicle

        vehicle_crop = frame[y1:y2, x1:x2]

        if vehicle_crop.size == 0:
            return vehicle

        brand = ""
        brand_conf = 0
        if vehicle["class_name"] == "car" and self.brand_model is not None:
            brand, brand_conf = self.predict_brand(vehicle_crop)

        plate_res = self.detect_plate_api(vehicle_crop)
        plate_text = ""
        plate_conf = 0.0

        if plate_res and "plates" in plate_res:
            for plate in plate_res["plates"]:
                bbox = plate.get("bbox")
                if not bbox:
                    continue

                px1, py1, px2, py2 = map(int, bbox)

                if px2 <= px1 or py2 <= py1:
                    continue

                px1 = max(0, min(px1, vehicle_crop.shape[1] - 1))
                py1 = max(0, min(py1, vehicle_crop.shape[0] - 1))
                px2 = max(px1 + 1, min(px2, vehicle_crop.shape[1]))
                py2 = max(py1 + 1, min(py2, vehicle_crop.shape[0]))

                plate_crop = vehicle_crop[py1:py2, px1:px2]
                if plate_crop.size == 0:
                    continue

                ocr_res = self.ocr_plate_api(plate_crop)
                if ocr_res:
                    text = ocr_res.get("text", "")
                    conf = ocr_res.get("confidence", 0)

                    if text:
                        plate_text = text
                        plate_conf = conf
                        break

        vehicle["brand"] = brand
        vehicle["brand_conf"] = brand_conf
        vehicle["plate_text"] = plate_text
        vehicle["plate_conf"] = plate_conf

        if track_id != -1:
            self.vehicle_cache[track_id] = {
                "brand": brand,
                "brand_conf": brand_conf,
                "plate_text": plate_text,
                "plate_conf": plate_conf,
            }
        return vehicle

    def run(self):
        self.setup_brand_model()

        try:
            while self.running:
                try:
                    packet = self.detect_queue.get(timeout=0.1)
                except Exception:
                    continue

                frame = packet["frame"]
                timestamp = packet["timestamp"]
                vehicles = packet["vehicles"]

                futures = []
                for v in vehicles:
                    if not self.running:
                        break
                    futures.append(self.executor.submit(self.process_vehicle, frame.copy(), v.copy()))

                processed_vehicles = []
                for future in futures:
                    try:
                        result = future.result(timeout=3)
                        processed_vehicles.append(result)
                    except Exception:
                        pass

                if self.queue.full():
                    try:
                        self.queue.get_nowait()
                    except Exception:
                        pass

                self.queue.put({
                    "frame": frame,
                    "timestamp": timestamp,
                    "vehicles": processed_vehicles
                })
        finally:
            self.executor.shutdown(wait=False)

    def start(self):
        self._thread = Thread(target=self.run, daemon=True)
        self._thread.start()

    def stop(self):
        self.running = False
        if self._thread:
            self._thread.join(timeout=5)

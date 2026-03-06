import os
import sys
import cv2
import numpy as np
from queue import Queue
from threading import Thread
import torch
import pathlib


class DetectionThread:
    def __init__(self, capture_queue, config, queue_size=3):
        self.capture_queue = capture_queue
        self.config = config
        self.queue = Queue(maxsize=queue_size)
        self.running = True
        self.frame_count = 0
        self.cached_vehicles = []
        self.model = None
        self.next_track_id = 1
        self.tracks = {}
        self.polygon = np.array(config.polygon, dtype=np.int32)
        if self.polygon.size >= 6 and self.polygon.ndim == 2:
            self.polygon = self.polygon.reshape((-1, 1, 2))
        self._thread = None

    def setup_model(self):
        if os.name == "nt":
            try:
                pathlib.PosixPath = pathlib.WindowsPath
            except Exception:
                pass

        yolov5_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "yolov5"
        )
        if yolov5_dir not in sys.path:
            sys.path.insert(0, yolov5_dir)

        from models.experimental import attempt_load
        from models.common import AutoShape

        device_str = self.config.vehicle_device
        if device_str.isdigit():
            device_str = f"cuda:{device_str}"

        model = attempt_load(self.config.vehicle_weight, device=device_str)
        self.model = AutoShape(model)
        self.model.conf = self.config.vehicle_conf
        self.model.imgsz = self.config.vehicle_imgsz
        self.class_names = self.config.vehicle_class_names

    @staticmethod
    def iou(b1, b2):
        x1 = max(b1[0], b2[0])
        y1 = max(b1[1], b2[1])
        x2 = min(b1[2], b2[2])
        y2 = min(b1[3], b2[3])
        iw = max(0, x2 - x1)
        ih = max(0, y2 - y1)
        inter = iw * ih
        if inter <= 0:
            return 0.0
        a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
        a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
        return inter / float(a1 + a2 - inter)

    def is_in_polygon(self, bbox):
        if self.polygon.size < 6:
            return False
        poly = self.polygon
        if poly.ndim == 2:
            poly = poly.reshape((-1, 1, 2))

        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        top_center = (cx, y1)
        bottom_center = (cx, y2)
        center = (cx, cy)

        in_center = cv2.pointPolygonTest(poly, center, False) >= 0
        in_top = cv2.pointPolygonTest(poly, top_center, False) >= 0
        in_bottom = cv2.pointPolygonTest(poly, bottom_center, False) >= 0

        return in_center and in_top and in_bottom

    def run(self):
        self.setup_model()

        while self.running:
            try:
                packet = self.capture_queue.get(timeout=0.1)
            except Exception:
                continue

            frame = packet["frame"]
            timestamp = packet["timestamp"]

            if self.frame_count % self.config.detect_interval == 0:
                results = self.model(frame)

                detections = []
                if hasattr(results, "xyxy") and len(results.xyxy):
                    det = results.xyxy[0].cpu().numpy()
                    for d in det:
                        x1, y1, x2, y2, conf, cls = d
                        conf = float(conf)
                        cls = int(cls)
                        if conf < self.config.vehicle_conf:
                            continue
                        if self.config.vehicle_classes and cls not in self.config.vehicle_classes:
                            continue
                        detections.append({
                            "bbox": [int(x1), int(y1), int(x2), int(y2)],
                            "class_id": cls,
                            "class_name": self.class_names.get(cls, "unknown"),
                            "conf": conf,
                        })

                vehicles = []
                new_tracks = {}
                for det in detections:
                    bbox = det["bbox"]
                    best_id = -1
                    best_iou = 0.0
                    for tid, t in self.tracks.items():
                        if t["class_id"] != det["class_id"]:
                            continue
                        iou_val = self.iou(bbox, t["bbox"])
                        if iou_val > 0.3 and iou_val > best_iou:
                            best_iou = iou_val
                            best_id = tid
                    if best_id == -1:
                        track_id = self.next_track_id
                        self.next_track_id += 1
                        entered = False
                    else:
                        track_id = best_id
                        entered = self.tracks[track_id].get("entered", False)
                    in_polygon = self.is_in_polygon(bbox)
                    first_in_polygon = False
                    if in_polygon and not entered:
                        first_in_polygon = True
                        entered = True
                    new_tracks[track_id] = {
                        "bbox": bbox,
                        "class_id": det["class_id"],
                        "class_name": det["class_name"],
                        "conf": det["conf"],
                        "last_seen": self.frame_count,
                        "entered": entered,
                    }
                    vehicles.append({
                        "bbox": bbox,
                        "track_id": track_id,
                        "class_id": det["class_id"],
                        "class_name": det["class_name"],
                        "conf": det["conf"],
                        "in_polygon": in_polygon,
                        "first_in_polygon": first_in_polygon,
                    })

                self.tracks = new_tracks
                self.cached_vehicles = vehicles

            self.frame_count += 1

            if self.queue.full():
                try:
                    self.queue.get_nowait()
                except Exception:
                    pass

            self.queue.put({
                "frame": frame,
                "timestamp": timestamp,
                "vehicles": self.cached_vehicles,
            })

    def start(self):
        self._thread = Thread(target=self.run, daemon=True)
        self._thread.start()

    def stop(self):
        self.running = False
        if self._thread:
            self._thread.join(timeout=5)

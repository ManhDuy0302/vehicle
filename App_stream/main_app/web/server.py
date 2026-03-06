import os
import cv2
import yaml
import base64
import time
import numpy as np
from datetime import datetime
from threading import Thread, Lock
from flask import Flask, render_template
from flask_socketio import SocketIO, emit

TEMPLATE_DIR = os.path.join(os.path.dirname(__file__), "templates")
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")

app = Flask(__name__, template_folder=TEMPLATE_DIR, static_folder=STATIC_DIR)
app.config["SECRET_KEY"] = "vehicle-monitor"
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

history_lock = Lock()
history_list = []
MAX_HISTORY = 200

# ── Config file path (for saving polygon) ──
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONFIG_PATH = os.path.join(ROOT, "resources", "config.yaml")


class WebRenderer:
    def __init__(self, render_queue, polygon, stream_size=(1280, 720)):
        self.render_queue = render_queue
        self.stream_size = stream_size
        self._polygon_lock = Lock()
        self.set_polygon(polygon)
        self.running = False
        self.thread = None
        self.track_index = set()

    def set_polygon(self, polygon):
        with self._polygon_lock:
            self._raw_polygon = polygon  # list of [x, y]
            arr = np.array(polygon, dtype=np.int32)
            if arr.size >= 6 and arr.ndim == 2:
                arr = arr.reshape((-1, 1, 2))
            self.polygon = arr

    def get_polygon(self):
        with self._polygon_lock:
            return list(self._raw_polygon)

    def is_in_polygon(self, bbox):
        with self._polygon_lock:
            if self.polygon.size < 6:
                return False
            poly = self.polygon
            if poly.ndim == 2:
                poly = poly.reshape((-1, 1, 2))
        cx = (bbox[0] + bbox[2]) // 2
        cy = (bbox[1] + bbox[3]) // 2
        return cv2.pointPolygonTest(poly, (cx, cy), False) >= 0

    def draw_frame(self, frame, vehicles):
        with self._polygon_lock:
            polygon = self.polygon
        if polygon.size >= 6:
            poly = polygon
            if poly.ndim == 3:
                poly = poly.reshape((-1, 2))
            overlay = frame.copy()
            cv2.fillPoly(overlay, [poly], (0, 255, 0, 30))
            cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
            cv2.polylines(frame, [poly], True, (0, 255, 0), 2)

        for v in vehicles:
            if not self.is_in_polygon(v["bbox"]):
                continue
            x1, y1, x2, y2 = v["bbox"]
            class_name = v.get("class_name", "")
            conf = v.get("conf", 0)
            brand = v.get("brand", "")
            plate_text = v.get("plate_text", "")

            color = (0, 200, 255)
            if class_name == "car":
                color = (255, 140, 0)
            elif class_name == "motorbike":
                color = (0, 200, 100)
            elif class_name == "truck":
                color = (100, 100, 255)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            label = f"{class_name} {conf:.0%}"
            if brand and brand != "unknow":
                label += f" | {brand}"

            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 8, y1), color, -1)
            cv2.putText(frame, label, (x1 + 4, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

            if plate_text:
                plate_label = plate_text
                (pw, ph), _ = cv2.getTextSize(plate_label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(frame, (x1, y2), (x1 + pw + 8, y2 + ph + 10), (0, 0, 0), -1)
                cv2.putText(frame, plate_label, (x1 + 4, y2 + ph + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)

        return frame

    def crop_vehicle(self, frame, bbox):
        x1, y1, x2, y2 = bbox
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return ""
        crop = cv2.resize(crop, (160, 100))
        _, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 70])
        return base64.b64encode(buf).decode("utf-8")

    def loop(self):
        while self.running:
            try:
                packet = self.render_queue.get(timeout=0.1)
            except Exception:
                continue

            frame = packet["frame"]
            vehicles = packet["vehicles"]
            orig = frame.copy()
            frame = self.draw_frame(frame, vehicles)

            _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
            frame_b64 = base64.b64encode(buf).decode("utf-8")
            socketio.emit("frame", {"image": frame_b64})

            for v in vehicles:
                track_id = v.get("track_id", -1)
                if track_id == -1 or not v.get("in_polygon"):
                    continue
                if track_id in self.track_index:
                    continue

                plate = v.get("plate_text", "")
                brand = v.get("brand", "")
                class_name = v.get("class_name", "")
                if not plate and not brand and not class_name:
                    continue

                thumb = self.crop_vehicle(orig, v["bbox"])
                entry = {
                    "id": track_id,
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "date": datetime.now().strftime("%d/%m/%Y"),
                    "class_name": class_name,
                    "brand": brand if brand and brand != "unknow" else "",
                    "plate": plate,
                    "conf": round(v.get("conf", 0) * 100),
                    "thumb": thumb,
                }

                self.track_index.add(track_id)
                with history_lock:
                    history_list.insert(0, entry)
                    if len(history_list) > MAX_HISTORY:
                        history_list.pop()

                socketio.emit("detection", entry)

    def start(self):
        self.running = True
        self.thread = Thread(target=self.loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False


# Module-level reference so socket handlers can access it
_renderer = None


@app.route("/")
def index():
    return render_template("index.html")


@socketio.on("connect")
def on_connect():
    with history_lock:
        for entry in history_list:
            socketio.emit("detection", entry)
    # Send current polygon data upon connection
    if _renderer:
        emit("polygon_data", {
            "polygon": _renderer.get_polygon(),
            "stream_size": list(_renderer.stream_size),
        })


@socketio.on("get_polygon")
def on_get_polygon():
    if _renderer:
        emit("polygon_data", {
            "polygon": _renderer.get_polygon(),
            "stream_size": list(_renderer.stream_size),
        })


@socketio.on("save_polygon")
def on_save_polygon(data):
    """Save the polygon drawn by the user.
    data = { polygon: [[x,y], [x,y], ...] }  (pixel coordinates)
    """
    try:
        polygon = data.get("polygon", [])
        if not polygon or len(polygon) < 3:
            emit("polygon_saved", {"success": False, "error": "Cần ít nhất 3 điểm"})
            return

        # Validate: each point must be [int, int]
        clean = []
        for pt in polygon:
            clean.append([int(pt[0]), int(pt[1])])

        # Update the running renderer
        if _renderer:
            _renderer.set_polygon(clean)

        # Persist to config.yaml
        _save_polygon_to_config(clean)

        emit("polygon_saved", {"success": True})
        # Broadcast updated polygon to all clients
        socketio.emit("polygon_data", {
            "polygon": clean,
            "stream_size": list(_renderer.stream_size) if _renderer else [1280, 720],
        })

    except Exception as e:
        emit("polygon_saved", {"success": False, "error": str(e)})


def _save_polygon_to_config(polygon):
    """Write the polygon back to config.yaml while preserving other fields."""
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

        cfg["POLYGON"] = polygon

        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            yaml.dump(cfg, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
    except Exception as e:
        print(f"[WARN] Failed to save polygon to config: {e}")


def run_web(render_queue, polygon, host="0.0.0.0", port=5555):
    global _renderer
    from main_app.config import config

    stream_size = getattr(config, "stream_size", (1280, 720))
    _renderer = WebRenderer(render_queue, polygon, stream_size)
    _renderer.start()
    socketio.run(app, host=host, port=port, allow_unsafe_werkzeug=True)
    _renderer.stop()

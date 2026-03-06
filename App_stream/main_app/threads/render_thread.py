import cv2
import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtGui import QImage

class RenderThread(QThread):
    frame_ready = pyqtSignal(QImage, QImage, list)
    
    def __init__(self, render_queue, polygon):
        super().__init__()
        self.render_queue = render_queue
        self.polygon = np.array(polygon, dtype=np.int32)
        if self.polygon.size >= 6 and self.polygon.ndim == 2:
            self.polygon = self.polygon.reshape((-1, 1, 2))
        self.running = True
    
    def is_in_polygon(self, bbox):
        if self.polygon.size < 6:
            return False
        poly = self.polygon
        if poly.ndim == 2:
            poly = poly.reshape((-1, 1, 2))
        cx = (bbox[0] + bbox[2]) // 2
        cy = (bbox[1] + bbox[3]) // 2
        return cv2.pointPolygonTest(poly, (cx, cy), False) >= 0

    def draw_frame(self, frame, vehicles):
        for v in vehicles:
            if not self.is_in_polygon(v["bbox"]):
                continue
            x1, y1, x2, y2 = v["bbox"]
            class_name = v.get("class_name", "")
            conf = v.get("conf", 0)
            brand = v.get("brand", "")
            plate_text = v.get("plate_text", "")
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            
            label = f"{class_name} {conf:.2f}"
            if brand:
                label += f" | {brand}"
            
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), (255, 0, 0), -1)
            cv2.putText(frame, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            if plate_text:
                plate_label = f"Plate: {plate_text}"
                (pw, ph), _ = cv2.getTextSize(plate_label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(frame, (x1, y2), (x1 + pw + 4, y2 + ph + 8), (0, 255, 255), -1)
                cv2.putText(frame, plate_label, (x1 + 2, y2 + ph + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        
        return frame
    
    def run(self):
        while self.running:
            try:
                packet = self.render_queue.get(timeout=0.1)
            except:
                continue
            
            frame = packet["frame"]
            vehicles = packet["vehicles"]

            orig = frame.copy()
            frame = self.draw_frame(frame, vehicles)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            bytes_per_line = ch * w
            qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)

            rgb_orig = cv2.cvtColor(orig, cv2.COLOR_BGR2RGB)
            ho, wo, cho = rgb_orig.shape
            bytes_per_line_o = cho * wo
            qimg_orig = QImage(rgb_orig.data, wo, ho, bytes_per_line_o, QImage.Format_RGB888)

            self.frame_ready.emit(qimg.copy(), qimg_orig.copy(), vehicles)
    
    def stop(self):
        self.running = False
        self.wait()

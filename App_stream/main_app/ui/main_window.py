from PyQt5.QtWidgets import QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QListWidget, QListWidgetItem
from PyQt5.QtCore import Qt, pyqtSignal, QPoint, QSize
from PyQt5.QtGui import QPixmap, QPainter, QPen, QColor, QPolygon, QIcon

class VideoLabel(QLabel):
    polygon_finished = pyqtSignal(list)
    
    def __init__(self, base_size):
        super().__init__()
        self.base_size = base_size
        self.drawing_mode = False
        self.points_normalized = []
        self.polygon_normalized = []
        self.setMouseTracking(True)
    
    def start_drawing(self):
        self.drawing_mode = True
        self.points_normalized = []
        self.polygon_normalized = []
        self.setCursor(Qt.CrossCursor)
        self.update()
    
    def stop_drawing(self):
        self.drawing_mode = False
        self.setCursor(Qt.ArrowCursor)
    
    def set_polygon(self, polygon_normalized):
        self.polygon_normalized = polygon_normalized
        self.update()
    
    def get_scale(self):
        w = self.width()
        h = self.height()
        return w / self.base_size[0], h / self.base_size[1]
    
    def to_normalized(self, x, y):
        sx, sy = self.get_scale()
        return x / self.base_size[0] / sx, y / self.base_size[1] / sy
    
    def from_normalized(self, nx, ny):
        sx, sy = self.get_scale()
        return int(nx * self.base_size[0] * sx), int(ny * self.base_size[1] * sy)
    
    def mousePressEvent(self, event):
        if not self.drawing_mode:
            return
        
        if event.button() == Qt.LeftButton:
            pos = event.pos()
            nx, ny = self.to_normalized(pos.x(), pos.y())
            self.points_normalized.append([nx, ny])
            self.update()
        elif event.button() == Qt.RightButton:
            if len(self.points_normalized) >= 3:
                self.polygon_normalized = self.points_normalized.copy()
                abs_polygon = []
                for nx, ny in self.polygon_normalized:
                    abs_polygon.append([int(nx * self.base_size[0]), int(ny * self.base_size[1])])
                self.polygon_finished.emit(abs_polygon)
            self.stop_drawing()
    
    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        
        if self.polygon_normalized and len(self.polygon_normalized) >= 3:
            pen = QPen(QColor(0, 255, 0), 2)
            painter.setPen(pen)
            qpoints = []
            for nx, ny in self.polygon_normalized:
                x, y = self.from_normalized(nx, ny)
                qpoints.append(QPoint(x, y))
            painter.drawPolygon(QPolygon(qpoints))
        
        if self.drawing_mode and self.points_normalized:
            pen = QPen(QColor(255, 0, 0), 2)
            painter.setPen(pen)
            for i, (nx, ny) in enumerate(self.points_normalized):
                x, y = self.from_normalized(nx, ny)
                painter.drawEllipse(QPoint(x, y), 5, 5)
                if i > 0:
                    px, py = self.from_normalized(self.points_normalized[i-1][0], self.points_normalized[i-1][1])
                    painter.drawLine(QPoint(px, py), QPoint(x, y))

class VehicleItemWidget(QWidget):
    def __init__(self, pixmap, class_name, plate, brand, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        
        # Image
        self.img_label = QLabel()
        self.img_label.setPixmap(pixmap)
        self.img_label.setFixedSize(120, 80)
        self.img_label.setScaledContents(True)
        self.img_label.setStyleSheet("border: 1px solid #ddd; border-radius: 4px;")
        layout.addWidget(self.img_label)
        
        # Info
        info_layout = QVBoxLayout()
        info_layout.setSpacing(2)
        
        # Plate (Prominent)
        lbl_plate = QLabel(plate if plate else "---")
        lbl_plate.setStyleSheet("font-weight: bold; font-size: 14px; color: #d32f2f;")
        info_layout.addWidget(lbl_plate)

        # Class Name
        lbl_class = QLabel(f"Loại: {class_name}")
        lbl_class.setStyleSheet("color: #333; font-size: 12px;")
        info_layout.addWidget(lbl_class)
        
        # Brand
        brand_text = brand if brand else "---"
        lbl_brand = QLabel(f"Hãng: {brand_text}")
        lbl_brand.setStyleSheet("color: #555; font-size: 12px;")
        info_layout.addWidget(lbl_brand)
        
        info_layout.addStretch()
        layout.addLayout(info_layout)
        
        self.setLayout(layout)

class MainWindow(QMainWindow):
    polygon_updated = pyqtSignal(list)
    
    def __init__(self, stream_size):
        super().__init__()
        self.stream_size = stream_size
        self.history = []
        self.track_index = {}
        self.setup_ui()
    
    def setup_ui(self):
        self.setWindowTitle("Vehicle Stream")
        self.setGeometry(100, 100, self.stream_size[0] + 400, self.stream_size[1] + 50)
        
        central = QWidget()
        self.setCentralWidget(central)
        
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        left_layout = QVBoxLayout()
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(0)
        
        self.video_label = VideoLabel(self.stream_size)
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet("background-color: black;")
        self.video_label.setMinimumSize(self.stream_size[0], self.stream_size[1])
        self.video_label.polygon_finished.connect(self.on_polygon_finished)
        left_layout.addWidget(self.video_label)
        
        btn_layout = QHBoxLayout()
        self.btn_draw = QPushButton("Draw Polygon")
        self.btn_draw.clicked.connect(self.start_draw_polygon)
        btn_layout.addWidget(self.btn_draw)
        self.btn_clear = QPushButton("Clear Polygon")
        self.btn_clear.clicked.connect(self.clear_polygon)
        btn_layout.addWidget(self.btn_clear)
        left_layout.addLayout(btn_layout)

        right_layout = QVBoxLayout()
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)
        
        # Header for list
        header_label = QLabel("DANH SÁCH XE")
        header_label.setAlignment(Qt.AlignCenter)
        header_label.setStyleSheet("background-color: #eee; padding: 10px; font-weight: bold; font-size: 14px; border-bottom: 1px solid #ccc;")
        right_layout.addWidget(header_label)

        self.vehicle_list = QListWidget()
        self.vehicle_list.setStyleSheet(
            "QListWidget { background-color: #f9f9f9; border: none; }"
            "QListWidget::item { border-bottom: 1px solid #e0e0e0; }"
            "QListWidget::item:selected { background-color: #e3f2fd; }"
        )
        self.vehicle_list.setSelectionMode(QListWidget.NoSelection)
        right_layout.addWidget(self.vehicle_list)

        main_layout.addLayout(left_layout, stretch=3)
        main_layout.addLayout(right_layout, stretch=2)
    
    def start_draw_polygon(self):
        self.video_label.start_drawing()
        self.btn_draw.setText("Drawing... (Right-click to finish)")
    
    def clear_polygon(self):
        self.video_label.polygon_normalized = []
        self.video_label.points_normalized = []
        self.video_label.update()
        self.polygon_updated.emit([])
    
    def on_polygon_finished(self, polygon):
        self.btn_draw.setText("Draw Polygon")
        self.polygon_updated.emit(polygon)
    
    def update_frame(self, qimg_drawn, qimg_orig, vehicles):
        pixmap = QPixmap.fromImage(qimg_drawn)
        self.video_label.setPixmap(pixmap.scaled(
            self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        ))
        
        for v in vehicles:
            track_id = v.get("track_id", -1)
            if track_id == -1:
                continue
            if not v.get("in_polygon"):
                continue
            
            if track_id in self.track_index:
                continue
            
            plate = v.get("plate_text", "")
            brand = v.get("brand", "")
            class_name = v.get("class_name", "")
            
            if not plate and not brand and not class_name:
                continue
            
            x1, y1, x2, y2 = v["bbox"]
            w = max(1, x2 - x1)
            h = max(1, y2 - y1)
            
            crop = qimg_orig.copy(x1, y1, w, h)
            icon_pixmap = QPixmap.fromImage(crop).scaled(
                120, 80, Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
            
            # Create Custom Widget
            widget = VehicleItemWidget(icon_pixmap, class_name, plate, brand)
            
            item = QListWidgetItem()
            item.setSizeHint(widget.sizeHint())
            
            self.vehicle_list.insertItem(0, item)
            self.vehicle_list.setItemWidget(item, widget)
            
            self.track_index[track_id] = item
            
            # Keep list size manageable
            if self.vehicle_list.count() > 50:
                last_item = self.vehicle_list.takeItem(self.vehicle_list.count() - 1)
                del last_item
    
    def closeEvent(self, event):
        event.accept()

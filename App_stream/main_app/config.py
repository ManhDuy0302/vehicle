import os
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def load_yaml(filename):
    with open(os.path.join(ROOT, "resources", filename), "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

class Config:
    def __init__(self):
        self._config = load_yaml("config.yaml")
        self._vehicle = load_yaml("vehicle.yaml")
        self._brand = load_yaml("brand.yaml")
    
    @property
    def camera_url(self):
        return self._config["CAMERA"][0]
    
    @property
    def stream_size(self):
        return tuple(self._config["STREAM_SIZE"])
    
    @property
    def polygon(self):
        return self._config["POLYGON"]
    
    @property
    def detect_interval(self):
        return self._config["DETECT_INTERVAL"]
    
    @property
    def queue_size(self):
        return self._config["QUEUE_SIZE"]
    
    @property
    def api_url(self):
        return self._config["API_URL"]
    
    @property
    def vehicle_weight(self):
        return self._vehicle["WEIGHT"]
    
    @property
    def vehicle_classes(self):
        return self._vehicle["CLASSES"]
    
    @property
    def vehicle_conf(self):
        return self._vehicle["CONF"]
    
    @property
    def vehicle_imgsz(self):
        return self._vehicle["IMGSZ"]
    
    @property
    def vehicle_device(self):
        return self._vehicle["DEVICE"]
    
    @property
    def vehicle_class_names(self):
        return self._vehicle["CLASS_NAMES"]
    
    @property
    def brand_weight(self):
        return self._brand["WEIGHT"]
    
    @property
    def brand_device(self):
        return self._brand["DEVICE"]
    
    @property
    def brand_threshold(self):
        return self._brand["THRESHOLD"]
    
    @property
    def brand_unknown_label(self):
        return self._brand["UNKNOWN_LABEL"]

config = Config()

from ...yolov5.detect import Detection
from ...config import ROOT
from sources.models import PlateConfig
import cv2
import numpy as np


class ThreadPlate():
    def __init__(self):
        super().__init__()
    
        self.__detect_plate = Detection(dnn=False)
        self.plate_config = PlateConfig()
        self.setup_plate()

    def setup_plate(self):
        weight = f'{ROOT}/{self.plate_config.WEIGHT}'
        classes = self.plate_config.CLASSES
        conf = self.plate_config.CONF
        imgsz = self.plate_config.IMGSZ
        device = self.plate_config.DEVICE
        
        self.__detect_plate.setup_model(weight, classes, conf, imgsz, device)
        print('*** Done Setup Detect Plate Model ***')
    
    def detect_plate(self, image):
        try:
            results = self.__detect_plate.detect(image)
            return results
        except Exception as e:
            print("Error code in Thread Plate - def detect plate")
            print(e)
            return []
    


from sources.controller.thread.thread_digit import ThreadDigit
from sources.models import DigitResponse
from sources.config import ROOT

class Recognize:
    def __init__(self):
        super().__init__()

        self.detect_digit = ThreadDigit()
    
    def recognize_plate(self, image, camera_id=0):
        pl_text, type_plate, img_bs64 = self.detect_digit.reg_digit(image)
        if len(pl_text):
            return DigitResponse(cameraId=camera_id, plateText=pl_text, typePlate=type_plate, status=200)
        return DigitResponse(cameraId=camera_id, plateText='', typePlate=-1, status=200)
        


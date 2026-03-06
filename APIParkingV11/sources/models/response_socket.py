import os
import cv2
from datetime import datetime
from typing import Tuple, List, Optional
from dataclasses import dataclass


@dataclass
class SocketResponse:
    camera_id: int
    plate_text: str
    plate_relative_path: Optional[str] = None
    image_relative_path: Optional[str] = None
    overview_relative_path: Optional[str] = None
    video_relative_path: Optional[str] = None
    # status: int
    
    def __post_init__(self):
        self.date_created = datetime.now().strftime("%Y-%m-%d")
        self.time_created = datetime.now().strftime("%H:%M:%S")
        self.date_time = self.date_created + "_" + self.time_created
        self.date_time = self.date_time.replace(":", "-")
    
    def get_and_save_relative_path(self, root, plate_text, image_plate, image_full, image_overview, param):
        save_root = os.path.join(root, str(
            self.camera_id), self.date_created, "app_images", param)
        try:
            os.makedirs(save_root, exist_ok=True)
        except Exception as e:
            print(e)
        
        if not len(plate_text):
            plate_text = "unk"
        
        if image_full is not None:
            self.image_relative_path = os.path.join(str(
                self.camera_id), self.date_created, "app_images", param, f"{self.plate_text}_{self.date_time}_full.jpg")
            save_image_path = os.path.join(save_root, f"{self.plate_text}_{self.date_time}_full.jpg")
            cv2.imwrite(save_image_path, image_full)
            print("Saved image to: ", save_image_path)
        else:
            self.image_relative_path = ""
        
        if image_plate is not None:
            self.plate_relative_path = os.path.join(str(
                self.camera_id), self.date_created, "app_images", param, f"{self.plate_text}_{self.date_time}_plate.jpg")
            save_plate_path = os.path.join(save_root, f"{self.plate_text}_{self.date_time}_plate.jpg")
            cv2.imwrite(save_plate_path, image_plate)
            print("Saved plate image to: ", save_plate_path)
        else:
            self.plate_relative_path = ""
            
        if image_overview is not None:
            self.overview_relative_path = os.path.join(str(
                self.camera_id), self.date_created, "app_images", param, f"{self.plate_text}_{self.date_time}_overview.jpg")
            save_overview_path = os.path.join(save_root, f"{self.plate_text}_{self.date_time}_overview.jpg")
            cv2.imwrite(save_overview_path, image_overview)
            print("Saved overview image to: ", save_overview_path)
        else:
            self.overview_relative_path = ""
        
    def _response(self):
        return { 
            "client_id": 1,
            "data":
                {
                    "type": 1,

                    "result":
                        [
                            {
                                "camId": str(self.camera_id),
                                "Type": int(0),
                                "personIdCode": "",
                                "imageFace": "",
                                "plate": str(self.plate_text),
                                "imagePlateUrl": str(self.plate_relative_path),
                                "fullImageUrl": str(self.image_relative_path),
                                "overviewImageUrl": str(self.overview_relative_path),
                                "videoURL": "",
                                "accessTime": str(self.date_time)
                            }
                        ]

                }
        }
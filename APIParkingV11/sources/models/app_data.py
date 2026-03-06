from pydantic import BaseModel
from typing import Optional


class AppDataRequest(BaseModel):
    image: Optional[str] = None  # image base64
    imageOverview: Optional[str] = None  # image overview base64
    cameraId: int = None  # id number of camera

    class Config:
        json_schema_extra = {
            "example": {
                "image": "/9j/*****",
                "imageOverview": "/9j/*****",
                "cameraId": 1
            }
        }
from dataclasses import dataclass
from pydantic import BaseModel
from typing import Tuple, List


class PlateBs64Response(BaseModel):
    cameraId: int
    plateBox: List
    plateText: str
    typePlate: int
    imgBs64: str
    status: int

    class Config:
        json_schema_extra = {
            "example": {
                "cameraId": 1,
                "plateBox": [1, 2, 3, 4],
                "plateText": "88A88888",
                "typePlate": 1,
                "imgBs64": "/9j//******",
                "status": 200
            }
        }
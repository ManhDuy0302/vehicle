from dataclasses import dataclass
from pydantic import BaseModel
from typing import Tuple, List, Optional


class PlateResponse(BaseModel):
    cameraId: int
    plateBox: List  # [x1, y1, x2, y2]
    plateText: str
    typePlate: int
    status: int

    class Config:
        json_schema_extra = {
            "example": {
                "cameraId": 1,
                "plateBox": [1, 2, 3, 4],
                "plateText": "88A88888",
                "typePlate": 1,
                "status": 200
            }
        }
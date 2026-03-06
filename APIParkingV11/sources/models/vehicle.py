from dataclasses import dataclass
from pydantic import BaseModel
from typing import Tuple, List, Optional


class VehicleResponse(BaseModel):
    vehicleBox: List  # [x1, y1, x2, y2]
    status: int

    class Config:
        json_schema_extra = {
            "example": {
                "vehicleBox": [[1, 2, 3, 4], [5, 6, 7, 8]],  # List of bounding boxes
                "status": 200
            }
        }
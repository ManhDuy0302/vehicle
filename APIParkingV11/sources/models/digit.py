from dataclasses import dataclass
from pydantic import BaseModel


class DigitResponse(BaseModel):
    cameraId: int
    plateText: str
    typePlate: int
    status: int
    
    class Config:
        json_schema_extra = {
            "example": {
                "cameraId": 1,
                "plateText": "88A88888",
                "typePlate": 1,
                "status": 200
            }
        }
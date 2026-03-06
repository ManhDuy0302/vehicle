from pydantic import BaseModel


class DataRequest(BaseModel):
    image: str = None  # image base64

    class Config:
        json_schema_extra = {
            "example": {
                "image": "/9j/*****"
            }
        }
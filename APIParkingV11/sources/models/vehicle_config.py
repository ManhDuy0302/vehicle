from dataclasses import dataclass, asdict
from sources.config import ROOT
import yaml


@dataclass
class VehicleConfig:
    # model detect
    WEIGHT: str = None
    CLASSES: list = None
    CONF: float = None
    IMGSZ: int = None
    DEVICE: str = None
    AGNOSTIC_NMS: bool = None
    HALF: bool = None

    def __post_init__(self):
        with open(f'{ROOT}/resources/config/vehicle.yaml', encoding="utf-8") as f:
            data = yaml.load(f, Loader=yaml.FullLoader)
        for key, value in data.items():
            setattr(self, key, value)
    
    def __str__(self):
        return str(asdict(self))


if __name__ == "__main__":
    config = VehicleConfig()
    print(config)



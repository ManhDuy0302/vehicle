from dataclasses import dataclass, asdict
from sources.config import ROOT
import yaml


@dataclass
class DigitConfig:
    # model recogbnize
    WEIGHT: str = None
    CLASSES: list = None
    CONF: float = None
    IMGSZ: int = None
    DEVICE: str = None
    AGNOSTIC_NMS: bool = None
    HALF: bool = None

    # Const conf plate square
    CONF_PLATE_SQUARE: float = None
    
    # style text recognize
    PLATE_STYLE: list = None
    PLATE_STYLE_CAR: list = None
    PLATE_STYLE_MOTO: list = None
    DIGIT_CAR: list = None
    STYLE_ALPHA_CAR: list = None
    ALPHA_ARMY: list = None

    def __post_init__(self):
        with open(f'{ROOT}/resources/config/digit.yaml', encoding="utf-8") as f:
            data = yaml.load(f, Loader=yaml.FullLoader)
        for key, value in data.items():
            setattr(self, key, value)
    
    def __str__(self):
        return str(asdict(self))


digit_config = DigitConfig()

if __name__ == "__main__":
    config = DigitConfig()
    print(config.WEIGHT)

from dataclasses import dataclass, asdict
import yaml
import os

from sources.config import ROOT


@dataclass
class BrandConfig:
    WEIGHT: str = None
    DEVICE: str = None
    THRESHOLD: float = None
    UNKNOWN_LABEL: str = None

    def __post_init__(self):
        with open(f"{ROOT}/resources/config/brand.yaml", encoding="utf-8") as f:
            data = yaml.load(f, Loader=yaml.FullLoader)
        for key, value in data.items():
            setattr(self, key, value)
        if self.WEIGHT and not os.path.isabs(self.WEIGHT):
            self.WEIGHT = os.path.join(ROOT, self.WEIGHT)

    def __str__(self):
        return str(asdict(self))


if __name__ == "__main__":
    config = BrandConfig()
    print(config)


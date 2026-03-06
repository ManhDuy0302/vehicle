from dataclasses import dataclass, asdict
from sources.config import ROOT
import yaml


@dataclass
class MainConfig:
    """Config for main application"""
    # name of run file application
    NAME: str = None

    # config api
    HOST: str = None
    PORT: int = None
    RELOAD: bool = None
    WORKER: int = None

    # path file log
    FILE_LOG: str = None
    TIMEOUT_KEEP_ALIVE: int = None
    
    # storage
    ROOT_STORAGE: str = None


    def __post_init__(self):
        with open(f'{ROOT}/resources/config/main.yaml', encoding="utf-8") as f:
            data = yaml.load(f, Loader=yaml.FullLoader)
        for key, value in data.items():
            setattr(self, key, value)
    
    def __str__(self):
        return str(asdict(self))


# main_config = MainConfig()

if __name__ == "__main__":
    config = MainConfig()
    print(config)



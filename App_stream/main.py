import os
import sys

APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from main_app.controller import main_controller
from main_app.web.server import run_web
from main_app.config import config


def main():
    main_controller.setup()
    main_controller.start()
    run_web(main_controller.render_queue, config.polygon, port=5555)


if __name__ == "__main__":
    main()

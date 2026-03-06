import os
import sys
import threading
import uvicorn

ROOT = os.path.dirname(os.path.abspath(__file__))
APIPARKING_PATH = os.path.join(ROOT, "APIParkingV11")
if APIPARKING_PATH not in sys.path:
    sys.path.append(APIPARKING_PATH)

from APIParkingV11.main_api import app, main_config
from App_stream.main import main as start_app


def run_api():
    config = uvicorn.Config(
        app,
        host=main_config.HOST,
        port=main_config.PORT,
        reload=False,
        timeout_keep_alive=main_config.TIMEOUT_KEEP_ALIVE,
    )
    server = uvicorn.Server(config)
    server.run()


if __name__ == "__main__":
    api_thread = threading.Thread(target=run_api, daemon=True)
    api_thread.start()
    start_app()

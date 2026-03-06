import time
from fastapi import FastAPI
from sources.util.common import set_logger
from sources.controller.main_controller import api_controller
from sources.models import DataRequest, MainConfig


app = FastAPI(title="Vehicle API", description="Plate Recognize")
main_config = MainConfig()

time_logger = set_logger(key='timer_log')


@app.post('/detect/car', description="DETECT CAR", tags=["Detect"])
async def detect_car(payload: DataRequest):
    start = time.time()
    result = await api_controller.detect_car(payload)
    time_logger.info(f"car_detect {round(time.time() - start, 5)}s")
    return result


@app.post('/detect/moto', description="DETECT MOTO", tags=["Detect"])
async def detect_moto(payload: DataRequest):
    start = time.time()
    result = await api_controller.detect_moto(payload)
    time_logger.info(f"moto_detect {round(time.time() - start, 5)}s")
    return result


@app.post('/detect/plate', description="DETECT PLATE", tags=["Detect"])
async def detect_plate(payload: DataRequest):
    start = time.time()
    result = await api_controller.detect_plate_api(payload)
    time_logger.info(f"plate_detect {round(time.time() - start, 5)}s")
    return result


@app.post('/ocr/plate', description="OCR PLATE", tags=["OCR"])
async def ocr_plate(payload: DataRequest):
    start = time.time()
    result = await api_controller.ocr_plate(payload)
    time_logger.info(f"plate_ocr {round(time.time() - start, 5)}s")
    return result


@app.post('/recognize/brand', description="RECOGNIZE BRAND", tags=["Recognize"])
async def recognize_brand(payload: DataRequest):
    start = time.time()
    result = await api_controller.recognize_brand(payload)
    time_logger.info(f"brand_recognize {round(time.time() - start, 5)}s")
    return result


if __name__ == '__main__':
    import uvicorn

    uvicorn.run(
        app,
        host=main_config.HOST,
        port=main_config.PORT,
        reload=main_config.RELOAD,
        timeout_keep_alive=main_config.TIMEOUT_KEEP_ALIVE,
    )

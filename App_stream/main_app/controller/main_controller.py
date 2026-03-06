import numpy as np
from main_app.config import config
from main_app.threads import CaptureThread, DetectionThread, AttributeThread


class MainController:
    def __init__(self):
        self.config = config
        self.capture_thread = None
        self.detection_thread = None
        self.attribute_thread = None
        self.render_queue = None

    def setup(self):
        from queue import Queue
        self.capture_thread = CaptureThread(
            self.config.camera_url,
            self.config.stream_size,
            self.config.queue_size
        )

        self.detection_thread = DetectionThread(
            self.capture_thread.queue,
            self.config,
            self.config.queue_size
        )

        self.attribute_thread = AttributeThread(
            self.detection_thread.queue,
            self.config,
            self.config.queue_size
        )

        self.render_queue = self.attribute_thread.queue

    def start(self):
        self.capture_thread.start()
        self.detection_thread.start()
        self.attribute_thread.start()

    def stop(self):
        if self.attribute_thread:
            self.attribute_thread.stop()
        if self.detection_thread:
            self.detection_thread.stop()
        if self.capture_thread:
            self.capture_thread.stop()


main_controller = MainController()

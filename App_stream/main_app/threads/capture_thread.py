import cv2
import time
from queue import Queue
from threading import Thread


class CaptureThread:
    def __init__(self, source, stream_size, queue_size=3, video_fps=30):
        self.source = source
        self.stream_size = stream_size
        self.queue = Queue(maxsize=queue_size)
        self.running = True
        self.cap = None
        self.video_fps = video_fps
        self.is_rtsp = isinstance(source, str) and source.lower().startswith("rtsp://")
        self._thread = None

    def build_gstreamer_pipeline(self):
        return (
            f"rtspsrc location={self.source} protocols=4 retry=5 tcp-timeout=5000000 ! "
            "rtph264depay ! h264parse ! nvh264dec ! "
            "queue max-size-buffers=2 leaky=downstream ! "
            "videoconvert ! video/x-raw,format=BGR ! "
            "appsink sync=false drop=true max-buffers=1"
        )

    def run(self):
        if self.is_rtsp:
            pipeline = self.build_gstreamer_pipeline()
            self.cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
        else:
            self.cap = cv2.VideoCapture(self.source)

        if not self.cap.isOpened():
            return

        frame_interval = 0
        if not self.is_rtsp:
            frame_interval = 1.0 / float(self.video_fps)

        last_time = time.time()

        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.01)
                continue

            if not self.is_rtsp:
                now = time.time()
                elapsed = now - last_time
                if elapsed < frame_interval:
                    time.sleep(frame_interval - elapsed)
                last_time = time.time()

            frame = cv2.resize(frame, self.stream_size)
            timestamp = time.time()

            if self.queue.full():
                try:
                    self.queue.get_nowait()
                except Exception:
                    pass

            self.queue.put({
                "frame": frame,
                "timestamp": timestamp
            })

        if self.cap:
            self.cap.release()

    def start(self):
        self._thread = Thread(target=self.run, daemon=True)
        self._thread.start()

    def stop(self):
        self.running = False
        if self._thread:
            self._thread.join(timeout=5)

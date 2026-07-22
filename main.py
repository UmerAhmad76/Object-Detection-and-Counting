"""
Optimized live object detection — fixes lag from IP camera streams.

Why the original lagged:
1. cv2.VideoCapture buffers frames internally. Over a network stream (mobile
   cam), frames arrive faster than YOLO can process them, so the buffer fills
   up and you end up watching old, delayed frames (growing lag over time).
2. yolov8m.pt is a mid-size model — too heavy for real-time on most CPUs.
3. Every frame was fed at full resolution into the model.

Fixes applied:
1. A background thread continuously reads frames from the stream and always
   keeps only the LATEST frame (drops stale ones) — the main loop never waits
   on the network.
2. Switched to yolov8n.pt (nano) — much faster, good enough for most cases.
   Swap back to yolov8m.pt if you need higher accuracy and have a GPU.
3. Inference runs on a smaller imgsz (416) — big speed boost, minor accuracy
   trade-off. Bump back to 640 if you have GPU headroom.
4. Optional frame-skipping (PROCESS_EVERY_N) if you still want more speed.
"""

import threading
import time

try:
    import cv2  # type: ignore[import]
except ImportError as exc:
    raise ImportError("OpenCV (cv2) is required. Install it with 'pip install opencv-python'.") from exc

try:
    from ultralytics import YOLO  # type: ignore[import]
except ImportError as exc:
    raise ImportError("Ultralytics YOLO is required. Install it with 'pip install ultralytics'.") from exc


MOBILE_CAM_URL = "http://192.168.18.4:8080/video"
TARGET_CLASS = None          # e.g. "bottle" to count only one item type, else None
CONF_THRESHOLD = 0.5
INFER_SIZE = 416             # lower = faster, higher = more accurate (try 320/416/640)
PROCESS_EVERY_N = 1          # set to 2 or 3 to skip frames for extra speed
MODEL_PATH = "yolov8n.pt"    # nano model — fast. Use yolov8m.pt if you have a decent GPU.


class LatestFrameReader:
    """Reads frames from a stream in a background thread and always exposes
    only the most recent frame, so the main loop never processes stale data."""

    def __init__(self, src):
        self.cap = cv2.VideoCapture(src)
        # Ask OpenCV to keep as small a buffer as possible (helps on some backends)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.lock = threading.Lock()
        self.frame = None
        self.ret = False
        self.stopped = False
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _update(self):
        while not self.stopped:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.01)
                continue
            with self.lock:
                self.ret = ret
                self.frame = frame

    def read(self):
        with self.lock:
            return self.ret, (self.frame.copy() if self.frame is not None else None)

    def release(self):
        self.stopped = True
        self.thread.join(timeout=1)
        self.cap.release()


def main():
    print(f"Loading model: {MODEL_PATH} ...")
    model = YOLO(MODEL_PATH)

    reader = LatestFrameReader(MOBILE_CAM_URL)
    frame_count = 0
    prev_time = time.time()
    fps = 0.0

    try:
        while True:
            ret, frame = reader.read()
            if not ret or frame is None:
                time.sleep(0.005)
                continue

            frame_count += 1
            if PROCESS_EVERY_N > 1 and frame_count % PROCESS_EVERY_N != 0:
                cv2.imshow("Object Detection - Live Count", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue

            results = model(frame, verbose=False, imgsz=INFER_SIZE)
            counts = {}

            for box in results[0].boxes:
                cls_name = model.names[int(box.cls)]
                conf = float(box.conf)

                if conf < CONF_THRESHOLD:
                    continue
                if TARGET_CLASS and cls_name != TARGET_CLASS:
                    continue

                counts[cls_name] = counts.get(cls_name, 0) + 1

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 255), 2)
                cv2.putText(frame, f"{cls_name} {conf:.2f}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)

            # FPS counter
            now = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev_time, 1e-6))
            prev_time = now

            y_offset = 30
            for cls_name, count in counts.items():
                cv2.putText(frame, f"{cls_name}: {count}", (10, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
                y_offset += 30

            cv2.putText(frame, f"FPS: {fps:.1f}", (10, frame.shape[0] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            cv2.imshow("Object Detection - Live Count", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        reader.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
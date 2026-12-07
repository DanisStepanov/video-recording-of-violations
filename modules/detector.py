
import threading

from .config import CLASS_ALIASES, IMG_SIZE, MODEL_PATH, VIOLATIONS


class YoloDetector:
    def __init__(self, model_path=MODEL_PATH, imgsz=IMG_SIZE):
        from ultralytics import YOLO
        self.model = YOLO(str(model_path))
        names = {int(k): str(v) for k, v in self.model.names.items()}
        self.names = {k: CLASS_ALIASES.get(v, v) for k, v in names.items()}
        self.imgsz = int(imgsz)
        self.lock = threading.Lock()

    def predict(self, frame, conf=0.35, classes=None):
        with self.lock:
            result = self.model.predict(frame, conf=float(conf),
                                        imgsz=self.imgsz, verbose=False)[0]
        out = []
        for box in result.boxes:
            cls = self.names.get(int(box.cls), str(box.cls))
            if classes and cls not in classes:
                continue
            if cls not in VIOLATIONS:
                continue
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            out.append({"cls": cls, "conf": float(box.conf),
                        "xyxy": (x1, y1, x2, y2),
                        "color": VIOLATIONS[cls]["color"]})
        return out

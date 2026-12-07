
import os
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import OUT_ROOT, PRE_BUFFER

STREAM_PREFIXES = ("rtsp://", "rtmp://", "http://", "https://", "udp://", "tcp://")


def imread(path, flags=cv2.IMREAD_COLOR):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, flags) if data.size else None


def imwrite(path, image):
    path = Path(path)
    ok, buf = cv2.imencode(path.suffix or ".jpg", image)
    if not ok:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(str(path))
    return True


def hms(sec):
    sec = max(0, int(sec))
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def resize_to(frame, size):
    w, h = int(size[0]), int(size[1])
    if frame.shape[1] == w and frame.shape[0] == h:
        return frame
    return cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)


def safe_filename(name, default="video.mp4"):
    name = Path(str(name)).name.strip() or default
    bad = '<>:"/\\|?*'
    for ch in bad:
        name = name.replace(ch, "_")
    return name or default


def new_session_dir(root=OUT_ROOT):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    session = root / f"session_{stamp}"
    i = 1
    while session.exists():
        session = root / f"session_{stamp}_{i}"
        i += 1
    for sub in ("segments", "faces", "frames", "source"):
        (session / sub).mkdir(parents=True, exist_ok=True)
    return session


def latest_session_dir(root=OUT_ROOT):
    dirs = sorted(Path(root).glob("session_*"), key=lambda p: p.stat().st_mtime)
    return dirs[-1] if dirs else None


def _font(size):
    for path in ("C:/Windows/Fonts/arial.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def put_text_ru(img, text, pos, font_size=22, color=(0, 0, 255), stroke=2):
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    font = _font(font_size)
    draw.text(pos, str(text), font=font,
              fill=(color[2], color[1], color[0]),
              stroke_width=stroke, stroke_fill=(0, 0, 0))
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


def draw_detection(img, det):
    x1, y1, x2, y2 = map(int, det["xyxy"])
    col = det.get("color", (255, 255, 255))
    cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
    label = f'{det["cls"]} {det["conf"]:.2f}'
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(img, (x1, max(y1 - th - 8, 0)),
                  (x1 + tw + 6, max(y1, th + 8)), col, -1)
    cv2.putText(img, label, (x1 + 3, max(y1 - 6, th + 2)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return img


class FrameBuffer:

    def __init__(self, seconds=PRE_BUFFER, fps_guess=30):
        self.seconds = float(seconds)
        self.maxlen = max(30, int(self.seconds * max(5.0, float(fps_guess))) + 15)
        self.buf = deque(maxlen=self.maxlen)

    def push(self, frame, t, boxes_by_class=None):
        self.buf.append((float(t), frame.copy(), dict(boxes_by_class or {})))
        while len(self.buf) > 1 and self.buf[1][0] is not None \
                and t - self.buf[1][0] > self.seconds:
            self.buf.popleft()

    def flush(self):
        return [(t, frame.copy(), boxes) for t, frame, boxes in self.buf]

    def clear(self):
        self.buf.clear()


def open_source(source, width=1280, height=720):

    s = str(source)
    low = s.lower()

    if low.startswith(STREAM_PREFIXES):
        cap = cv2.VideoCapture(s)
        if not cap.isOpened():
            raise RuntimeError(f"Поток не открылся: {s}")
        ok, frame = cap.read()
        if not ok:
            cap.release()
            raise RuntimeError(f"Поток открылся, но кадров нет: {s}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        is_stream = low.startswith(("rtsp://", "rtmp://", "udp://", "tcp://")) or count <= 0
        if not 1.0 < fps <= 240.0:
            fps = 25.0
        return cap, frame, fps, is_stream, "URL"

    path = Path(s)
    if not path.exists():
        raise FileNotFoundError(f"Нет файла: {path}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Файл не открывается: {path}")
    ok, frame = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError(f"Файл пустой или повреждён: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if not 1.0 < fps <= 240.0:
        fps = 25.0
    return cap, frame, fps, False, path.name


def retime_video(path, fps):
    path = Path(path)
    if not path.exists() or not fps or fps <= 0:
        return False
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return False
    old = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if old and abs(fps / old - 1.0) < 0.05:
        cap.release()
        return False
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    tmp = path.with_name(path.stem + ".__fps__.mp4")
    out = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"),
                          float(fps), size)
    if not out.isOpened():
        cap.release()
        return False
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out.write(frame)
        n += 1
    cap.release()
    out.release()
    if n:
        os.replace(tmp, path)
        return True
    try:
        tmp.unlink()
    except OSError:
        pass
    return False


def extract_middle_frame(video_path, out_path):
    video_path = Path(video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    want = total // 2 if total > 2 else 0
    frame, i = None, 0
    while True:
        ok, cur = cap.read()
        if not ok:
            break
        if i == want:
            frame = cur
            break
        i += 1
    cap.release()
    if frame is None:
        return None
    imwrite(out_path, frame)
    return Path(out_path)


def sleep_until(target):
    delay = target - time.time()
    if delay > 0:
        time.sleep(delay)

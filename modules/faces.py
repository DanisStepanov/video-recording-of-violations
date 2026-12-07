"""База лиц InsightFace: загрузка, регистрация, распознавание нарушителя.

Используется библиотека insightface (FaceAnalysis, набор buffalo_l) — как в
первой части работы. Формат faces_db.pkl совместим с первой частью.
"""

import io
import pickle
import shutil
import threading
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .config import (DB_PATH, FACE_KNOWN_COLOR, FACE_UNKNOWN_COLOR,
                     STUDENTS_DIR, UNKNOWN)
from .utils import imwrite, put_text_ru, safe_filename

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


class _SafeUnpickler(pickle.Unpickler):

    _ALLOWED = {
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "scalar"),
        ("numpy._core.multiarray", "scalar"),
    }

    def find_class(self, module, name):
        if (module, name) in self._ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(
            f"Запрещённый объект в файле базы лиц: {module}.{name}")


def _normalize(vec):
    vec = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-9:
        return None
    return (vec / norm).astype(np.float32)


class FaceEngine:

    def __init__(self):
        from insightface.app import FaceAnalysis
        self.app = FaceAnalysis(name="buffalo_l",
                                providers=["CPUExecutionProvider"])
        self.app.prepare(ctx_id=-1, det_size=(640, 640))
        self.lock = threading.Lock()

    def detect(self, frame):
        if frame is None or getattr(frame, "size", 0) == 0:
            return []
        with self.lock:
            try:
                return list(self.app.get(frame) or [])
            except Exception:
                return []


class FaceDB:

    def __init__(self, db_path=DB_PATH, students_dir=STUDENTS_DIR,
                 face_engine=None):
        self.db_path = Path(db_path)
        self.students_dir = Path(students_dir)
        self.face_engine = face_engine
        self.lock = threading.RLock()
        self.entries = {}
        self.photos = {}
        self.load_error = ""
        self._load()
        self._scan_photos()


    def _load(self):
        if not self.db_path.exists():
            if self.face_engine is not None:
                self.rebuild_from_students(save=False)
            return
        try:
            with open(self.db_path, "rb") as f:
                data = _SafeUnpickler(f).load()
            raw = data.get("db", data) if isinstance(data, dict) else {}
            if not isinstance(raw, dict):
                raise ValueError("Ожидался словарь имя -> эмбеддинг")
            for name, value in raw.items():
                arr = np.asarray(value, dtype=np.float32)
                if arr.ndim == 2:
                    arr = arr.mean(axis=0)
                emb = _normalize(arr)
                if emb is not None:
                    self.entries[str(name)] = emb
        except Exception as exc:
            self.load_error = str(exc)

    def load_from_bytes(self, payload):
        data = _SafeUnpickler(io.BytesIO(payload)).load()
        raw = data.get("db", data) if isinstance(data, dict) else {}
        if not isinstance(raw, dict):
            raise ValueError("Ожидался словарь имя -> эмбеддинг")
        entries = {}
        for name, value in raw.items():
            arr = np.asarray(value, dtype=np.float32)
            if arr.ndim == 2:
                arr = arr.mean(axis=0)
            emb = _normalize(arr)
            if emb is not None:
                entries[str(name)] = emb
        if not entries:
            raise ValueError("В файле не найдено ни одного эмбеддинга")
        with self.lock:
            self.entries = entries
            self.save()
        return len(entries)

    def save(self):
        with self.lock:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"sig": "insightface-buffalo-l",
                       "db": {k: v.astype(np.float32)
                              for k, v in self.entries.items()}}
            tmp = self.db_path.with_suffix(".tmp")
            with open(tmp, "wb") as f:
                pickle.dump(payload, f, protocol=4)
            tmp.replace(self.db_path)

    def _scan_photos(self):
        self.photos = {}
        if not self.students_dir.exists():
            return
        for person in sorted(self.students_dir.iterdir()):
            if not person.is_dir():
                continue
            imgs = sorted(p for p in person.iterdir()
                          if p.suffix.lower() in IMAGE_EXTS)
            if imgs:
                self.photos[person.name] = imgs[0]

    def rebuild_from_students(self, save=True):
        if self.face_engine is None or not self.students_dir.exists():
            return 0
        entries = {}
        for person in sorted(self.students_dir.iterdir()):
            if not person.is_dir():
                continue
            embs = []
            for img_path in sorted(person.iterdir()):
                if img_path.suffix.lower() not in IMAGE_EXTS:
                    continue
                img = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8),
                                   cv2.IMREAD_COLOR)
                if img is None:
                    continue
                faces = self.face_engine.detect(img)
                if not faces:
                    continue
                face = max(faces, key=lambda f: float(f.det_score))
                emb = getattr(face, "normed_embedding", None)
                if emb is not None:
                    embs.append(np.asarray(emb, dtype=np.float32))
            if embs:
                emb = _normalize(np.mean(embs, axis=0))
                if emb is not None:
                    entries[person.name] = emb
        with self.lock:
            self.entries = entries
            if save:
                self.save()
        self._scan_photos()
        return len(entries)


    def names(self):
        with self.lock:
            return sorted(self.entries)

    def count(self):
        with self.lock:
            return len(self.entries)

    def photo(self, name):
        with self.lock:
            return self.photos.get(name)

    def add(self, name, embeddings, photo_path=None):
        embeddings = [np.asarray(e, dtype=np.float32) for e in embeddings
                      if e is not None]
        if not embeddings:
            return False
        emb = _normalize(np.mean(embeddings, axis=0))
        if emb is None:
            return False
        with self.lock:
            self.entries[name] = emb
            if photo_path is not None:
                self.photos[name] = Path(photo_path)
            self.save()
        return True

    def remove(self, name):
        with self.lock:
            self.entries.pop(name, None)
            self.photos.pop(name, None)
            self.save()
        person_dir = self.students_dir / safe_filename(name)
        if person_dir.exists():
            shutil.rmtree(person_dir, ignore_errors=True)

    def identify(self, emb, threshold=0.30):
        if emb is None:
            return UNKNOWN, 0.0
        emb = _normalize(emb)
        if emb is None:
            return UNKNOWN, 0.0
        with self.lock:
            items = list(self.entries.items())
        if not items:
            return UNKNOWN, 0.0
        best_name, best_sim = UNKNOWN, -1.0
        for name, ref in items:
            sim = float(np.dot(emb, ref))
            if sim > best_sim:
                best_name, best_sim = name, sim
        if best_sim >= float(threshold):
            return best_name, best_sim
        return UNKNOWN, max(0.0, best_sim)


    def register(self, name, images, face_engine=None):

        name = str(name).strip()
        if not name:
            return 0, ["Не указано имя"]
        engine = face_engine or self.face_engine
        if engine is None:
            return 0, ["Модель лиц не загружена"]
        embeddings, errors, saved = [], [], []
        person_dir = self.students_dir / safe_filename(name)
        person_dir.mkdir(parents=True, exist_ok=True)
        old_count = len([p for p in person_dir.iterdir()
                         if p.suffix.lower() in IMAGE_EXTS])
        for idx, image in enumerate(images):
            if image is None:
                continue
            faces = engine.detect(image)
            if len(faces) != 1:
                errors.append(f"Фото {idx + 1}: найдено лиц — {len(faces)}, нужно 1")
                continue
            emb = getattr(faces[0], "normed_embedding", None)
            if emb is None:
                errors.append(f"Фото {idx + 1}: не удалось получить эмбеддинг")
                continue
            embeddings.append(np.asarray(emb, dtype=np.float32))
            fp = person_dir / f"{datetime.now():%Y%m%d_%H%M%S}_{idx}.jpg"
            if imwrite(fp, image):
                saved.append(fp)
        if not embeddings:
            return 0, errors or ["Не найдено ни одного лица"]
        new_mean = _normalize(np.mean(embeddings, axis=0))
        if new_mean is None:
            return 0, errors or ["Не удалось усреднить эмбеддинги"]
        with self.lock:
            old = self.entries.get(name)
            if old is not None and old_count > 0:
                total = old_count + len(embeddings)
                combined = _normalize(
                    (old * old_count + new_mean * len(embeddings)) / total)
            else:
                combined = new_mean
            self.entries[name] = combined if combined is not None else new_mean
            if saved:
                self.photos[name] = saved[0]
            self.save()
        return len(embeddings), errors


def face_size(face):
    x1, y1, x2, y2 = [float(v) for v in face.bbox]
    return max(0.0, x2 - x1), max(0.0, y2 - y1)


def nearest_face(faces, boxes):
    if not faces or not boxes:
        return None
    best, best_dist = None, float("inf")
    for face in faces:
        fx = (float(face.bbox[0]) + float(face.bbox[2])) / 2.0
        fy = (float(face.bbox[1]) + float(face.bbox[3])) / 2.0
        for box in boxes:
            bx = (float(box[0]) + float(box[2])) / 2.0
            by = (float(box[1]) + float(box[3])) / 2.0
            dist = ((fx - bx) ** 2 + (fy - by) ** 2) ** 0.5
            if dist < best_dist:
                best, best_dist = face, dist
    return best


def annotated_face_crop(frame, face, name, sim, color=None):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in face.bbox]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w - 1, x2), min(h - 1, y2)
    if x2 <= x1 or y2 <= y1:
        return None

    if color is None:
        color = FACE_KNOWN_COLOR if name != UNKNOWN else FACE_UNKNOWN_COLOR

    out = frame.copy()
    cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

    face_h = max(1, y2 - y1)
    font_size = max(16, int(face_h * 0.35))
    pad = int(face_h * 0.45)
    label = f"{name} {sim * 100:.0f}%"
    top = max(0, y1 - pad - font_size - 10)
    out = put_text_ru(out, label, (x1 + 2, top + 2),
                      font_size=font_size, color=color, stroke=2)

    cx1 = max(0, x1 - pad)
    cx2 = min(w, x2 + pad)
    cy1 = top
    cy2 = min(h, y2 + pad)
    crop = out[cy1:cy2, cx1:cx2]
    return crop if crop.size else None


def _candidate_quality(face):
    fw, fh = face_size(face)
    return float(getattr(face, "det_score", 0.0)) * fw * fh


def analyze_incident(incident, face_engine, face_db, threshold,
                     session_dir, detector=None, stride_sec=0.5,
                     min_face_ratio=0.025):
    
    video = incident.get("video")
    if not video or not Path(video).exists():
        incident.update(student=UNKNOWN, similarity=0.0, face_image=None,
                        note="нет видео", analyzed=True, status="done")
        return incident

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        incident.update(student=UNKNOWN, similarity=0.0, face_image=None,
                        note="видео не открывается", analyzed=True, status="done")
        return incident

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if not 1.0 < fps <= 240.0:
        fps = 25.0
    stride = max(1, int(round(fps * stride_sec)))
    boxes = incident.get("boxes") or []
    candidates = []
    idx = 0
    h = w = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        if idx % stride == 0:
            bxs = boxes[idx] if idx < len(boxes) else []
            if not bxs and detector is not None:
                dets = detector.predict(
                    frame, conf=max(0.2, float(incident.get("confidence", 0.35))),
                    classes={incident["class"]})
                bxs = [d["xyxy"] for d in dets
                       if d["cls"] == incident["class"]]
            if bxs:
                faces = face_engine.detect(frame)
                min_side = min_face_ratio * min(h, w)
                faces = [f for f in faces
                         if min(face_size(f)) >= min_side]
                face = nearest_face(faces, bxs)
                emb = getattr(face, "normed_embedding", None) if face else None
                if emb is not None:
                    name, sim = face_db.identify(emb, threshold)
                    crop = annotated_face_crop(frame, face, name, sim)
                    if crop is not None:
                        candidates.append({
                            "name": name,
                            "sim": float(sim),
                            "quality": _candidate_quality(face),
                            "crop": crop,
                            "frame": idx,
                        })
        idx += 1
    cap.release()

    best = None
    if candidates:
        known = [c for c in candidates if c["name"] != UNKNOWN]
        if known:
            counts = Counter(c["name"] for c in known)
            top_name = max(
                counts,
                key=lambda n: (counts[n],
                               max(c["sim"] for c in known if c["name"] == n)))
            pool = [c for c in known if c["name"] == top_name]
            best = max(pool, key=lambda c: c["sim"])
        else:
            best = max(candidates, key=lambda c: c["quality"])

    if best is None:
        incident.update(student=UNKNOWN, similarity=0.0, face_image=None,
                        note="лицо не найдено", analyzed=True, status="done")
        incident.pop("boxes", None)
        return incident

    faces_dir = Path(session_dir) / "faces"
    faces_dir.mkdir(parents=True, exist_ok=True)
    safe_name = "".join(ch if ch.isalnum() or ch in "-_" else "_"
                        for ch in best["name"]) or "unknown"
    idx = max(0, int(incident.get("id", 1)) - 1)
    fp = faces_dir / f"face_{idx:03d}_{safe_name}.jpg"
    imwrite(fp, best["crop"])
    incident.update(student=best["name"], similarity=best["sim"],
                    face_image=str(fp), note="", analyzed=True, status="done")
    incident.pop("boxes", None)
    return incident

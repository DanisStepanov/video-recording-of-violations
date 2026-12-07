
import hashlib
import json
import threading
import time
import traceback
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from .config import (DEFAULT_BUFFER_AFTER, DEFAULT_CONF, DEFAULT_FACE_TH,
                     DEFAULT_FRAME_SKIP, DEFAULT_MIN_DURATION, GAP, PRE_BUFFER,
                     UNKNOWN, VIOLATIONS)
from .faces import analyze_incident
from .report import build_reports
from .utils import (FrameBuffer, hms, imwrite, new_session_dir, open_source,
                    put_text_ru, resize_to, retime_video, sleep_until)


@dataclass
class Settings:
    conf_th: float = DEFAULT_CONF
    min_duration: float = DEFAULT_MIN_DURATION
    buffer_after: float = DEFAULT_BUFFER_AFTER
    frame_skip: int = DEFAULT_FRAME_SKIP
    face_th: float = DEFAULT_FACE_TH
    classes: tuple = field(default_factory=lambda: tuple(VIOLATIONS))
    pre_buffer: float = PRE_BUFFER
    gap: float = GAP


class DurationDetector:


    def __init__(self, rules, gap=GAP, post=DEFAULT_BUFFER_AFTER):
        self.rules = rules
        self.gap = float(gap)
        self.post = float(post)
        self.state = {c: {"first": None, "last": None, "confirmed": False}
                      for c in rules}

    def update(self, t, seen):
        events = []
        for cls, rule in self.rules.items():
            st = self.state[cls]
            if cls in seen:
                if st["first"] is None:
                    st["first"] = t
                st["last"] = t
                if not st["confirmed"] and t - st["first"] >= rule["duration"]:
                    st["confirmed"] = True
                    events.append(("START", cls, st["first"],
                                   t - st["first"]))
            else:
                if (st["first"] is not None and not st["confirmed"]
                        and t - st["last"] > self.gap):
                    st["first"] = None
                if st["confirmed"] and t - st["last"] > self.post:
                    events.append(("STOP", cls, st["last"],
                                   t - st["first"]))
                    self.state[cls] = {"first": None, "last": None,
                                       "confirmed": False}
        return events

    def active_elapsed(self, t):
        return {c: t - st["first"] for c, st in self.state.items()
                if st["first"] is not None and not st["confirmed"]}

    def active(self):
        return {c for c, st in self.state.items() if st["confirmed"]}

    def reset(self):
        for c in self.state:
            self.state[c] = {"first": None, "last": None, "confirmed": False}


class SegmentWriter:

    def __init__(self, path, fps, size, track_boxes=True):
        self.path = Path(path)
        self.size = (int(size[0]), int(size[1]))
        self.fps = float(fps) if fps and fps > 0 else 25.0
        self.track_boxes = bool(track_boxes)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.w = cv2.VideoWriter(str(self.path),
                                 cv2.VideoWriter_fourcc(*"mp4v"),
                                 self.fps, self.size)
        if not self.w.isOpened():
            raise RuntimeError(f"Не удалось открыть видеозапись: {self.path}")
        self.n = 0
        self.t_first = None
        self.t_last = None
        self.boxes = [] if self.track_boxes else None
        self.shot_frame = None
        self.shot_i = 0
        self.shot_area = -1.0

    def write(self, frame, t, boxes=None):
        frame = resize_to(frame, self.size)
        self.w.write(frame)
        if self.track_boxes:
            self.boxes.append([[float(v) for v in b] for b in (boxes or [])])
        self.n += 1
        if self.t_first is None:
            self.t_first = float(t)
        self.t_last = float(t)
        if self.track_boxes:
            for b in boxes or []:
                x1, y1, x2, y2 = b
                area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
                if area > self.shot_area:
                    self.shot_area = area
                    self.shot_frame = frame.copy()
                    self.shot_i = self.n - 1

    def close(self):
        try:
            self.w.release()
        except Exception:
            pass

    def actual_fps(self, fallback=None):
        if self.n >= 2 and self.t_first is not None and self.t_last is not None:
            duration = self.t_last - self.t_first
            if duration > 0.2:
                return self.n / duration
        return float(fallback or self.fps)


def annotate(frame, dets, active, elapsed=None, fps=None, t=None, rec=False):
    out = frame.copy()
    for det in dets:
        x1, y1, x2, y2 = map(int, det["xyxy"])
        col = det.get("color", (255, 255, 255))
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
        label = f'{det["cls"]} {det["conf"]:.2f}'
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(out, (x1, max(y1 - th - 8, 0)),
                      (x1 + tw + 6, max(y1, th + 8)), col, -1)
        cv2.putText(out, label, (x1 + 3, max(y1 - 6, th + 2)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    y = 10
    for cls in sorted(active):
        txt = f"НАРУШЕНИЕ: {VIOLATIONS[cls]['label']}"
        if elapsed and cls in elapsed:
            txt += f" {elapsed[cls]:.1f} c"
        out = put_text_ru(out, txt, (15, y), font_size=22,
                          color=(0, 0, 255))
        y += 30

    h, w = out.shape[:2]
    if fps:
        cv2.putText(out, f"FPS {fps:4.1f}", (max(0, w - 150), 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    if t is not None:
        tag = "REC" if rec else "FILE"
        cv2.putText(out, f"{tag} {hms(t)}", (max(0, w - 210), h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    if rec:
        cv2.circle(out, (w - 30, h - 30), 10, (0, 0, 255), -1)
    return out


class MonitorSession:

    def __init__(self, settings, source_kind, source, session_dir,
                 detector, face_engine, face_db, source_label=None):
        self.settings = settings
        self.source_kind = source_kind
        self.source = source
        self.session_dir = Path(session_dir)
        self.detector = detector
        self.face_engine = face_engine
        self.face_db = face_db
        self.source_label = source_label or {
            "webcam": "Веб-камера", "file": "Видеофайл", "url": "URL"
        }.get(source_kind, str(source))

        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.thread = None
        self._finalize_started = False
        self._finalized = False

        self.started_at = datetime.now()
        self.status = "idle"
        self.error = ""
        self.progress = 0.0
        self.report_paths = {}

        self.incidents = []
        self._writers = {}
        self._detector = DurationDetector(
            {c: {"duration": float(settings.min_duration)}
             for c in settings.classes},
            gap=settings.gap, post=settings.buffer_after)
        self._buffer = FrameBuffer(settings.pre_buffer)

        self.source_fps = 30.0
        self.is_stream = False
        self.total_frames = 0
        self._fps_guess = 30.0
        self._frame_idx = 0
        self._last_dets = []
        self._last_t = None
        self._t0 = None
        self._size = None
        self._latest = None
        self._saw_frames = False
        self._frame_times = deque(maxlen=30)
        self._last_save = 0.0

        self._full = None
        self._full_path = self.session_dir / "live_session.mp4"
        self._events_path = self.session_dir / "events.json"


    def is_busy(self):
        return self.status in ("monitoring", "stopping", "analyzing")

    def is_finished(self):
        return self.status in ("done", "error")

    def saw_frames(self):
        return self._saw_frames

    def latest_frame(self):
        with self.lock:
            return None if self._latest is None else self._latest.copy()

    def fps_now(self):
        if len(self._frame_times) < 2:
            return self._fps_guess
        dt = self._frame_times[-1] - self._frame_times[0]
        return (len(self._frame_times) - 1) / dt if dt > 0 else self._fps_guess

    def status_text(self):
        return {
            "idle": "ожидание",
            "monitoring": "идёт мониторинг",
            "stopping": "остановка записи",
            "analyzing": "анализ нарушителей",
            "done": "готово",
            "error": "ошибка",
        }.get(self.status, self.status)


    def start(self):
        self.begin()
        if self.source_kind == "webcam":
            return
        if self.thread is not None and self.thread.is_alive():
            return
        self.thread = threading.Thread(target=self._run_source, daemon=True)
        self.thread.start()

    def begin(self):
 
        with self.lock:
            if self.status == "idle" and not self._finalized:
                self.status = "monitoring"

    def _run_source(self):
        cap = None
        try:
            cap, frame, fps, is_stream, _kind = open_source(self.source)
            self.source_fps = float(fps)
            self.is_stream = bool(is_stream)
            self._fps_guess = 30.0 if is_stream else float(fps)
            self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            self.status = "monitoring"
            self._t0 = time.time()
            idx = 0
            reconnects = 0
            while not self.stop_event.is_set():
                t = (time.time() - self._t0) if is_stream else idx / max(1e-6, fps)
                self.process_frame(frame, t)
                idx += 1
                if self.total_frames:
                    self.progress = min(1.0, idx / self.total_frames)
                if not is_stream:
                    sleep_until(self._t0 + idx / max(1e-6, fps))
                ok, frame = cap.read()
                if not ok:
                    if is_stream and reconnects < 3 and not self.stop_event.is_set():
                        reconnects += 1
                        cap.release()
                        time.sleep(1.0)
                        cap = cv2.VideoCapture(str(self.source))
                        if cap.isOpened():
                            ok, frame = cap.read()
                        if not ok:
                            continue
                    break
        except Exception as exc:
            self.status = "error"
            self.error = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
        finally:
            if cap is not None:
                cap.release()
            self._finalize()

    def request_stop(self):
        self.stop_event.set()
        with self.lock:
            if self.thread is None and not self._finalize_started:
                self._finalize_started = True
                threading.Thread(target=self._finalize, daemon=True).start()
            elif self.thread is not None:
                self.status = "stopping"


    def process_frame(self, frame, t=None):
        with self.lock:
            if self._finalized or self.status in ("done", "error"):
                return frame
            if self.stop_event.is_set() and self.source_kind == "webcam":
                return frame
            if frame is None or getattr(frame, "size", 0) == 0:
                return frame
            
            if self._size is not None:
                frame = resize_to(frame, self._size)
            else:
                self._size = (frame.shape[1], frame.shape[0])


            if self.status == "idle":
                self.status = "monitoring"
            self._saw_frames = True
            if self._t0 is None:
                self._t0 = time.time() - (float(t) if t is not None else 0.0)
            if t is None:
                t = time.time() - self._t0
            t = float(t)
            self._last_t = t
            self._frame_times.append(t)

            h, w = frame.shape[:2]
            if self._size is None:
                self._size = (w, h)
            self._frame_idx += 1
            do_detect = ((self._frame_idx - 1) % max(1, self.settings.frame_skip) == 0)
            if do_detect:
                dets = self.detector.predict(
                    frame, conf=self.settings.conf_th,
                    classes=set(self.settings.classes))
                self._last_dets = dets
            else:
                dets = self._last_dets
            seen = {d["cls"] for d in dets}

            for kind_ev, cls, ts, dur in self._detector.update(t, seen):
                if kind_ev == "START":
                    self._start_segment(cls, ts, t)
                else:
                    self._stop_segment(cls, ts, dur, t)

            active = self._detector.active()
            ann = annotate(frame, dets, active, self._detector.active_elapsed(t),
                           fps=self.fps_now() if self.source_kind != "file" else None,
                           t=t, rec=self.source_kind != "file")

            boxes_by_class = {
                cls: [d["xyxy"] for d in dets if d["cls"] == cls]
                for cls in self.settings.classes
            }
            for cls, writer in list(self._writers.items()):
                writer.write(ann, t, boxes_by_class.get(cls, []))

            self._buffer.push(ann, t, boxes_by_class)
            self._ensure_full(ann)
            if self._full is not None:
                self._full.write(ann, t, [])

            for det in dets:
                for rec in reversed(self.incidents):
                    if rec["class"] == det["cls"] and rec.get("end") is None:
                        rec["detections"][det["cls"]] = max(
                            rec["detections"].get(det["cls"], 0.0), det["conf"])
                        rec["confidence"] = max(
                            float(rec.get("confidence", 0.0)), det["conf"])
                        break

            self._latest = ann
            if time.time() - self._last_save > 2.0:
                self._last_save = time.time()
                self._save_events()
            return ann

    def _ensure_full(self, frame):
        if self._full is None:
            self._full = SegmentWriter(self._full_path, self._fps_guess,
                                       self._size, track_boxes=False)

    def _start_segment(self, cls, t_first, t_now):
        if cls in self._writers:
            return
        tag = hashlib.md5(f"{cls}{t_first:.2f}".encode()).hexdigest()[:6]
        path = self.session_dir / "segments" / f"{cls}_{int(t_first)}s_{tag}.mp4"
        writer = SegmentWriter(path, self._fps_guess, self._size,
                               track_boxes=True)
        for bt, bframe, boxes in self._buffer.flush():
            writer.write(bframe, bt, boxes.get(cls, []))
        self._writers[cls] = writer

        rec = {
            "id": len(self.incidents) + 1,
            "class": cls,
            "label": VIOLATIONS[cls]["label"],
            "start": float(t_first),
            "confirmed_at": float(t_now),
            "end": None,
            "duration": None,
            "detections": {},
            "confidence": 0.0,
            "video": None,
            "shot": None,
            "frames": 0,
            "fps": None,
            "student": None,
            "similarity": 0.0,
            "face_image": None,
            "note": "",
            "status": "active",
            "session_start": self.started_at.isoformat(),
            "source": self.source_label,
        }
        self.incidents.append(rec)
        self._save_events()

    def _stop_segment(self, cls, t_last, duration, t_now):
        writer = self._writers.pop(cls, None)
        if writer is None:
            return
        writer.close()
        rec = next((r for r in reversed(self.incidents)
                    if r["class"] == cls and r.get("end") is None), None)
        if rec is None:
            return
        fps = writer.actual_fps(self._fps_guess)
        rec.update(end=float(t_last), duration=float(duration),
                   video=str(writer.path), frames=writer.n, fps=float(fps),
                   status="closed", boxes=writer.boxes)
        if writer.shot_frame is not None:
            shot = self.session_dir / "frames" / f"shot_{writer.path.stem}.jpg"
            if imwrite(shot, writer.shot_frame):
                rec["shot"] = str(shot)
        self._save_events()


    def _finalize(self):
        with self.lock:
            if self._finalized:
                return
            self._finalized = True
            if not self._saw_frames and not self.incidents and self._full is None:
                if self.status != "error":
                    self.status = "done"
                return
            self.status = "stopping"
        try:
            with self.lock:
                t_end = self._last_t if self._last_t is not None else 0.0
                for cls, writer in list(self._writers.items()):
                    writer.close()
                    rec = next((r for r in reversed(self.incidents)
                                if r["class"] == cls and r.get("end") is None),
                               None)
                    if rec is not None:
                        fps = writer.actual_fps(self._fps_guess)
                        rec.update(
                            end=float(t_end),
                            duration=max(0.0, t_end - rec["start"]),
                            video=str(writer.path), frames=writer.n,
                            fps=float(fps), truncated=True, status="closed",
                            boxes=writer.boxes)
                        if writer.shot_frame is not None:
                            shot = (self.session_dir / "frames"
                                    / f"shot_{writer.path.stem}.jpg")
                            if imwrite(shot, writer.shot_frame):
                                rec["shot"] = str(shot)
                    self._writers.pop(cls, None)

                if self._full is not None:
                    self._full.close()
                    full_fps = self._full.actual_fps(self._fps_guess)
                    retime_video(self._full.path, full_fps)
                for rec in self.incidents:
                    if rec.get("video") and rec.get("fps"):
                        retime_video(rec["video"], rec["fps"])
                self._save_events()

            self.status = "analyzing"
            self.progress = 0.0
            total = len(self.incidents)
            for k, rec in enumerate(self.incidents):
                analyze_incident(
                    rec, self.face_engine, self.face_db,
                    self.settings.face_th, self.session_dir,
                    detector=self.detector)
                self.progress = (k + 1) / max(1, total)
                self._save_events()

            self.report_paths = build_reports(
                self.session_dir, self.incidents, self.started_at,
                self.source_label)
            self.status = "done"
            self.progress = 1.0
            self._save_events()
        except Exception as exc:
            self.status = "error"
            self.error = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
            try:
                self._save_events()
            except Exception:
                pass

    def _save_events(self):
        try:
            rows = []
            for rec in self.incidents:
                rows.append({k: v for k, v in rec.items() if k != "boxes"})
            tmp = self._events_path.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(rows, f, ensure_ascii=False, indent=2, default=str)
            tmp.replace(self._events_path)
        except Exception:
            pass


    def journal_rows(self):
        with self.lock:
            base = self.started_at
            now = self._last_t or 0.0
            rows = []
            for rec in self.incidents:
                start = float(rec.get("start", 0.0))
                end = rec.get("end")
                duration = (float(rec.get("duration") or 0.0) if end is not None
                            else max(0.0, now - start))
                t_from = (base + timedelta(seconds=start)).strftime("%H:%M:%S")
                student = rec.get("student")
                if student is None:
                    if self.status == "analyzing" and not rec.get("analyzed"):
                        who = "анализируется"
                    else:
                        who = "—"
                elif student == UNKNOWN:
                    who = UNKNOWN
                else:
                    who = student
                status = rec.get("status", "active")
                if status == "active":
                    status_text = "идёт"
                elif status == "done":
                    status_text = "готово"
                elif self.status == "analyzing" and not rec.get("analyzed"):
                    status_text = "анализируется"
                else:
                    status_text = "завершено"
                video = rec.get("video")
                rows.append({
                    "№": rec.get("id"),
                    "Время": t_from,
                    "Тип": rec.get("label") or VIOLATIONS.get(rec["class"], {}).get("label", rec["class"]),
                    "Длительность": f"{duration:.0f} с",
                    "Нарушитель": who,
                    "Видео": "есть" if video and Path(video).exists() else "—",
                    "Статус": status_text,
                })
            return rows

    def type_counts(self):
        with self.lock:
            return Counter(rec["class"] for rec in self.incidents)

    def video_options(self):
        with self.lock:
            base = self.started_at
            out = []
            for rec in self.incidents:
                video = rec.get("video")
                if not video or not Path(video).exists():
                    continue
                start = float(rec.get("start", 0.0))
                end = float(rec.get("end") or start)
                t_from = (base + timedelta(seconds=start)).strftime("%H:%M:%S")
                t_to = (base + timedelta(seconds=end)).strftime("%H:%M:%S")
                label = (f'№{rec.get("id")} · {rec.get("label")} · '
                         f"{t_from}–{t_to}")
                out.append((label, Path(video)))
            return out

    def full_video(self):
        return self._full_path if self._full_path.exists() else None

    def clear_journal(self):
        with self.lock:
            if self.is_busy():
                return False
            self.incidents.clear()
            self._detector.reset()
            self.report_paths = {}
            for sub in ("segments", "faces", "frames"):
                folder = self.session_dir / sub
                if folder.exists():
                    for p in folder.glob("*"):
                        if p.is_file():
                            try:
                                p.unlink()
                            except OSError:
                                pass
            self._save_events()
            return True


class WebcamController:

    def __init__(self, detector, face_engine, face_db):
        self.detector = detector
        self.face_engine = face_engine
        self.face_db = face_db
        self.lock = threading.RLock()
        self.monitor = None
        self.settings = Settings()

    def configure(self, settings):
        with self.lock:
            self.settings = settings

    def start(self):
        with self.lock:
            if self.monitor is not None and not self.monitor.is_finished():
                return self.monitor
            self.monitor = MonitorSession(
                self.settings, "webcam", "Веб-камера", new_session_dir(),
                self.detector, self.face_engine, self.face_db,
                source_label="Веб-камера")
            self.monitor.begin()
            return self.monitor

    def process(self, frame):
        with self.lock:
            monitor = self.monitor
            if monitor is None:
                monitor = self.start()
        if monitor.is_finished():
            return frame
        return monitor.process_frame(frame)

    def stop(self):
        with self.lock:
            monitor = self.monitor
        if monitor is not None:
            monitor.request_stop()

    def reset(self):
        with self.lock:
            monitor = self.monitor
            self.monitor = None
        if monitor is not None:
            monitor.request_stop()

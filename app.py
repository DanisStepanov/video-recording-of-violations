"""Система мониторинга дисциплины на занятиях — Streamlit-интерфейс.

Запуск: streamlit run app.py
"""

from functools import partial
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

from modules.config import (DEFAULT_BUFFER_AFTER, DEFAULT_CONF,
                            DEFAULT_FACE_TH, DEFAULT_FRAME_SKIP,
                            DEFAULT_MIN_DURATION, MODEL_PATH, UNKNOWN,
                            VIOLATIONS)
from modules.detector import YoloDetector
from modules.faces import FaceDB, FaceEngine
from modules.report import build_reports
from modules.tracker import MonitorSession, Settings, WebcamController
from modules.utils import new_session_dir, safe_filename

st.set_page_config(
    page_title="Мониторинг дисциплины",
    layout="wide",
    initial_sidebar_state="expanded",
)

RTC_CONFIGURATION = {
    "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
}
IMAGE_TYPES = ["jpg", "jpeg", "png", "bmp", "webp"]



@st.cache_resource(show_spinner="")
def get_detector():
    return YoloDetector(MODEL_PATH)


@st.cache_resource(show_spinner="")
def get_face_engine():
    return FaceEngine()


@st.cache_resource(show_spinner="")
def get_face_db():
    return FaceDB(face_engine=get_face_engine())



class WebcamProcessor(VideoProcessorBase):

    def __init__(self, controller):
        self.controller = controller

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        out = self.controller.process(img)
        return av.VideoFrame.from_ndarray(out, format="bgr24")

    def on_ended(self):
        self.controller.stop()
        



def init_state():
    if "webcam_controller" not in st.session_state:
        st.session_state.webcam_controller = WebcamController(
            get_detector(), get_face_engine(), get_face_db())
    if "monitor" not in st.session_state:
        st.session_state.monitor = None
    if "last_monitor" not in st.session_state:
        st.session_state.last_monitor = None
    if "webcam_factory" not in st.session_state:
        st.session_state.webcam_factory = partial(
            WebcamProcessor,
            controller=st.session_state.webcam_controller)


def monitor_for(source_kind):
    if source_kind == "Веб-камера":
        return st.session_state.webcam_controller.monitor
    return st.session_state.monitor


def any_busy_monitor():
    for monitor in (st.session_state.get("monitor"),
                    st.session_state.webcam_controller.monitor):
        if monitor is not None and monitor.is_busy():
            return monitor
    return None


def remember(monitor):
    if monitor is not None and st.session_state.get("last_monitor") is not monitor:
        st.session_state.last_monitor = monitor


def decode_image(data):
    if not data:
        return None
    arr = np.frombuffer(data, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def save_uploaded(uploaded, session_dir):
    path = Path(session_dir) / "source" / safe_filename(uploaded.name)
    path.write_bytes(uploaded.getvalue())
    return path



def render_video_frame(monitor):
    if monitor is None:
        st.info("Выберите источник видео и запустите мониторинг.")
        return
    frame = monitor.latest_frame()
    if frame is not None:
        st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB",
                 width="stretch")
    else:
        st.info("Ожидание кадров...")
    if monitor.is_busy():
        st.progress(min(1.0, max(0.0, monitor.progress)),
                    text=f"{monitor.status_text()}...")
    else:
        st.caption(f"Статус: {monitor.status_text()}")
    if monitor.error:
        st.error(monitor.error)


@st.fragment(run_every=0.4)
def render_video_live():
    monitor = st.session_state.get("monitor")
    if monitor is None:
        render_video_frame(None)
        return
    if not monitor.is_busy():
        st.rerun(scope="app")
        return
    render_video_frame(monitor)


def render_journal_body(monitor):
    st.subheader("Журнал нарушений")
    if monitor is None:
        st.info("Журнал пуст. Запустите мониторинг.")
        return

    rows = monitor.journal_rows()
    if rows:
        frame = pd.DataFrame(rows)
        st.dataframe(frame, hide_index=True, width="stretch",
                     height=min(430, 70 + 35 * len(rows)))
        active = sum(1 for r in rows if r["Статус"] == "идёт")
        done = sum(1 for r in rows if r["Статус"] == "готово")
        c1, c2, c3 = st.columns(3)
        c1.metric("Всего", len(rows))
        c2.metric("Идёт", active)
        c3.metric("Готово", done)
        counts = monitor.type_counts()
        if counts:
            chart = pd.DataFrame({
                "Тип": [VIOLATIONS[c]["label"] for c in counts],
                "Количество": list(counts.values()),
            })
            st.bar_chart(chart, x="Тип", y="Количество")
    else:
        st.info("Нарушений пока нет.")

    caption = f"Статус: {monitor.status_text()}"
    if monitor.status == "analyzing":
        caption += f" · {monitor.progress * 100:.0f}%"
    st.caption(caption)
    if monitor.error:
        st.error(monitor.error)


@st.fragment(run_every=1.0)
def render_journal_live():
    monitor = st.session_state.get("last_monitor")
    if monitor is None:
        render_journal_body(None)
        return
    if not monitor.is_busy():
        st.rerun(scope="app")
        return
    render_journal_body(monitor)


def render_report_body(monitor):
    st.subheader("Отчёт и файлы")
    if monitor is None:
        st.info("Отчёт появится после первой сессии мониторинга.")
        return

    st.caption(f"Сессия: {monitor.session_dir.name} · "
               f"статус: {monitor.status_text()}")
    if monitor.is_busy():
        st.progress(min(1.0, max(0.0, monitor.progress)),
                    text=f"{monitor.status_text()}...")
        st.info("Отчёт будет сформирован после остановки видео и анализа "
                "нарушителей.")

    rows = monitor.journal_rows()
    if rows:
        identified = sum(1 for r in rows if r["Нарушитель"] not in
                         ("—", "анализируется", UNKNOWN))
        unknown = sum(1 for r in rows if r["Нарушитель"] == UNKNOWN)
        c1, c2, c3 = st.columns(3)
        c1.metric("Всего нарушений", len(rows))
        c2.metric("Идентифицировано", identified)
        c3.metric("Не идентифицировано", unknown)
        st.dataframe(pd.DataFrame(rows), hide_index=True,
                     width="stretch",
                     height=min(430, 70 + 35 * len(rows)))
        counts = monitor.type_counts()
        if counts:
            chart = pd.DataFrame({
                "Тип": [VIOLATIONS[c]["label"] for c in counts],
                "Количество": list(counts.values()),
            })
            st.bar_chart(chart, x="Тип", y="Количество")

    paths = monitor.report_paths or {}
    docx_path = Path(paths["docx"]) if paths.get("docx") else None
    txt_path = Path(paths["txt"]) if paths.get("txt") else None
    suffix = monitor.session_dir.name

    if docx_path and docx_path.exists():
        st.download_button(
            "Скачать отчёт Word (.docx)",
            data=docx_path.read_bytes(),
            file_name="report.docx",
            mime=("application/vnd.openxmlformats-officedocument."
                  "wordprocessingml.document"),
            width="stretch",
            key=f"download_docx_{suffix}",
        )
    if txt_path and txt_path.exists():
        st.download_button(
            "Скачать отчёт TXT",
            data=txt_path.read_bytes(),
            file_name="report.txt",
            mime="text/plain",
            width="stretch",
            key=f"download_txt_{suffix}",
        )

    videos = monitor.video_options()
    if videos:
        labels = [label for label, _path in videos]
        choice = st.selectbox("Видеофрагмент нарушения", labels,
                              key=f"violation_video_choice_{suffix}")
        path = dict(videos)[choice]
        st.download_button(
            "Скачать выбранный видеофрагмент",
            data=path.read_bytes(),
            file_name=path.name,
            mime="video/mp4",
            width="stretch",
            key=f"download_segment_{suffix}",
        )
        st.caption(f"Файл: {path.name} · {path.stat().st_size / 1e6:.1f} МБ")

    full = monitor.full_video()
    if full is not None:
        st.download_button(
            "Скачать полную запись сессии",
            data=full.read_bytes(),
            file_name=full.name,
            mime="video/mp4",
            width="stretch",
            key=f"download_full_{suffix}",
        )

    if rows and not monitor.is_busy():
        if st.button("Сформировать отчёт заново",
                     key=f"rebuild_report_{suffix}"):
            monitor.report_paths = build_reports(
                monitor.session_dir, monitor.incidents,
                monitor.started_at, monitor.source_label)
            st.rerun()
    if monitor.error:
        st.error(monitor.error)


@st.fragment(run_every=1.0)
def render_report_live():
    monitor = st.session_state.get("last_monitor")
    if monitor is None:
        render_report_body(None)
        return
    if not monitor.is_busy():
        st.rerun(scope="app")
        return
    render_report_body(monitor)



def render_monitoring(source_kind, settings):
    controller = st.session_state.webcam_controller
    controller.configure(settings)
    left, right = st.columns([1.7, 1.0], gap="large")

    with left:
        if source_kind == "Веб-камера":
            ctx = webrtc_streamer(
                key="discipline-camera",
                mode=WebRtcMode.SENDRECV,
                video_processor_factory=st.session_state.webcam_factory,
                rtc_configuration=RTC_CONFIGURATION,
                media_stream_constraints={"video": {"width": {"ideal": 1280}, "height": {"ideal": 720}}, "audio": False},
                async_processing=True,
            )
            if ctx.state.playing:
                if controller.monitor is None:
                    controller.start()
                remember(controller.monitor)
            elif (controller.monitor is not None
                  and controller.monitor.status in ("idle", "monitoring")):
                controller.stop()
            st.caption("Нажмите START и разрешите доступ к камере. "
                       "STOP останавливает запись и запускает анализ.")
            if (controller.monitor is not None
                    and controller.monitor.is_finished()):
                st.info("Сессия камеры завершена. Нажмите «Новая сессия "
                        "камеры» в боковой панели, чтобы начать заново.")
        else:
            monitor = st.session_state.monitor
            if monitor is not None and monitor.is_busy():
                render_video_live()
            else:
                render_video_frame(monitor)

    with right:
        monitor = monitor_for(source_kind)
        remember(monitor)
        if monitor is not None and monitor.is_busy():
            render_journal_live()
        else:
            render_journal_body(monitor)


def render_faces(face_engine, face_db):
    st.subheader("Зарегистрированные студенты")
    names = face_db.names()
    st.caption(f"В базе: {len(names)}")
    if face_db.load_error:
        st.warning(f"База загружена с ошибкой: {face_db.load_error}")

    if names:
        cols = st.columns(3)
        for i, name in enumerate(names):
            with cols[i % 3]:
                with st.container(border=True):
                    photo = face_db.photo(name)
                    if photo is not None and Path(photo).exists():
                        st.image(str(photo), width=140)
                    else:
                        st.write("Фото нет")
                    st.markdown(f"**{name}**")
                    if st.button("Удалить", key=f"delete_face_{name}"):
                        face_db.remove(name)
                        st.rerun()
    else:
        st.info("База лиц пуста. Зарегистрируйте студента ниже.")

    st.divider()
    st.subheader("Регистрация студента")
    name = st.text_input("Имя студента", key="register_name")
    files = st.file_uploader(
        "Фотографии (на каждой — ровно одно лицо)",
        type=IMAGE_TYPES, accept_multiple_files=True, key="register_files")
    use_camera = st.toggle("Снять веб-камерой", key="register_camera_toggle")
    camera_photo = (st.camera_input("Снимок", key="register_camera")
                    if use_camera else None)

    if st.button("Зарегистрировать", type="primary", key="register_button"):
        images = [decode_image(f.getvalue()) for f in files or []]
        if camera_photo is not None:
            images.append(decode_image(camera_photo.getvalue()))
        images = [img for img in images if img is not None]
        if not name.strip():
            st.error("Укажите имя студента.")
        elif not images:
            st.error("Добавьте хотя бы одну фотографию.")
        else:
            with st.spinner("Ищу лица и считаю эмбеддинги..."):
                count, errors = face_db.register(name.strip(), images,
                                                 face_engine)
            if count:
                st.success(f"Студент «{name.strip()}» зарегистрирован "
                           f"по {count} фото.")
                st.rerun()
            for error in errors:
                st.warning(error)

    st.divider()
    st.subheader("Импорт базы из первой части")
    pkl = st.file_uploader("Файл faces_db.pkl", type=["pkl"],
                           key="faces_db_upload")
    if pkl is not None and st.button("Загрузить базу", key="load_faces_db"):
        try:
            with st.spinner("Читаю базу..."):
                count = face_db.load_from_bytes(pkl.getvalue())
            st.success(f"Загружено студентов: {count}")
            st.rerun()
        except Exception as exc:
            st.error(f"Не удалось прочитать базу: {exc}")

    if st.button("Пересобрать базу из папки students",
                 key="rebuild_faces_db"):
        with st.spinner("Обрабатываю фотографии из students..."):
            count = face_db.rebuild_from_students(save=True)
        st.success(f"В базе студентов: {count}")
        st.rerun()


def render_report_tab():
    monitor = st.session_state.get("last_monitor")
    if monitor is not None and monitor.is_busy():
        render_report_live()
    else:
        render_report_body(monitor)



def build_sidebar():
    st.sidebar.header("Настройки")
    busy_monitor = any_busy_monitor()
    active = busy_monitor is not None
    source_kind = st.sidebar.radio(
        "Источник видео",
        ["Веб-камера", "Видеофайл", "URL"],
        disabled=active,
        key="source_kind",
    )

    uploaded = None
    url = ""
    if source_kind == "Видеофайл":
        uploaded = st.sidebar.file_uploader(
            "Видеофайл", type=["mp4", "avi", "mov", "mkv"],
            disabled=active, key="video_upload")
    elif source_kind == "URL":
        url = st.sidebar.text_input(
            "URL потока или видео", placeholder="rtsp://... или https://...",
            disabled=active, key="video_url")

    st.sidebar.divider()
    st.sidebar.subheader("Параметры детекции")
    conf = st.sidebar.slider("Порог уверенности", 0.1, 1.0,
                             DEFAULT_CONF, 0.05, disabled=active,
                             key="conf_th")
    min_duration = st.sidebar.slider(
        "Минимальная длительность нарушения, с", 0.0, 10.0,
        DEFAULT_MIN_DURATION, 0.5, disabled=active, key="min_duration")
    buffer_after = st.sidebar.slider(
        "Буфер записи после нарушения, с", 1.0, 30.0,
        DEFAULT_BUFFER_AFTER, 0.5, disabled=active, key="buffer_after")
    frame_skip = st.sidebar.slider("Пропуск кадров", 1, 5,
                                   DEFAULT_FRAME_SKIP, 1, disabled=active,
                                   key="frame_skip")
    face_th = st.sidebar.slider("Порог сходства лиц", 0.1, 0.9,
                                DEFAULT_FACE_TH, 0.05, disabled=active,
                                key="face_th")

    st.sidebar.markdown("**Типы нарушений**")
    classes = []
    for cls, rule in VIOLATIONS.items():
        if st.sidebar.checkbox(rule["label"], value=True,
                               disabled=active, key=f"class_{cls}"):
            classes.append(cls)
    if not classes:
        st.sidebar.warning("Выберите хотя бы один тип нарушения.")

    settings = Settings(
        conf_th=conf,
        min_duration=min_duration,
        buffer_after=buffer_after,
        frame_skip=frame_skip,
        face_th=face_th,
        classes=tuple(classes),
    )

    st.sidebar.divider()
    if source_kind == "Веб-камера":
        if st.sidebar.button("Новая сессия камеры", disabled=active,
                             width="stretch", key="reset_webcam"):
            st.session_state.webcam_controller.reset()
            st.session_state.last_monitor = None
            st.rerun()
    else:
        if st.sidebar.button("Запустить мониторинг", type="primary",
                             disabled=active or not classes,
                             width="stretch", key="start_monitor"):
            start_monitor(source_kind, settings, uploaded, url)

    if st.sidebar.button("Остановить", disabled=not active,
                         width="stretch", key="stop_monitor"):
        if busy_monitor is not None:
            busy_monitor.request_stop()
        st.rerun()

    last = st.session_state.get("last_monitor")
    if st.sidebar.button("Очистить журнал", disabled=active,
                         width="stretch", key="clear_journal"):
        if last is not None:
            last.clear_journal()
        st.rerun()

    st.sidebar.caption("CSV не используется: журнал и отчёт скачиваются "
                       "в TXT и DOCX.")
    return source_kind, settings, uploaded, url, active


def start_monitor(source_kind, settings, uploaded, url):
    if source_kind == "Видеофайл":
        if uploaded is None:
            st.sidebar.error("Загрузите видеофайл.")
            return
        session_dir = new_session_dir()
        source = save_uploaded(uploaded, session_dir)
        kind = "file"
        label = f"Видеофайл: {uploaded.name}"
    else:
        if not str(url).strip():
            st.sidebar.error("Введите URL потока или видео.")
            return
        session_dir = new_session_dir()
        source = str(url).strip()
        kind = "url"
        label = f"URL: {source}"

    monitor = MonitorSession(
        settings, kind, source, session_dir,
        get_detector(), get_face_engine(), get_face_db(),
        source_label=label)
    st.session_state.monitor = monitor
    st.session_state.last_monitor = monitor
    monitor.start()
    st.rerun()



if not MODEL_PATH.exists():
    st.error(f"Не найдена модель: {MODEL_PATH}. Положите best.pt в корень "
             f"проекта или в models/.")
    st.stop()

init_state()
face_engine = get_face_engine()
face_db = get_face_db()

source_kind, settings, uploaded, url, active = build_sidebar()

st.title("Система мониторинга дисциплины")
st.caption("Детекция нарушений в реальном времени, журнал, анализ нарушителя "
           "по лицу и отчёт Word.")

tab_monitor, tab_faces, tab_report = st.tabs(
    ["Мониторинг", "База лиц", "Отчёт и файлы"])

with tab_monitor:
    render_monitoring(source_kind, settings)
with tab_faces:
    render_faces(face_engine, face_db)
with tab_report:
    render_report_tab()



import shutil
from datetime import datetime, timedelta
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt

from .config import ROOT, UNKNOWN, VIOLATIONS
from .utils import extract_middle_frame, hms


def _base_time(incidents, started_at):
    if started_at is not None:
        return started_at
    for inc in incidents:
        if inc.get("session_start"):
            try:
                return datetime.fromisoformat(inc["session_start"])
            except ValueError:
                pass
    return datetime.now()


def _times(inc, base):
    start = float(inc.get("start", 0.0))
    end = float(inc.get("end", 0.0) or 0.0)
    return ((base + timedelta(seconds=start)).strftime("%H:%M:%S"),
            (base + timedelta(seconds=end)).strftime("%H:%M:%S"))


def _who(inc):
    who = inc.get("student") or UNKNOWN
    if who == UNKNOWN and inc.get("note"):
        return f"{UNKNOWN} ({inc['note']})"
    return who


def _confidence(inc):
    return float(inc.get("detections", {}).get(inc["class"], 0.0))


def build_report_text(session_dir, incidents, started_at=None,
                      source_label=None):
    session_dir = Path(session_dir)
    base = _base_time(incidents, started_at)
    lines = []
    lines.append("=" * 72)
    lines.append("                 ОТЧЁТ О НАРУШЕНИЯХ ДИСЦИПЛИНЫ")
    lines.append(f"                 Дата: {base:%Y-%m-%d}")
    if incidents:
        end_all = max(float(i.get("end", 0.0) or 0.0) for i in incidents)
        lines.append(
            f"                 Время мониторинга: {base:%H:%M:%S} - "
            f"{(base + timedelta(seconds=end_all)):%H:%M:%S}")
    lines.append(f"                 Сессия: {session_dir.name}")
    lines.append("=" * 72)

    for n, inc in enumerate(incidents, 1):
        t_from, t_to = _times(inc, base)
        who = _who(inc)
        fi = inc.get("face_image")
        video = inc.get("video")
        duration = float(inc.get("duration") or 0.0)
        lines.append(f"№{n}. НАРУШЕНИЕ")
        lines.append("-" * 72)
        lines.append(f"  Время:        {t_from} - {t_to} ({duration:.0f} сек)")
        lines.append(f"  Тип:          {inc.get('label', inc['class'])} "
                     f"({inc['class']})")
        lines.append(f"  Нарушитель:   {who}")
        lines.append(f"  Видеозапись:  segments/{Path(video).name}"
                     if video else "  Видеозапись:  —")
        lines.append(f"  Фото лица:    faces/{Path(fi).name}"
                     if fi else "  Фото лица:    —")
        lines.append(f"  Уверенность:  {_confidence(inc):.0%}")
        lines.append(f"  Сходство:     {inc.get('similarity', 0):.0%}"
                     if fi else "  Сходство:     —")
        lines.append("-" * 72)

    identified = sum(1 for i in incidents
                     if i.get("student") not in (None, UNKNOWN))
    lines += ["=" * 72, "                      ИТОГО", "=" * 72,
              f"  Всего нарушений:     {len(incidents)}",
              f"  Идентифицировано:    {identified}",
              f"  Не идентифицировано: {len(incidents) - identified}",
              "", "  По типам:"]
    for cls, rule in VIOLATIONS.items():
        count = sum(1 for i in incidents if i["class"] == cls)
        if count:
            lines.append(f"    - {rule['label']:24} {count}")
    lines.append("=" * 72)

    text = "\n".join(lines)
    (session_dir / "report.txt").write_text(text, encoding="utf-8")
    return text


def build_report_docx(session_dir, incidents, started_at=None,
                      source_label=None):
    session_dir = Path(session_dir)
    base = _base_time(incidents, started_at)
    end_all = (max(float(i.get("end", 0.0) or 0.0) for i in incidents)
               if incidents else 0.0)
    identified = sum(1 for i in incidents
                     if i.get("student") not in (None, UNKNOWN))

    doc = Document()
    doc.styles["Normal"].font.name = "Times New Roman"
    doc.styles["Normal"].font.size = Pt(12)

    doc.add_heading("Отчёт о нарушениях дисциплины",
                    level=0).alignment = WD_ALIGN_PARAGRAPH.CENTER

    info = doc.add_table(rows=0, cols=2)
    info.style = "Table Grid"
    for key, value in [
        ("Дата", f"{base:%d.%m.%Y}"),
        ("Время мониторинга",
         f"{base:%H:%M:%S} - {(base + timedelta(seconds=end_all)):%H:%M:%S}"
         if incidents else "-"),
        ("Источник", (source_label or
                      (incidents[0].get("source") if incidents else "-"))),
        ("Сессия", session_dir.name),
    ]:
        cells = info.add_row().cells
        cells[0].text, cells[1].text = key, str(value)
        cells[0].paragraphs[0].runs[0].bold = True

    doc.add_paragraph()
    doc.add_heading("Итоги", level=1)
    summary = doc.add_table(rows=1, cols=2)
    summary.style = "Table Grid"
    summary.rows[0].cells[0].text = "Показатель"
    summary.rows[0].cells[1].text = "Значение"
    for cell in summary.rows[0].cells:
        for run in cell.paragraphs[0].runs:
            run.bold = True
    for key, value in [("Всего нарушений", len(incidents)),
                       ("Идентифицировано", identified),
                       ("Не идентифицировано", len(incidents) - identified)]:
        cells = summary.add_row().cells
        cells[0].text, cells[1].text = key, str(value)

    types = [(rule["label"], sum(1 for i in incidents if i["class"] == cls))
             for cls, rule in VIOLATIONS.items()]
    types = [(label, count) for label, count in types if count]
    if types:
        doc.add_paragraph()
        table = doc.add_table(rows=1, cols=2)
        table.style = "Table Grid"
        table.rows[0].cells[0].text = "Тип нарушения"
        table.rows[0].cells[1].text = "Количество"
        for cell in table.rows[0].cells:
            for run in cell.paragraphs[0].runs:
                run.bold = True
        for label, count in types:
            cells = table.add_row().cells
            cells[0].text, cells[1].text = label, str(count)

    if not incidents:
        doc.add_paragraph()
        doc.add_paragraph("Нарушений за время мониторинга не зафиксировано.")

    frames_dir = session_dir / "frames"
    frames_dir.mkdir(exist_ok=True)

    for n, inc in enumerate(incidents, 1):
        if n > 1:
            doc.add_page_break()

        label = (inc.get("label")
                 or VIOLATIONS.get(inc["class"], {}).get("label", inc["class"]))
        doc.add_heading(f"Нарушение №{n}. {label}", level=1)
        t_from, t_to = _times(inc, base)
        fi = inc.get("face_image")
        who = _who(inc)
        video = inc.get("video")
        duration = float(inc.get("duration") or 0.0)

        table = doc.add_table(rows=0, cols=2)
        table.style = "Table Grid"
        rows = [
            ("Время", f"{t_from} - {t_to} ({duration:.0f} сек)"),
            ("Тип нарушения", f"{label} ({inc['class']})"),
            ("Нарушитель", who),
            ("Сходство с базой",
             f"{inc.get('similarity', 0):.0%}" if fi else "-"),
            ("Уверенность детекции", f"{_confidence(inc):.0%}"),
            ("Видеозапись",
             f"segments/{Path(video).name}" if video else "-"),
            ("Фото лица", f"faces/{Path(fi).name}" if fi else "-"),
        ]
        for key, value in rows:
            cells = table.add_row().cells
            cells[0].text, cells[1].text = key, str(value)
            cells[0].paragraphs[0].runs[0].bold = True

        shots = []
        shot = inc.get("shot")
        if shot and Path(shot).exists():
            shots.append((f"Кадр нарушения {t_from}", Path(shot)))
        elif video and Path(video).exists():
            fp = frames_dir / f"frame_{n:03d}.jpg"
            if extract_middle_frame(video, fp):
                shots.append(("Кадр из видеозаписи", fp))
        if fi and Path(fi).exists():
            shots.append(("Лицо нарушителя", Path(fi)))

        for caption, path in shots:
            doc.add_paragraph()
            doc.add_picture(str(path),
                            width=Cm(14) if path.name.startswith("shot_")
                            else Cm(8))
            paragraph = doc.add_paragraph(caption)
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            if paragraph.runs:
                paragraph.runs[0].italic = True

    docx_path = session_dir / "report.docx"
    doc.save(str(docx_path))
    return docx_path


def build_reports(session_dir, incidents, started_at=None, source_label=None):
    session_dir = Path(session_dir)
    build_report_text(session_dir, incidents, started_at, source_label)
    docx_path = build_report_docx(session_dir, incidents, started_at,
                                  source_label)

    for name in ("report.txt", "report.docx"):
        try:
            shutil.copy2(session_dir / name, ROOT / name)
        except (PermissionError, OSError):
            pass

    return {"txt": session_dir / "report.txt", "docx": docx_path}

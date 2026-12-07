
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "best.pt"
if not MODEL_PATH.exists():
    MODEL_PATH = ROOT / "models" / "best.pt"

STUDENTS_DIR = ROOT / "students"
DB_PATH = ROOT / "database" / "faces_db.pkl"
OUT_ROOT = ROOT / "outputs"

IMG_SIZE = 640
PRE_BUFFER = 3.0         
GAP = 1.0                 

DEFAULT_CONF = 0.35
DEFAULT_MIN_DURATION = 5.0
DEFAULT_BUFFER_AFTER = 3.0
DEFAULT_FACE_TH = 0.30
DEFAULT_FRAME_SKIP = 1

UNKNOWN = "Неизвестный"

VIOLATIONS = {
    "closed_eyes": {"label": "Сон на занятии", "color": (0, 0, 255)},
    "cell phone": {"label": "Использование телефона", "color": (0, 165, 255)},
    "bottle": {"label": "НАПИТКИ", "color": (255, 0, 0)},
    "food": {"label": "ЕДА", "color": (0, 220, 0)},
}

CLASS_ALIASES = {
    "phone": "cell phone",
    "mobile phone": "cell phone",
    "sleeping": "closed_eyes",
    "sleep": "closed_eyes",
    "water": "bottle",
    "drink": "bottle",
}

FACE_KNOWN_COLOR = (0, 220, 0)     
FACE_UNKNOWN_COLOR = (0, 165, 255)  

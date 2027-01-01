"""Central configuration and theme constants for Student Feedback Analytics & Intelligence System."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
RAW_XLSX_PATH = DATA_DIR / "raw_student_feedback.xlsx"
RAW_CSV_PATH = DATA_DIR / "raw_student_feedback.csv"
CLEANED_STUDENT_CSV_PATH = DATA_DIR / "cleaned_student_feedback.csv"
CLEANED_ASPECT_CSV_PATH = DATA_DIR / "cleaned_aspect_feedback.csv"
CLEANING_REPORT_PATH = DATA_DIR / "cleaning_summary.json"

ML_DIR = BASE_DIR / "ml"
SAVED_MODELS_DIR = ML_DIR / "saved_models"

OUTPUTS_DIR = BASE_DIR / "outputs"
EDA_CHARTS_DIR = OUTPUTS_DIR / "charts"
MODEL_EVAL_DIR = OUTPUTS_DIR / "model_evaluation"

ASSETS_DIR = BASE_DIR / "assets"
STYLE_CSS_PATH = ASSETS_DIR / "style.css"

# Exact canonical aspects in dataset order
ASPECT_SPECS = [
    {
        "key": "teaching",
        "label": "Teaching",
        "short_label": "Teaching",
        "description": "Lecture delivery, faculty interaction, subject grip, and punctuality.",
        "col_indices": (0, 1),
    },
    {
        "key": "coursecontent",
        "label": "Course Content",
        "short_label": "Course Content",
        "description": "Curriculum depth, subject relevance, and availability of study materials.",
        "col_indices": (2, 3),
    },
    {
        "key": "examination",
        "label": "Examination",
        "short_label": "Examination",
        "description": "Exam pattern, marks distribution, MCQ/OMR transparency, and paper checking.",
        "col_indices": (4, 5),
    },
    {
        "key": "labwork",
        "label": "Lab Work",
        "short_label": "Lab Work",
        "description": "Practical sessions, equipment availability, lab hours, and viva/CA evaluation.",
        "col_indices": (6, 7),
    },
    {
        "key": "library_facilities",
        "label": "Library Facilities",
        "short_label": "Library",
        "description": "Book stock availability, loan period, rules, seating, and digital PCs.",
        "col_indices": (8, 9),
    },
    {
        "key": "extracurricular",
        "label": "Extracurricular",
        "short_label": "Extracurricular",
        "description": "Campus events, sports opportunities, scheduling, and student participation.",
        "col_indices": (10, 11),
    },
]

ASPECT_KEYS = [spec["key"] for spec in ASPECT_SPECS]
ASPECT_LABELS = {spec["key"]: spec["label"] for spec in ASPECT_SPECS}
ASPECT_DESCRIPTIONS = {spec["key"]: spec["description"] for spec in ASPECT_SPECS}

SENTIMENT_MAP = {
    1: "Positive",
    0: "Neutral",
    -1: "Negative",
}
SENTIMENT_INV_MAP = {v: k for k, v in SENTIMENT_MAP.items()}
SENTIMENT_ORDER = ["Positive", "Neutral", "Negative"]

# Warm Beige & Brown Dashboard Theme
THEME = {
    "background": "#F5F0E7",
    "card": "#FFFDF8",
    "secondary": "#E8DED0",
    "primary": "#9B7653",
    "primary_dark": "#7B5B3E",
    "dark_text": "#493A2B",
    "muted_text": "#7A6A58",
    "border": "#DFD3C2",
    "success": "#66856A",
    "warning": "#C18A48",
    "negative": "#A8574C",
    "neutral": "#9E907E",
}

ASPECT_PALETTE = [
    "#9B7653",
    "#66856A",
    "#C18A48",
    "#7E6551",
    "#A68B6B",
    "#5E747F",
]

RANDOM_STATE = 42

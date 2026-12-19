"""Central configuration: paths, constants and shared defaults.

All paths are built with ``pathlib`` relative to the project root, so the
project works on any machine without hard-coded locations.
"""
from __future__ import annotations

from pathlib import Path

APP_NAME = "Fake News Detection System"
APP_VERSION = "1.0.0"

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT_DIR / "dataset"
MODELS_DIR = ROOT_DIR / "models"
DATABASE_DIR = ROOT_DIR / "database"
REPORTS_DIR = ROOT_DIR / "reports"
ASSETS_DIR = ROOT_DIR / "assets"
LOGS_DIR = ROOT_DIR / "logs"

FAKE_CSV = DATASET_DIR / "Fake.csv"
TRUE_CSV = DATASET_DIR / "True.csv"
WELFAKE_CSV = DATASET_DIR / "WELFake_Dataset.csv"
PROCESSED_CSV = DATASET_DIR / "processed_news.csv"
DATASET_REPORT_JSON = DATASET_DIR / "dataset_report.json"

MODEL_PATH = MODELS_DIR / "fake_news_model.pkl"
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.pkl"
METRICS_PATH = MODELS_DIR / "model_metrics.json"
MODEL_CONFIG_PATH = MODELS_DIR / "model_config.json"
CANDIDATE_MODELS_DIR = MODELS_DIR / "candidates"

DB_PATH = DATABASE_DIR / "fake_news.db"
SETTINGS_PATH = ROOT_DIR / "app_settings.json"
LOG_PATH = LOGS_DIR / "app.log"
ICON_PATH = ASSETS_DIR / "icon.png"

# Label encoding used everywhere inside this project.
LABEL_FAKE = 1
LABEL_REAL = 0
LABEL_NAMES = {LABEL_FAKE: "Potentially Fake", LABEL_REAL: "Potentially Real"}
TEXT_FAKE = LABEL_NAMES[LABEL_FAKE]
TEXT_REAL = LABEL_NAMES[LABEL_REAL]

# Input limits (validation).
MIN_WORDS_HEADLINE = 3
MIN_WORDS_ARTICLE = 20
MAX_TEXT_FILE_BYTES = 5 * 1024 * 1024        # 5 MB for TXT files
MAX_CSV_FILE_BYTES = 500 * 1024 * 1024       # 500 MB for CSV files
MAX_CHARS_PER_ARTICLE = 200_000
MAX_BATCH_ROWS = 100_000
CSV_CHUNK_SIZE = 2_000
ALLOWED_TEXT_EXT = {".txt"}
ALLOWED_CSV_EXT = {".csv"}

DISCLAIMER_SHORT = (
    "This result reflects language patterns learned from a training dataset. "
    "It does NOT verify whether the article is factually true or false. "
    "Always check claims with independent fact-checkers."
)
CONFIDENCE_NOTE = "Model confidence is not the probability that the article is factually true or false."

FACT_CHECK_LINKS = [
    ("Snopes", "https://www.snopes.com/"),
    ("PolitiFact", "https://www.politifact.com/"),
    ("FactCheck.org", "https://www.factcheck.org/"),
    ("Reuters Fact Check", "https://www.reuters.com/fact-check/"),
    ("AFP Fact Check", "https://www.afp.com/en/afp-fact-check"),
    ("Rumor Scanner (Bangladesh)", "https://rumorscanner.com/"),
]

DATASET_SOURCES = {
    "ISOT": "https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset",
    "WELFake": "https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification",
}
KAGGLE_HANDLES = {
    "ISOT": "clmentbisaillon/fake-and-real-news-dataset",
    "WELFake": "saurabhshahane/fake-news-classification",
}


def ensure_directories() -> None:
    """Create runtime folders if they do not exist yet."""
    for folder in (DATASET_DIR, MODELS_DIR, DATABASE_DIR, REPORTS_DIR, ASSETS_DIR, LOGS_DIR):
        folder.mkdir(parents=True, exist_ok=True)

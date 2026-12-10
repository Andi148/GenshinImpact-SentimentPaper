"""Centralized configuration for the Genshin Impact 7.3 ABSA NLP pipeline."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
FIGURES_DIR = BASE_DIR / "figures"
MODELS_DIR = BASE_DIR / "models"

# Multi-video YouTube sources: {"short_label": "https://www.youtube.com/watch?v=..."}
# Tambahkan URL video ke-2 dan ke-3 sesuai kebutuhan penelitian.
VIDEO_SOURCES: dict[str, str] = {
    "special_program_7_3": "https://www.youtube.com/watch?v=Zi0amxcAoqs",
    "special_program_7_2": "https://youtu.be/8XhQlIxJzUk?si=TQyB9bs7H0wzd0vI",
    "special_program_7_1": "https://youtu.be/fSwBYIeAieo?si=25Yu9hjohDKFmWMK",
}
MAX_COMMENTS_PER_VIDEO = 2000

# Backward-compatible aliases
DEFAULT_VIDEO_URL = next(iter(VIDEO_SOURCES.values()))
DEFAULT_TARGET_COMMENTS = MAX_COMMENTS_PER_VIDEO

DEFAULT_SORT_BY = "popular"  # "popular" (top/relevan) or "recent"
DEFAULT_MIN_WORDS = 3
DEFAULT_STEMMER = "snowball"  # "snowball" or "porter"

RAW_COMMENTS_PATH = DATA_DIR / "raw_comments.csv"
SCRAPE_STATS_PATH = DATA_DIR / "scrape_stats.json"
PREPROCESSED_COMMENTS_PATH = DATA_DIR / "preprocessed_comments.csv"

ABSA_REVIEW_PATH = DATA_DIR / "absa_for_manual_review.csv"
ABSA_GENERAL_PATH = DATA_DIR / "absa_general_comments.csv"
TRAIN_ABSA_PATH = DATA_DIR / "train_absa.csv"
TEST_ABSA_PATH = DATA_DIR / "test_absa.csv"

BEST_MODEL_PATH = MODELS_DIR / "best_absa_model.joblib"
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"

LANGDETECT_SEED = 42

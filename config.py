"""Shared configuration, schema constants, thresholds, and local-only runtime guards."""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Filesystem paths (100% local)
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent
MODELS_DIR: Path = BASE_DIR / "models"
OUTPUTS_DIR: Path = BASE_DIR / "outputs"

DEFAULT_CATEGORIES_PATH: Path = BASE_DIR / "categories.json"
DEFAULT_DATA_PATH: Path = BASE_DIR / "categorized_messages.csv"

OUTPUT_CATEGORIZED_CSV: Path = OUTPUTS_DIR / "categorized_results.csv"
OUTPUT_EVALUATION_MD: Path = OUTPUTS_DIR / "evaluation_metrics.md"
OUTPUT_EXPLAINABILITY_MD: Path = OUTPUTS_DIR / "explainability_report.md"
OUTPUT_SUMMARY_MD: Path = OUTPUTS_DIR / "message_summary.md"
OUTPUT_VISUALIZATIONS_PDF: Path = OUTPUTS_DIR / "visualizations_report.pdf"

# ---------------------------------------------------------------------------
# Model identifiers & local-first execution flags
# ---------------------------------------------------------------------------
EMBEDDING_MODEL_NAME: str = os.environ.get(
    "EMBEDDING_MODEL_PATH", "BAAI/bge-base-en-v1.5"
)
SENTIMENT_MODEL_NAME: str = os.environ.get(
    "SENTIMENT_MODEL_PATH", "cardiffnlp/twitter-roberta-base-sentiment-latest"
)
LOCAL_FILES_ONLY: bool = os.environ.get("LOCAL_FILES_ONLY", "true").lower() in (
    "1",
    "true",
    "yes",
)

# ---------------------------------------------------------------------------
# Canonical CSV / DataFrame column names
# ---------------------------------------------------------------------------
# Core & parsed text columns
PARENT_COL: str = "parent_name"
TEXT_COL: str = "message"
CLEANED_TEXT_COL: str = "cleaned_message"

# Temporal columns
DATETIME_UTC_COL: str = "datetime_utc"
TIMESTAMP_EPOCH_COL: str = "timestamp_epoch"
DATE_COL: str = "date"
TIME_COL: str = "time"
HOUR_COL: str = "hour_of_day"
DOW_COL: str = "day_of_week"
DAY_NAME_COL: str = "day_name"
IS_WEEKEND_COL: str = "is_weekend"
ORIGINAL_TZ_COL: str = "original_tz"

TEMPORAL_COLS: tuple[str, ...] = (
    DATETIME_UTC_COL,
    TIMESTAMP_EPOCH_COL,
    DATE_COL,
    TIME_COL,
    HOUR_COL,
    DOW_COL,
    IS_WEEKEND_COL,
    ORIGINAL_TZ_COL,
    DAY_NAME_COL,
)

# Sentiment columns
ROBERTA_NEG_COL: str = "roberta_negative"
ROBERTA_NEU_COL: str = "roberta_neutral"
ROBERTA_POS_COL: str = "roberta_positive"
SENTIMENT_LABEL_COL: str = "sentiment_label"
SENTIMENT_COMPOUND_COL: str = "sentiment_compound"

SENTIMENT_COLS: tuple[str, ...] = (
    ROBERTA_NEG_COL,
    ROBERTA_NEU_COL,
    ROBERTA_POS_COL,
    SENTIMENT_LABEL_COL,
    SENTIMENT_COMPOUND_COL,
)

# Ground-truth manual label columns (preserved intact; never overwritten)
LEGACY_LABEL_COL: str = "message_category"
GT_CAT_1_COL: str = "category_1"
GT_CAT_2_COL: str = "category_2"

# Model prediction output columns
PRED_CAT_1_COL: str = "pred_category_1"
PRED_CAT_2_COL: str = "pred_category_2"
PRED_CAT_1_SCORE_COL: str = "pred_cat_1_score"
PRED_CAT_2_SCORE_COL: str = "pred_cat_2_score"
PRED_CAT_1_EXP_COL: str = "pred_cat_1_explanation"
HOSTILITY_OVERRIDE_COL: str = "hostility_override"

# ---------------------------------------------------------------------------
# Special label names & classification thresholds
# ---------------------------------------------------------------------------
HOSTILITY_LABEL: str = "Hostility"
NO_SECONDARY_LABEL: str = "No Secondary Category"
UNCLASSIFIED_LABEL: str = "Unclassified"
OTHER_LABEL: str = "Other"
CHILD_REDACTION_TOKEN: str = "[CHILD]"

PRIMARY_THRESHOLD: float = 0.0
SECONDARY_RATIO: float = 0.88
OTHER_PENALTY: float = 0.08
HOSTILITY_THRESHOLD: float = 0.55

# ---------------------------------------------------------------------------
# Monochrome visualization palette (legal / court-ready grayscale)
# ---------------------------------------------------------------------------
MONOCHROME_PALETTE: tuple[str, ...] = (
    "#111111",
    "#555555",
    "#888888",
    "#B8B8B8",
    "#DCDCDC",
)


def sort_parent_labels(labels: list[str] | tuple[str, ...]) -> list[str]:
    """Return parent labels in deterministic canonical order (Parent A, Parent B, ..., Unknown Parent)."""

    def _sort_key(label: str) -> tuple[int, str]:
        cleaned = str(label).strip()
        low = cleaned.lower()
        if low == "unknown parent":
            return (2, low)
        if low.startswith("parent "):
            suffix = cleaned[7:].strip().upper()
            return (0, suffix.zfill(4) if suffix.isdigit() else suffix)
        return (1, low)

    unique = list(dict.fromkeys(str(lbl).strip() for lbl in labels))
    return sorted(unique, key=_sort_key)


def configure_local_environment() -> None:
    """Disable cloud telemetry and external analytics across Gradio and HuggingFace."""
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["DO_NOT_TRACK"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if LOCAL_FILES_ONLY:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def resolve_local_model_path(model_name_or_path: str) -> str:
    """Prefer an existing local directory under ./models/ or direct filesystem path."""
    direct = Path(model_name_or_path)
    if direct.exists():
        return str(direct)

    safe_dir_name = model_name_or_path.replace("/", "--")
    for candidate in (
        MODELS_DIR / model_name_or_path,
        MODELS_DIR / safe_dir_name,
        MODELS_DIR / Path(model_name_or_path).name,
    ):
        if candidate.exists():
            return str(candidate)

    return model_name_or_path


def ensure_outputs_dir(output_dir: Path | str = OUTPUTS_DIR) -> Path:
    """Create the local outputs directory if it does not already exist."""
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path

"""Multi-format ingestion (.pdf, .csv, .txt), temporal normalization, cleaning,
deterministic Parent A / Parent B attribution, and child/PII redaction.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

from dateutil import parser as _dateutil_parser
import pandas as pd

import config

try:
    import emoji as _emoji_lib
except ImportError:  # pragma: no cover - optional fallback if emoji is absent
    _emoji_lib = None

# Standard timezone abbreviation UTC offsets (seconds) — fixes pandas 3.x returning NaT on EST/EDT/CST/PST
_TZ_OFFSETS: dict[str, int] = {
    "UTC": 0,
    "GMT": 0,
    "Z": 0,
    "EST": -5 * 3600,
    "EDT": -4 * 3600,
    "ET": -5 * 3600,
    "CST": -6 * 3600,
    "CDT": -5 * 3600,
    "CT": -6 * 3600,
    "MST": -7 * 3600,
    "MDT": -6 * 3600,
    "MT": -7 * 3600,
    "PST": -8 * 3600,
    "PDT": -7 * 3600,
    "PT": -8 * 3600,
    "AKST": -9 * 3600,
    "AKDT": -8 * 3600,
    "HST": -10 * 3600,
    "AST": -4 * 3600,
    "ADT": -3 * 3600,
}

_TZ_ABBR_RE = re.compile(
    r"\b(" + "|".join(sorted(_TZ_OFFSETS.keys(), key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# PII & child name redaction patterns
# ---------------------------------------------------------------------------
_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?1[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}(?!\d)"
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_ADDRESS_RE = re.compile(
    r"\b\d{1,5}\s+[A-Za-z0-9.'\-\s]{2,35}\s+"
    r"(?:Rd|Road|St|Street|Ave|Avenue|Blvd|Boulevard|Dr|Drive|Ln|Lane|Ct|Court|Way|Pl|Place)\.?\b",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Timestamp, header, and portal-block patterns (shared across PDF & TXT)
# ---------------------------------------------------------------------------
_PAGE_BOILERPLATE_RE = re.compile(
    r"^(?:page\s+\d+(?:\s+of\s+\d+)?|printed\s+on\s+.+|exported\s+from\s+.+|"
    r"ourfamilywizard|talkingparents|appclose|confidential\s+record|\d+\s*/\s*\d+)$",
    re.IGNORECASE,
)

_DIVIDER_RE = re.compile(r"^[-_=*•·\u2014\u2013]{3,}$")

# Reusable date / time regex building blocks
_WEEKDAY_OPT = r"(?:(?:Mon|Tue|Tues|Wed|Thu|Thur|Thurs|Fri|Sat|Sun)[a-z]*\.?,?\s+)?"
_MONTH_NAME = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?"
_DATE_PART = (
    rf"(?:\d{{4}}[-/]\d{{1,2}}[-/]\d{{1,2}}|"
    rf"\d{{1,2}}[-/]\d{{1,2}}[-/]\d{{2,4}}|"
    rf"{_MONTH_NAME}\s+\d{{1,2}},?\s+\d{{2,4}}|"
    rf"\d{{1,2}}\s+{_MONTH_NAME}\s+\d{{2,4}})"
)
_TIME_PART = (
    r"\d{1,2}:\d{2}(?::\d{2})?"
    r"(?:\s*(?:[APap]\.?[Mm]\.?))?"
    r"(?:\s*(?:[A-Za-z]{2,5}|[+-]\d{2}:?\d{2}))?"
)
_FULL_TS_PART = rf"{_WEEKDAY_OPT}{_DATE_PART}(?:(?:[T,\s]+|(?:\s+(?:at|@)\s+)){_TIME_PART})?"

# Portal metadata fields (OFW / TalkingParents / AppClose / email-style exports)
_FROM_FIELD_RE = re.compile(
    rf"^(?:from|sent\s+by|sender|author)\s*:\s*(?P<sender>.+?)(?:\s+(?:on|at|sent)\s*[:\-]?\s*(?P<timestamp>{_FULL_TS_PART}))?$",
    re.IGNORECASE,
)
_SENT_DATE_FIELD_RE = re.compile(
    r"^(?:sent|date|date\s*/\s*time|timestamp|time\s+sent)\s*:\s*(?P<timestamp>.+)$",
    re.IGNORECASE,
)
_TIME_FIELD_RE = re.compile(
    r"^(?:time)\s*:\s*(?P<time>.+)$",
    re.IGNORECASE,
)
# Explicitly ignored metadata lines so "To:" / "Viewed by:" NEVER cause role reversal
_IGNORED_META_FIELD_RE = re.compile(
    r"^(?:to|recipient|viewed|first\s+viewed|last\s+viewed|read\s+by|status|"
    r"attachments?|message\s+id|thread\s+id|record\s+id|subject)\s*:\s*.*$",
    re.IGNORECASE,
)
_BODY_PREFIX_RE = re.compile(r"^(?:message|body|text)\s*:\s*(?P<body>.*)$", re.IGNORECASE)

# Standalone date or timestamp line (with optional decorative dashes/brackets)
_STANDALONE_TS_RE = re.compile(
    rf"^[\[\(\-_=•·\s]*(?P<timestamp>{_FULL_TS_PART})[\]\)\-_=•·\s]*$",
    re.IGNORECASE,
)
_DATE_ONLY_RE = re.compile(rf"^{_WEEKDAY_OPT}{_DATE_PART}$", re.IGNORECASE)
_TIME_ONLY_RE = re.compile(rf"^{_TIME_PART}$", re.IGNORECASE)
_EMBEDDED_TS_RE = re.compile(
    rf"(?P<timestamp>{_WEEKDAY_OPT}{_DATE_PART}(?:(?:[T,\s]+|(?:\s+(?:at|@)\s+)){_TIME_PART})?)",
    re.IGNORECASE,
)

# Inline single-line or multi-line message headers
_INLINE_HEADER_PATTERNS: tuple[re.Pattern[str], ...] = (
    # [2026-10-12 08:14:22 EST] [Parent A]: msg  OR  [11/09/2026 8:15 AM EST] Name: msg
    re.compile(
        rf"^\[(?P<timestamp>{_WEEKDAY_OPT}{_DATE_PART}(?:[T,\s]+|\s+(?:at|@)\s+){_TIME_PART})\]\s*[-–—|]?\s*\[?(?P<parent>[^:\]\n]{{1,60}})\]?:\s*(?P<message>.*)$",
        re.IGNORECASE,
    ),
    # Unbracketed timestamp with explicit separator: 11/09/2026, 8:15 AM - Name: msg
    re.compile(
        rf"^(?P<timestamp>{_WEEKDAY_OPT}{_DATE_PART}(?:[T,\s]+|\s+(?:at|@)\s+){_TIME_PART})\s*[-–—|]\s*\[?(?P<parent>[^:\]\n]{{1,60}})\]?:\s*(?P<message>.*)$",
        re.IGNORECASE,
    ),
    # Date-only inline header: [11/09/2026] Name: msg  OR  11/09/2026 - Name: msg
    re.compile(
        rf"^\[?(?P<timestamp>{_WEEKDAY_OPT}{_DATE_PART})\]?\s*[-–—|]\s*\[?(?P<parent>[^:\]\n]{{1,60}})\]?:\s*(?P<message>.*)$",
        re.IGNORECASE,
    ),
    # Header without trailing colon (message body on subsequent lines): 11/09/2026 8:15 AM - Name
    re.compile(
        rf"^\[?(?P<timestamp>{_WEEKDAY_OPT}{_DATE_PART}(?:[T,\s]+|\s+(?:at|@)\s+){_TIME_PART})\]?\s*[-–—|]\s*(?P<parent>[A-Za-z][A-Za-z0-9 .,'-]{{1,45}}?)\s*(?P<message>)$",
        re.IGNORECASE,
    ),
    # Name (11/09/2026 8:15 AM EST): msg  OR  Name [11/09/2026 8:15 AM]: msg
    re.compile(
        rf"^(?P<parent>[^(\[:\n]{{1,60}})\s*[\(\[](?P<timestamp>{_FULL_TS_PART})[\)\]]\s*[:\-–—|]?\s*(?P<message>.*)$",
        re.IGNORECASE,
    ),
    # Name | 11/09/2026 8:15 AM | msg  OR  Name - 11/09/2026 8:15 AM: msg  OR  Name, 11/09/2026 8:15 AM: msg
    re.compile(
        rf"^(?P<parent>[A-Za-z][A-Za-z0-9 .'-]{{1,45}}?)\s*(?:\||[-–—]|,|\s{{2,}})\s*(?P<timestamp>{_WEEKDAY_OPT}{_DATE_PART}(?:[T,\s]+|\s+(?:at|@)\s+){_TIME_PART})\s*(?:\||:|[-–—])?\s*(?P<message>.*)$",
        re.IGNORECASE,
    ),
)

# Time-only inline headers (paired with sticky date divider lines like "--- 11/09/2026 ---")
_TIME_ONLY_HEADER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        rf"^\[(?P<time>{_TIME_PART})\]\s*[-–—|]?\s*\[?(?P<parent>[A-Za-z][A-Za-z0-9 .'-]{{1,45}}?)\]?:\s*(?P<message>.*)$",
        re.IGNORECASE,
    ),
    re.compile(
        rf"^(?P<time>{_TIME_PART})\s*[-–—|]\s*\[?(?P<parent>[A-Za-z][A-Za-z0-9 .'-]{{1,45}}?)\]?:\s*(?P<message>.*)$",
        re.IGNORECASE,
    ),
    re.compile(
        rf"^(?P<parent>[A-Za-z][A-Za-z0-9 .'-]{{1,45}}?)\s*[\(\[](?P<time>{_TIME_PART})[\)\]]\s*[:\-–—|]?\s*(?P<message>.*)$",
        re.IGNORECASE,
    ),
)

# Plain "Speaker Name: message" (used immediately after a standalone timestamp or sticky date header)
_PLAIN_SPEAKER_LINE_RE = re.compile(
    r"^(?P<parent>[A-Za-z][A-Za-z0-9 .'-]{1,45}):\s*(?P<message>.*)$"
)

_ALREADY_ANONYMIZED_RE = re.compile(r"^parent\s+([a-z0-9]+)$", re.IGNORECASE)

_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    config.PARENT_COL: (
        "parent_name",
        "sender",
        "from",
        "sent_by",
        "author",
        "parent",
        "speaker",
        "name",
    ),
    config.TEXT_COL: (
        "message",
        "text",
        "body",
        "content",
        "sms",
        "message_text",
        "message_body",
    ),
    config.DATETIME_UTC_COL: (
        "datetime_utc",
        "datetime",
        "timestamp",
        "sent_at",
        "sent",
        "date_time",
        "created_at",
    ),
    config.DATE_COL: (
        "date",
        "sent_date",
        "message_date",
    ),
    config.TIME_COL: (
        "time",
        "sent_time",
        "message_time",
    ),
}


@dataclass(frozen=True)
class _PositionedLine:
    """A single visual line reconstructed from PDF word bounding boxes."""

    page_num: int
    top: float
    bottom: float
    x0: float
    x1: float
    page_width: float
    text: str


# ---------------------------------------------------------------------------
# Categories loader
# ---------------------------------------------------------------------------
def load_categories(
    categories_path: Path | str = config.DEFAULT_CATEGORIES_PATH,
) -> tuple[dict[str, dict[str, str]], list[str], list[str]]:
    """Load topic definitions from categories.json in numeric key order."""
    path = Path(categories_path)
    with path.open("r", encoding="utf-8") as handle:
        raw_categories: dict[str, dict[str, str]] = json.load(handle)

    ordered_keys = sorted(raw_categories.keys(), key=lambda k: int(k))
    categories = {str(idx): raw_categories[k] for idx, k in enumerate(ordered_keys)}

    clean_labels = [
        categories[str(i)]["name"].strip() for i in range(len(categories))
    ]
    category_definitions = [
        f"{categories[str(i)]['name'].strip()}: {categories[str(i)]['definition'].strip()}"
        for i in range(len(categories))
    ]
    return categories, clean_labels, category_definitions


# ---------------------------------------------------------------------------
# Text cleaning & redaction
# ---------------------------------------------------------------------------
def clean_message_text(text: str) -> str:
    """Normalize SMS/co-parenting message text consistently with the existing pipeline."""
    if not isinstance(text, str):
        text = "" if pd.isna(text) else str(text)

    cleaned = text.strip()
    if _emoji_lib is not None:
        cleaned = _emoji_lib.demojize(cleaned, delimiters=(" ", " "))
        cleaned = cleaned.replace("_", " ")

    cleaned = (
        cleaned.replace("\u2019", "")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2013", "")
        .replace("\u2014", " ")
    )
    cleaned = re.sub(r"\?{2,}", " ???", cleaned)
    cleaned = re.sub(r"!{2,}", " !!!", cleaned)
    cleaned = re.sub(r"[:()\"%$]", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _parse_name_list(raw: str | Iterable[str] | None) -> list[str]:
    """Parse a comma/semicolon-separated string or iterable of names into clean entries."""
    if raw is None:
        return []
    if isinstance(raw, str):
        parts = re.split(r"[,;\n]+", raw)
    else:
        parts = [str(item) for item in raw]
    cleaned: list[str] = []
    seen: set[str] = set()
    for part in parts:
        val = re.sub(r"\s+", " ", part).strip()
        if val and val.lower() not in seen:
            cleaned.append(val)
            seen.add(val.lower())
    # Sort longest-first so full names ("Leo James") match before first names ("Leo")
    cleaned.sort(key=len, reverse=True)
    return cleaned


def redact_child_names(
    text: str,
    child_names: str | Iterable[str] | None,
    token: str = config.CHILD_REDACTION_TOKEN,
) -> str:
    """Redact child name(s) including possessive forms (e.g., Leo's -> [CHILD]'s)."""
    if not isinstance(text, str):
        text = "" if pd.isna(text) else str(text)
    names = _parse_name_list(child_names)
    if not names:
        return text

    redacted = text
    for name in names:
        escaped = re.escape(name)
        # Replace possessive forms first (straight or curly apostrophe)
        redacted = re.sub(
            rf"\b{escaped}(?:'s|\u2019s)\b",
            f"{token}'s",
            redacted,
            flags=re.IGNORECASE,
        )
        # Replace standalone name occurrences
        redacted = re.sub(
            rf"\b{escaped}\b",
            token,
            redacted,
            flags=re.IGNORECASE,
        )
    return redacted


def redact_pii(
    text: str,
    names_to_redact: str | Iterable[str] | None = None,
) -> str:
    """Redact phone numbers, emails, SSNs, street addresses, and optional extra names."""
    if not isinstance(text, str):
        text = "" if pd.isna(text) else str(text)

    redacted = _EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    redacted = _SSN_RE.sub("[REDACTED_SSN]", redacted)
    redacted = _PHONE_RE.sub("[REDACTED_PHONE]", redacted)
    redacted = _ADDRESS_RE.sub("[REDACTED_ADDRESS]", redacted)

    for name in _parse_name_list(names_to_redact):
        escaped = re.escape(name)
        redacted = re.sub(
            rf"\b{escaped}(?:'s|\u2019s)\b",
            "[REDACTED_NAME]'s",
            redacted,
            flags=re.IGNORECASE,
        )
        redacted = re.sub(
            rf"\b{escaped}\b",
            "[REDACTED_NAME]",
            redacted,
            flags=re.IGNORECASE,
        )
    return redacted


# ---------------------------------------------------------------------------
# Deterministic Parent A / Parent B attribution (anti-reversal)
# ---------------------------------------------------------------------------
def _normalize_speaker_key(name: str) -> str:
    """Normalize sender strings for deterministic alias comparison."""
    cleaned = re.sub(r"\s+", " ", str(name)).strip()
    # Strip trailing parenthetical annotations like "(Mother)" or email brackets "<a@b.com>"
    cleaned = re.sub(r"<[^>]+>", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" :-–—|[]")
    return cleaned.lower()


def _matches_alias(raw_sender: str, aliases: Sequence[str]) -> bool:
    """Return True if raw_sender matches any user-specified alias for a parent."""
    norm_sender = _normalize_speaker_key(raw_sender)
    if not norm_sender:
        return False
    for alias in aliases:
        norm_alias = _normalize_speaker_key(alias)
        if not norm_alias:
            continue
        if norm_sender == norm_alias:
            return True
        # Match whole word/name token when user supplies first name ("Sarah") and export has "Sarah Jenkins"
        if re.search(rf"\b{re.escape(norm_alias)}\b", norm_sender):
            return True
        if re.search(rf"\b{re.escape(norm_sender)}\b", norm_alias):
            return True
    return False


def anonymize_parents(
    df: pd.DataFrame,
    parent_col: str = config.PARENT_COL,
    parent_a_name: str | Iterable[str] | None = None,
    parent_b_name: str | Iterable[str] | None = None,
    custom_mapping: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Deterministically map sender identities to Parent A / Parent B without role reversal.

    Attribution priority:
    1. Explicit `custom_mapping` entries (if provided).
    2. Explicit user-provided `parent_a_name` / `parent_b_name` (supports comma-separated
       aliases per parent; Parent A aliases always map to 'Parent A' and Parent B aliases
       always map to 'Parent B', regardless of message order).
    3. Existing canonical labels (`Parent A`, `Parent B`, etc., case-insensitive) are
       preserved as-is and NEVER swapped even if `Parent B` appears on row 0.
    4. Any remaining unmapped real speaker names are sorted alphabetically (case-insensitive)
       before assigning the next available `Parent <Letter>` label, preventing order-dependent
       role flips between exports or date slices.
    """
    out = df.copy()
    if parent_col not in out.columns:
        out[parent_col] = "Unknown Parent"
        return out, {}

    raw_series = (
        out[parent_col]
        .fillna("Unknown Parent")
        .astype(str)
        .apply(lambda v: re.sub(r"\s+", " ", v).strip() or "Unknown Parent")
    )
    unique_raw = list(dict.fromkeys(raw_series.tolist()))

    # Group raw variants that share the same normalized key (e.g., "Alice Smith" vs "alice smith")
    key_to_display: dict[str, str] = {}
    for raw in unique_raw:
        key = _normalize_speaker_key(raw)
        if key not in key_to_display:
            key_to_display[key] = raw

    parent_a_aliases = _parse_name_list(parent_a_name)
    parent_b_aliases = _parse_name_list(parent_b_name)

    key_to_canonical: dict[str, str] = {}
    used_labels: set[str] = set()

    # Pass 1: Explicit custom_mapping
    if custom_mapping:
        for raw_k, target in custom_mapping.items():
            norm_k = _normalize_speaker_key(raw_k)
            key_to_canonical[norm_k] = target
            used_labels.add(target)

    # Pass 2: Explicit Parent A / Parent B user inputs (exact match before substring match)
    for norm_k, disp in key_to_display.items():
        if norm_k in key_to_canonical:
            continue
        if norm_k == "unknown parent":
            key_to_canonical[norm_k] = "Unknown Parent"
            continue

        # Exact normalized alias check first to avoid ambiguity (e.g. shared surname "Jenkins")
        exact_a = any(_normalize_speaker_key(a) == norm_k for a in parent_a_aliases)
        exact_b = any(_normalize_speaker_key(b) == norm_k for b in parent_b_aliases)
        if exact_a and not exact_b:
            key_to_canonical[norm_k] = "Parent A"
            used_labels.add("Parent A")
            continue
        if exact_b and not exact_a:
            key_to_canonical[norm_k] = "Parent B"
            used_labels.add("Parent B")
            continue

        # Whole-token alias match (only if unambiguous between Parent A and Parent B)
        match_a = _matches_alias(disp, parent_a_aliases)
        match_b = _matches_alias(disp, parent_b_aliases)
        if match_a and not match_b:
            key_to_canonical[norm_k] = "Parent A"
            used_labels.add("Parent A")
            continue
        if match_b and not match_a:
            key_to_canonical[norm_k] = "Parent B"
            used_labels.add("Parent B")
            continue

    # Pass 3: Preserve already-anonymized canonical labels ("Parent A", "Parent B", ...)
    for norm_k, disp in key_to_display.items():
        if norm_k in key_to_canonical:
            continue
        m = _ALREADY_ANONYMIZED_RE.match(disp.strip())
        if m:
            canonical = f"Parent {m.group(1).upper()}"
            key_to_canonical[norm_k] = canonical
            used_labels.add(canonical)

    # Pass 4: Deterministic alphabetical assignment for any remaining real names
    remaining_keys = sorted(
        k for k in key_to_display if k not in key_to_canonical
    )
    # Reserve "Parent A" if user explicitly named Parent A (even if 0 messages in this file),
    # and likewise reserve "Parent B" if user explicitly named Parent B.
    reserved = set(used_labels)
    if parent_a_aliases:
        reserved.add("Parent A")
    if parent_b_aliases:
        reserved.add("Parent B")

    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    next_idx = 0
    for norm_k in remaining_keys:
        while True:
            candidate = (
                f"Parent {letters[next_idx]}"
                if next_idx < len(letters)
                else f"Parent {next_idx + 1}"
            )
            next_idx += 1
            if candidate not in reserved:
                key_to_canonical[norm_k] = candidate
                reserved.add(candidate)
                break

    display_mapping: dict[str, str] = {
        key_to_display[k]: key_to_canonical[k]
        for k in sorted(
            key_to_display.keys(),
            key=lambda k: (
                config.sort_parent_labels([key_to_canonical[k]])[0],
                k,
            ),
        )
    }

    out[parent_col] = raw_series.map(
        lambda v: key_to_canonical.get(_normalize_speaker_key(v), "Unknown Parent")
    )
    return out, display_mapping


# ---------------------------------------------------------------------------
# Column standardization & temporal extraction
# ---------------------------------------------------------------------------
def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map common alias column names to canonical schema without overwriting existing columns."""
    out = df.copy()
    lower_lookup = {
        re.sub(r"[\s\-]+", "_", str(c).lower().strip()): c for c in out.columns
    }
    rename_map: dict[str, str] = {}

    for canonical, aliases in _COLUMN_ALIASES.items():
        if canonical in out.columns:
            continue
        for alias in aliases:
            if alias in lower_lookup:
                rename_map[lower_lookup[alias]] = canonical
                break

    if rename_map:
        out = out.rename(columns=rename_map)
    return out


def _parse_single_timestamp(
    raw_value: object,
    default_tz: str = "EST",
) -> tuple[datetime | None, str]:
    """Parse a single timestamp string reliably across US TZ abbreviations, 'at', and mixed formats.

    Returns `(utc_datetime_or_none, detected_tz_label)`.
    """
    if raw_value is None or (isinstance(raw_value, float) and pd.isna(raw_value)):
        return None, default_tz
    if isinstance(raw_value, (pd.Timestamp, datetime)):
        dt = raw_value.to_pydatetime() if isinstance(raw_value, pd.Timestamp) else raw_value
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc), default_tz
        return dt.astimezone(timezone.utc), default_tz

    text = str(raw_value).strip()
    if not text or text.lower() in ("nan", "nat", "none", "<na>"):
        return None, default_tz

    cleaned = text.strip("[]()-_=•· \t")
    cleaned = re.sub(r"\s+(?:at|@)\s+", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\ba\.m\.?\b", "AM", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bp\.m\.?\b", "PM", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    tz_match = _TZ_ABBR_RE.search(cleaned)
    detected_tz = tz_match.group(1).upper() if tz_match else default_tz

    dt: datetime | None = None
    try:
        dt = _dateutil_parser.parse(cleaned, tzinfos=_TZ_OFFSETS, fuzzy=False)
    except (ValueError, OverflowError, TypeError):
        # Retry with fuzzy parsing only if an actual date token exists
        m_emb = _EMBEDDED_TS_RE.search(cleaned)
        if m_emb:
            try:
                dt = _dateutil_parser.parse(
                    m_emb.group("timestamp"), tzinfos=_TZ_OFFSETS, fuzzy=True
                )
            except (ValueError, OverflowError, TypeError):
                dt = None

    if dt is None:
        return None, detected_tz

    if dt.tzinfo is None:
        dt_utc = dt.replace(tzinfo=timezone.utc)
    else:
        dt_utc = dt.astimezone(timezone.utc)

    return dt_utc, detected_tz


def _extract_embedded_timestamp(text: str) -> str:
    """Best-effort extraction of an embedded date/timestamp from message text as a fallback."""
    if not text:
        return ""
    m = _EMBEDDED_TS_RE.search(str(text))
    return m.group("timestamp").strip() if m else ""


def extract_temporal_features(
    df: pd.DataFrame,
    default_tz: str = "EST",
) -> pd.DataFrame:
    """Populate temporal columns robustly across all date/time formats and US timezones."""
    out = df.copy()

    if (
        all(col in out.columns for col in config.TEMPORAL_COLS)
        and out[config.DATETIME_UTC_COL].notna().all()
        and out[config.DATE_COL].notna().all()
        and out[config.HOUR_COL].notna().all()
        and out[config.DAY_NAME_COL].notna().all()
    ):
        return out

    # Assemble best raw timestamp candidate per row
    raw_candidates: list[object] = []
    has_dt_col = config.DATETIME_UTC_COL in out.columns
    has_date_col = config.DATE_COL in out.columns
    has_time_col = config.TIME_COL in out.columns
    has_text_col = config.TEXT_COL in out.columns

    for idx in out.index:
        candidate: object = None
        if has_dt_col:
            val = out.at[idx, config.DATETIME_UTC_COL]
            if pd.notna(val) and str(val).strip():
                candidate = val
        if candidate is None and has_date_col and has_time_col:
            d_val = out.at[idx, config.DATE_COL]
            t_val = out.at[idx, config.TIME_COL]
            if pd.notna(d_val) and str(d_val).strip():
                t_str = str(t_val).strip() if pd.notna(t_val) else ""
                candidate = f"{str(d_val).strip()} {t_str}".strip()
        if candidate is None and has_date_col:
            d_val = out.at[idx, config.DATE_COL]
            if pd.notna(d_val) and str(d_val).strip():
                candidate = d_val
        raw_candidates.append(candidate)

    parsed_dts: list[datetime | None] = []
    detected_tzs: list[str] = []

    for pos, (idx, candidate) in enumerate(zip(out.index, raw_candidates)):
        dt_utc, tz_lbl = _parse_single_timestamp(candidate, default_tz=default_tz)
        # Fallback: check if message text itself contains an embedded timestamp
        if dt_utc is None and has_text_col:
            emb = _extract_embedded_timestamp(str(out.at[idx, config.TEXT_COL]))
            if emb:
                dt_utc, tz_lbl = _parse_single_timestamp(emb, default_tz=default_tz)
        parsed_dts.append(dt_utc)
        detected_tzs.append(tz_lbl)

    if any(dt is not None for dt in parsed_dts):
        out[config.DATETIME_UTC_COL] = [
            dt.strftime("%Y-%m-%d %H:%M:%S+00:00") if dt is not None else pd.NA
            for dt in parsed_dts
        ]
        out[config.TIMESTAMP_EPOCH_COL] = pd.Series(
            [int(dt.timestamp()) if dt is not None else pd.NA for dt in parsed_dts],
            index=out.index,
            dtype="Int64",
        )
        out[config.DATE_COL] = [
            dt.strftime("%Y-%m-%d") if dt is not None else pd.NA for dt in parsed_dts
        ]
        out[config.TIME_COL] = [
            dt.strftime("%H:%M:%S") if dt is not None else pd.NA for dt in parsed_dts
        ]
        out[config.HOUR_COL] = pd.Series(
            [dt.hour if dt is not None else pd.NA for dt in parsed_dts],
            index=out.index,
            dtype="Int64",
        )
        out[config.DOW_COL] = pd.Series(
            [dt.weekday() if dt is not None else pd.NA for dt in parsed_dts],
            index=out.index,
            dtype="Int64",
        )
        out[config.DAY_NAME_COL] = [
            dt.strftime("%A") if dt is not None else pd.NA for dt in parsed_dts
        ]
        out[config.IS_WEEKEND_COL] = pd.Series(
            [(1 if dt.weekday() >= 5 else 0) if dt is not None else pd.NA for dt in parsed_dts],
            index=out.index,
            dtype="Int64",
        )
        if config.ORIGINAL_TZ_COL not in out.columns or out[config.ORIGINAL_TZ_COL].isna().all():
            out[config.ORIGINAL_TZ_COL] = detected_tzs
    else:
        for col in config.TEMPORAL_COLS:
            if col not in out.columns:
                out[col] = pd.NA

    return out


def normalize_ground_truth_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize existing two-label manual ground truth columns without overwriting them."""
    out = df.copy()
    if config.GT_CAT_1_COL in out.columns:
        out[config.GT_CAT_1_COL] = (
            out[config.GT_CAT_1_COL]
            .where(out[config.GT_CAT_1_COL].notna(), pd.NA)
            .apply(lambda v: str(v).strip() if pd.notna(v) and str(v).strip() else pd.NA)
        )
        if config.GT_CAT_2_COL not in out.columns:
            out[config.GT_CAT_2_COL] = config.NO_SECONDARY_LABEL
        else:
            out[config.GT_CAT_2_COL] = out[config.GT_CAT_2_COL].apply(
                lambda v: str(v).strip()
                if pd.notna(v) and str(v).strip()
                else config.NO_SECONDARY_LABEL
            )
    elif config.LEGACY_LABEL_COL in out.columns:
        out[config.LEGACY_LABEL_COL] = (
            out[config.LEGACY_LABEL_COL]
            .where(out[config.LEGACY_LABEL_COL].notna(), pd.NA)
            .apply(lambda v: str(v).strip() if pd.notna(v) and str(v).strip() else pd.NA)
        )
    return out


# ---------------------------------------------------------------------------
# Unified Structured Message Block Parser (shared by TXT & PDF extraction)
# ---------------------------------------------------------------------------
_METADATA_KEYWORDS: frozenset[str] = frozenset(
    {
        "to",
        "from",
        "sent",
        "date",
        "time",
        "subject",
        "viewed",
        "first viewed",
        "last viewed",
        "status",
        "attachments",
        "attachment",
        "message",
        "body",
        "text",
        "note",
        "http",
        "https",
    }
)


def _extract_date_portion(ts_str: str) -> str:
    """Extract just the date component from a timestamp string to track sticky date dividers."""
    m = re.search(_DATE_PART, ts_str, re.IGNORECASE)
    return m.group(0).strip() if m else ""


def _looks_like_speaker_name(line: str) -> bool:
    """Return True if a standalone line looks like a person or parent header (not sentence prose)."""
    s = line.strip()
    if not s or len(s) > 45:
        return False
    if any(ch in s for ch in ".?!;:()[]{}<>/@#"):
        return False
    if s.lower() in _METADATA_KEYWORDS:
        return False
    words = s.split()
    if not (1 <= len(words) <= 4):
        return False
    # Require Title Case, ALL CAPS, or "Parent X" style tokens
    return all(w[0].isupper() or w.isdigit() for w in words if w)


def _parse_structured_lines(lines: Sequence[str]) -> list[dict[str, str]]:
    """Parse ordered text lines into message records preserving sender, timestamp, and multi-line bodies.

    Supports:
    - Portal header blocks (`From:` / `Sent:` / `Date:` + `Time:` / `To:` / `Viewed:` — strictly
      attributing messages to `From:` and ignoring `To:` / `Viewed:` to prevent Parent A/B reversal)
    - Inline timestamped headers (`[11/09/2026 8:15 AM EST] Name: msg`, `11/09/2026, 8:15 AM - Name: msg`,
      `11/09/2026 at 8:15 AM - Name`, `Name (11/09/2026 8:15 AM): msg`, `Name | 11/09/2026 8:15 AM | msg`)
    - Two-line headers (`Name` followed by `Timestamp`, or `Timestamp` followed by `Name`)
    - Sticky date divider lines (`--- 11/09/2026 ---`, `Monday, November 9, 2026`) paired with
      time-only headers (`8:15 AM - Name: msg`, `Name (8:15 AM): msg`) or `Name: msg` lines
    - Standalone timestamp lines immediately above `Name: msg` lines
    - Multi-line wrapped message continuations
    """
    # Preserve blank-line boundaries while collapsing internal whitespace
    normalized_lines: list[str] = [
        re.sub(r"\s+", " ", str(raw)).strip() for raw in lines
    ]

    records: list[dict[str, str]] = []
    pending_ts: str = ""
    current_date_str: str = ""
    current: dict[str, str] | None = None
    in_portal_block: bool = False
    after_break: bool = True

    def _flush_current() -> None:
        nonlocal current
        if current is not None:
            body = re.sub(r"\s+", " ", current[config.TEXT_COL]).strip()
            if body:
                current[config.TEXT_COL] = body
                records.append(current)
            current = None

    def _next_nonempty_index(start_idx: int) -> int | None:
        for j in range(start_idx, len(normalized_lines)):
            cand = normalized_lines[j]
            if cand and not _PAGE_BOILERPLATE_RE.match(cand) and not _DIVIDER_RE.match(cand):
                return j
        return None

    idx = 0
    n_lines = len(normalized_lines)
    while idx < n_lines:
        line = normalized_lines[idx]
        idx += 1

        if not line:
            after_break = True
            continue
        if _PAGE_BOILERPLATE_RE.match(line) or _DIVIDER_RE.match(line):
            after_break = True
            continue

        # 1. Portal metadata: From / Sender / Sent by (always starts a new message record)
        m_from = _FROM_FIELD_RE.match(line)
        if m_from:
            _flush_current()
            sender = m_from.group("sender").strip()
            inline_ts = (m_from.group("timestamp") or "").strip()
            chosen_ts = inline_ts or pending_ts or current_date_str
            if inline_ts:
                d = _extract_date_portion(inline_ts)
                if d:
                    current_date_str = d
            current = {
                config.DATETIME_UTC_COL: chosen_ts,
                config.PARENT_COL: sender,
                config.TEXT_COL: "",
            }
            pending_ts = ""
            in_portal_block = True
            after_break = False
            continue

        # 2. Portal metadata: Sent / Date / Timestamp
        m_sent = _SENT_DATE_FIELD_RE.match(line)
        if m_sent:
            ts_val = m_sent.group("timestamp").strip()
            d = _extract_date_portion(ts_val)
            if d:
                current_date_str = d
            if current is not None and (
                not current[config.DATETIME_UTC_COL]
                or _DATE_ONLY_RE.match(current[config.DATETIME_UTC_COL])
            ):
                current[config.DATETIME_UTC_COL] = ts_val
            else:
                pending_ts = ts_val
            after_break = False
            continue

        # 2b. Portal metadata: standalone Time: field (combine with existing Date)
        m_time_fld = _TIME_FIELD_RE.match(line)
        if m_time_fld:
            t_val = m_time_fld.group("time").strip()
            if current is not None:
                base_date = _extract_date_portion(current[config.DATETIME_UTC_COL]) or current_date_str
                current[config.DATETIME_UTC_COL] = (
                    f"{base_date} {t_val}".strip() if base_date else t_val
                )
            elif pending_ts:
                base_date = _extract_date_portion(pending_ts) or current_date_str
                pending_ts = f"{base_date} {t_val}".strip() if base_date else t_val
            elif current_date_str:
                pending_ts = f"{current_date_str} {t_val}".strip()
            after_break = False
            continue

        # 3. Portal metadata to strictly ignore (To:, Viewed:, Subject:, Attachments:, etc.)
        if _IGNORED_META_FIELD_RE.match(line):
            after_break = False
            continue

        # 4. Explicit "Message:" / "Body:" label inside a portal block
        m_body = _BODY_PREFIX_RE.match(line)
        if m_body and current is not None and in_portal_block:
            rest = m_body.group("body").strip()
            if rest:
                current[config.TEXT_COL] = f"{current[config.TEXT_COL]} {rest}".strip()
            after_break = False
            continue

        # 5. Inline full-timestamped message header
        matched_inline = False
        for pattern in _INLINE_HEADER_PATTERNS:
            m = pattern.match(line)
            if m:
                sender = m.group("parent").strip(" []")
                if sender.lower() in _METADATA_KEYWORDS:
                    continue
                ts_val = m.group("timestamp").strip()
                d = _extract_date_portion(ts_val)
                if d:
                    current_date_str = d
                _flush_current()
                current = {
                    config.DATETIME_UTC_COL: ts_val,
                    config.PARENT_COL: sender,
                    config.TEXT_COL: m.group("message").strip(),
                }
                pending_ts = ""
                in_portal_block = False
                after_break = False
                matched_inline = True
                break
        if matched_inline:
            continue

        # 5b. Time-only inline message header paired with sticky date divider
        if current_date_str:
            matched_time_only = False
            for pattern in _TIME_ONLY_HEADER_PATTERNS:
                m = pattern.match(line)
                if m:
                    sender = m.group("parent").strip(" []")
                    if (
                        sender.lower() in _METADATA_KEYWORDS
                        or not _looks_like_speaker_name(sender)
                    ):
                        continue
                    t_val = m.group("time").strip()
                    _flush_current()
                    current = {
                        config.DATETIME_UTC_COL: f"{current_date_str} {t_val}".strip(),
                        config.PARENT_COL: sender,
                        config.TEXT_COL: m.group("message").strip(),
                    }
                    pending_ts = ""
                    in_portal_block = False
                    after_break = False
                    matched_time_only = True
                    break
            if matched_time_only:
                continue

        # 5c. Two-line header: Name (after break) followed immediately by Timestamp line
        if after_break and _looks_like_speaker_name(line) and idx < n_lines:
            next_line = normalized_lines[idx]
            m_next_ts = _STANDALONE_TS_RE.match(next_line) if next_line else None
            if m_next_ts:
                ts_val = m_next_ts.group("timestamp").strip()
                d = _extract_date_portion(ts_val)
                if d:
                    current_date_str = d
                _flush_current()
                current = {
                    config.DATETIME_UTC_COL: ts_val,
                    config.PARENT_COL: line,
                    config.TEXT_COL: "",
                }
                pending_ts = ""
                in_portal_block = False
                after_break = False
                idx += 1  # consume timestamp line
                continue

        # 6. Standalone date or timestamp line (updates sticky date & pending timestamp)
        m_standalone = _STANDALONE_TS_RE.match(line)
        if m_standalone:
            ts_val = m_standalone.group("timestamp").strip()
            d = _extract_date_portion(ts_val)
            if d:
                current_date_str = d
            # Check for two-line header: Timestamp followed immediately by Name, then body
            if idx < n_lines and _looks_like_speaker_name(normalized_lines[idx]):
                nxt_body_idx = _next_nonempty_index(idx + 1)
                if nxt_body_idx is not None and not _STANDALONE_TS_RE.match(
                    normalized_lines[nxt_body_idx]
                ):
                    _flush_current()
                    current = {
                        config.DATETIME_UTC_COL: ts_val,
                        config.PARENT_COL: normalized_lines[idx],
                        config.TEXT_COL: "",
                    }
                    pending_ts = ""
                    in_portal_block = False
                    after_break = False
                    idx += 1  # consume speaker name line
                    continue
            pending_ts = ts_val
            after_break = False
            continue

        # 6b. Plain "Speaker: message" immediately after a standalone timestamp or under a date divider
        if pending_ts or (current_date_str and (current is None or after_break)):
            m_plain = _PLAIN_SPEAKER_LINE_RE.match(line)
            if m_plain:
                sender = m_plain.group("parent").strip(" []")
                if (
                    sender.lower() not in _METADATA_KEYWORDS
                    and _looks_like_speaker_name(sender)
                    and (pending_ts or len(sender.split()) <= 2)
                ):
                    _flush_current()
                    current = {
                        config.DATETIME_UTC_COL: pending_ts or current_date_str,
                        config.PARENT_COL: sender,
                        config.TEXT_COL: m_plain.group("message").strip(),
                    }
                    pending_ts = ""
                    in_portal_block = False
                    after_break = False
                    continue

        # 7. Continuation line of active message body
        if current is not None:
            current[config.TEXT_COL] = f"{current[config.TEXT_COL]} {line}".strip()
        else:
            current = {
                config.DATETIME_UTC_COL: pending_ts or current_date_str,
                config.PARENT_COL: "Unknown Parent",
                config.TEXT_COL: line,
            }
            pending_ts = ""
        after_break = False

    _flush_current()
    return records


def parse_raw_text_export(file_path: Path | str) -> pd.DataFrame:
    """Parse raw .txt co-parenting / portal / SMS logs into a structured DataFrame."""
    path = Path(file_path)
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        raw_lines = handle.readlines()

    records = _parse_structured_lines(raw_lines)
    if not records:
        raise ValueError(f"No readable messages found in text export: {path}")
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Coordinate-Aware Direct PDF Extraction
# ---------------------------------------------------------------------------
def _extract_pdf_tables(pdf) -> pd.DataFrame | None:
    """Extract structured message rows when the PDF is formatted as a column table."""
    collected_frames: list[pd.DataFrame] = []
    canonical_header: list[str] | None = None

    for page in pdf.pages:
        tables = page.extract_tables() or []
        for table in tables:
            cleaned_rows = [
                [
                    re.sub(r"\s+", " ", str(cell)).strip() if cell is not None else ""
                    for cell in row
                ]
                for row in table
                if row and any(cell and str(cell).strip() for cell in row)
            ]
            if len(cleaned_rows) < 2 and canonical_header is None:
                continue

            first_row_norm = [
                re.sub(r"[\s\-]+", "_", c.lower().strip()) for c in cleaned_rows[0]
            ]
            has_sender_hdr = any(
                c in _COLUMN_ALIASES[config.PARENT_COL] for c in first_row_norm
            )
            has_msg_hdr = any(
                c in _COLUMN_ALIASES[config.TEXT_COL] for c in first_row_norm
            )

            if has_sender_hdr and has_msg_hdr:
                canonical_header = cleaned_rows[0]
                body_rows = cleaned_rows[1:]
                if body_rows:
                    collected_frames.append(
                        pd.DataFrame(body_rows, columns=canonical_header)
                    )
            elif canonical_header is not None and len(cleaned_rows[0]) == len(canonical_header):
                # Multi-page continuation table without repeated header row
                collected_frames.append(
                    pd.DataFrame(cleaned_rows, columns=canonical_header)
                )

    if not collected_frames:
        return None

    combined = pd.concat(collected_frames, ignore_index=True)
    combined = _standardize_columns(combined)
    if config.TEXT_COL not in combined.columns or config.PARENT_COL not in combined.columns:
        return None

    # Drop empty rows and merge continuation rows where sender is blank into previous message
    records: list[dict[str, str]] = []
    for _, row in combined.iterrows():
        sender = str(row.get(config.PARENT_COL, "")).strip()
        msg = str(row.get(config.TEXT_COL, "")).strip()
        if config.DATETIME_UTC_COL in combined.columns:
            ts = str(row.get(config.DATETIME_UTC_COL, "")).strip()
        elif config.DATE_COL in combined.columns and config.TIME_COL in combined.columns:
            ts = f"{str(row.get(config.DATE_COL, '')).strip()} {str(row.get(config.TIME_COL, '')).strip()}".strip()
        elif config.DATE_COL in combined.columns:
            ts = str(row.get(config.DATE_COL, "")).strip()
        else:
            ts = ""
        if not msg and not sender:
            continue
        if not sender and records:
            records[-1][config.TEXT_COL] = f"{records[-1][config.TEXT_COL]} {msg}".strip()
        elif msg:
            records.append(
                {
                    config.DATETIME_UTC_COL: ts,
                    config.PARENT_COL: sender or "Unknown Parent",
                    config.TEXT_COL: msg,
                }
            )

    return pd.DataFrame(records) if records else None


def _reconstruct_positioned_lines(
    pdf,
    y_tolerance: float = 3.5,
) -> list[_PositionedLine]:
    """Reconstruct visual lines from word coordinates while preserving reading order & x-positions."""
    all_lines: list[_PositionedLine] = []

    for page_idx, page in enumerate(pdf.pages):
        page_width = float(page.width or 612.0)
        page_height = float(page.height or 792.0)
        words = page.extract_words(
            use_text_flow=False,
            keep_blank_chars=False,
            x_tolerance=2.5,
            y_tolerance=3.0,
        )
        if not words:
            continue

        # Sort top-to-bottom, then left-to-right
        words.sort(key=lambda w: (round(float(w["top"]), 1), float(w["x0"])))

        # Group words into visual lines sharing nearly identical vertical baselines
        line_buckets: list[list[dict]] = []
        for word in words:
            top = float(word["top"])
            if not line_buckets or abs(top - float(line_buckets[-1][0]["top"])) > y_tolerance:
                line_buckets.append([word])
            else:
                line_buckets[-1].append(word)

        for bucket in line_buckets:
            bucket.sort(key=lambda w: float(w["x0"]))
            # Split horizontally separated side-by-side blocks (wide gap > 22% of page width)
            # unless they belong to a single header line (e.g., "From: Alice      Sent: 10/12/2026")
            sub_groups: list[list[dict]] = [[bucket[0]]]
            for w in bucket[1:]:
                prev = sub_groups[-1][-1]
                gap = float(w["x0"]) - float(prev["x1"])
                if gap > page_width * 0.22:
                    sub_groups.append([w])
                else:
                    sub_groups[-1].append(w)

            # Rejoin single-line metadata pairs ("From: Alice" + "Sent: 10/12/2026") cleanly as separate lines
            for grp in sub_groups:
                text = " ".join(str(w["text"]).strip() for w in grp if str(w["text"]).strip())
                if not text:
                    continue
                top_val = min(float(w["top"]) for w in grp)
                bottom_val = max(float(w["bottom"]) for w in grp)
                x0_val = min(float(w["x0"]) for w in grp)
                x1_val = max(float(w["x1"]) for w in grp)

                # Filter obvious top/bottom margin page numbers on multi-page PDFs
                if (top_val < page_height * 0.05 or bottom_val > page_height * 0.95) and _PAGE_BOILERPLATE_RE.match(text):
                    continue

                all_lines.append(
                    _PositionedLine(
                        page_num=page_idx,
                        top=top_val,
                        bottom=bottom_val,
                        x0=x0_val,
                        x1=x1_val,
                        page_width=page_width,
                        text=text,
                    )
                )

    return all_lines


def _parse_chat_bubble_layout(lines: Sequence[_PositionedLine]) -> list[dict[str, str]]:
    """Fallback parser for coordinate-aligned left/right chat bubble PDFs lacking sender labels."""
    if not lines:
        return []

    # Check if there is a genuine bimodal left vs right horizontal alignment
    left_lines = [ln for ln in lines if ln.x0 < ln.page_width * 0.28 and ln.x1 < ln.page_width * 0.72]
    right_lines = [ln for ln in lines if ln.x0 > ln.page_width * 0.35]
    if not left_lines or not right_lines:
        return []

    records: list[dict[str, str]] = []
    pending_ts = ""
    prev_side: str | None = None
    prev_page: int | None = None
    prev_bottom: float | None = None

    for ln in lines:
        text = ln.text.strip()
        if not text or _PAGE_BOILERPLATE_RE.match(text) or _DIVIDER_RE.match(text):
            continue

        if _STANDALONE_TS_RE.match(text):
            pending_ts = text
            prev_side = None
            continue

        center = (ln.x0 + ln.x1) / 2.0
        # Centered small banners/date dividers
        if 0.42 * ln.page_width <= center <= 0.58 * ln.page_width and (ln.x1 - ln.x0) < ln.page_width * 0.30:
            pending_ts = text
            prev_side = None
            continue

        side = "Right Speaker" if ln.x0 > ln.page_width * 0.35 else "Left Speaker"
        line_gap = (
            (ln.top - prev_bottom)
            if (prev_bottom is not None and prev_page == ln.page_num)
            else 999.0
        )

        # Merge wrapped lines belonging to the same chat bubble
        if records and side == prev_side and line_gap <= 18.0:
            records[-1][config.TEXT_COL] = f"{records[-1][config.TEXT_COL]} {text}".strip()
        else:
            records.append(
                {
                    config.DATETIME_UTC_COL: pending_ts,
                    config.PARENT_COL: side,
                    config.TEXT_COL: text,
                }
            )
            pending_ts = ""

        prev_side = side
        prev_page = ln.page_num
        prev_bottom = ln.bottom

    return records


def parse_pdf_export(file_path: Path | str) -> pd.DataFrame:
    """Directly parse a local PDF co-parenting export with coordinate/layout awareness.

    Extraction priority:
    1. Structured table extraction (`pdfplumber`) for tabular PDFs (`Date | Sender | Message`).
    2. Coordinate-aware line reconstruction (`pdfplumber`) preserving multi-line blocks,
       portal `From:`/`Sent:` headers (ignoring `To:`/`Viewed:`), and inline headers.
    3. Left/right chat-bubble coordinate separation if no explicit sender headers exist.
    4. `pypdf` layout-mode fallback when `pdfplumber` is not installed.
    """
    path = Path(file_path)

    try:
        import pdfplumber
    except ImportError:
        pdfplumber = None

    if pdfplumber is not None:
        with pdfplumber.open(str(path)) as pdf:
            # Strategy 1: Structured message tables
            table_df = _extract_pdf_tables(pdf)
            if table_df is not None and not table_df.empty:
                return table_df

            # Strategy 2: Coordinate-aware reading-order line reconstruction
            positioned_lines = _reconstruct_positioned_lines(pdf)
            structured_records = _parse_structured_lines(
                [ln.text for ln in positioned_lines]
            )

            # Check whether explicit sender attribution was found
            attributed = [
                r for r in structured_records if r[config.PARENT_COL] != "Unknown Parent"
            ]
            if attributed:
                return pd.DataFrame(structured_records)

            # Strategy 3: Left/right chat-bubble coordinate layout
            bubble_records = _parse_chat_bubble_layout(positioned_lines)
            if bubble_records:
                return pd.DataFrame(bubble_records)

            if structured_records:
                return pd.DataFrame(structured_records)

    # Strategy 4: pypdf layout-mode fallback
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ImportError(
            "Direct PDF parsing requires 'pdfplumber' or 'pypdf'. "
            "Install dependencies from requirements.txt."
        ) from exc

    reader = PdfReader(str(path))
    extracted_lines: list[str] = []
    for page in reader.pages:
        try:
            page_text = page.extract_text(extraction_mode="layout") or ""
        except TypeError:
            page_text = page.extract_text() or ""
        extracted_lines.extend(page_text.splitlines())

    records = _parse_structured_lines(extracted_lines)
    if not records:
        raise ValueError(f"No readable messages found in PDF export: {path}")
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Unified multi-format ingestion entry point
# ---------------------------------------------------------------------------
def ingest_messages(
    file_path: Path | str = config.DEFAULT_DATA_PATH,
    anonymize: bool = True,
    parent_a_name: str | Iterable[str] | None = None,
    parent_b_name: str | Iterable[str] | None = None,
    child_names: str | Iterable[str] | None = None,
    redact_pii_flag: bool = False,
    custom_redact_names: str | Iterable[str] | None = None,
    rebuild_cleaned_text: bool = False,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Ingest a .pdf, .csv, or .txt co-parenting message export into the canonical schema.

    - Preserves existing manual ground-truth columns (`category_1`, `category_2`).
    - Deterministically maps speakers to `Parent A` / `Parent B` using user-supplied
      parent names (if provided) or canonical/alphabetical rules to prevent role reversal.
    - Automatically redacts child name(s) (including possessives) when `child_names` is given.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path)
    elif suffix in (".txt", ".log"):
        df = parse_raw_text_export(path)
    elif suffix == ".pdf":
        df = parse_pdf_export(path)
    else:
        raise ValueError(
            f"Unsupported file format '{suffix}'. Please upload a .pdf, .csv, or .txt export."
        )

    df = _standardize_columns(df)
    if config.TEXT_COL not in df.columns:
        raise ValueError(
            f"Input file must contain a '{config.TEXT_COL}' column (found: {list(df.columns)})."
        )

    df = df.dropna(subset=[config.TEXT_COL]).copy()
    df[config.TEXT_COL] = df[config.TEXT_COL].astype(str).str.strip()
    df = df[df[config.TEXT_COL].str.len() > 0].reset_index(drop=True)

    # Redact child name(s) whenever specified by the user
    has_child_redaction = bool(_parse_name_list(child_names))
    if has_child_redaction:
        df[config.TEXT_COL] = df[config.TEXT_COL].apply(
            lambda msg: redact_child_names(msg, child_names=child_names)
        )

    # Optional general PII & extra name redaction
    if redact_pii_flag:
        df[config.TEXT_COL] = df[config.TEXT_COL].apply(
            lambda msg: redact_pii(msg, names_to_redact=custom_redact_names)
        )
    elif _parse_name_list(custom_redact_names):
        # If user explicitly supplied extra names to redact, honor them even if full PII box is off
        extra_names = _parse_name_list(custom_redact_names)
        df[config.TEXT_COL] = df[config.TEXT_COL].apply(
            lambda msg: redact_child_names(
                msg, child_names=extra_names, token="[REDACTED_NAME]"
            )
        )

    parent_mapping: dict[str, str] = {}
    if anonymize or parent_a_name or parent_b_name:
        df, parent_mapping = anonymize_parents(
            df,
            parent_col=config.PARENT_COL,
            parent_a_name=parent_a_name,
            parent_b_name=parent_b_name,
        )
    elif config.PARENT_COL not in df.columns:
        df[config.PARENT_COL] = "Unknown Parent"

    df = extract_temporal_features(df)

    if (
        rebuild_cleaned_text
        or has_child_redaction
        or redact_pii_flag
        or bool(_parse_name_list(custom_redact_names))
        or config.CLEANED_TEXT_COL not in df.columns
        or df[config.CLEANED_TEXT_COL].isna().any()
    ):
        df[config.CLEANED_TEXT_COL] = df[config.TEXT_COL].apply(clean_message_text)

    df = normalize_ground_truth_columns(df)
    return df, parent_mapping
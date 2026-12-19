"""Input validation helpers (text, files, CSV columns)."""
from __future__ import annotations

from pathlib import Path

from src.config import (
    ALLOWED_CSV_EXT, ALLOWED_TEXT_EXT, MAX_CHARS_PER_ARTICLE, MAX_CSV_FILE_BYTES,
    MAX_TEXT_FILE_BYTES, MIN_WORDS_ARTICLE, MIN_WORDS_HEADLINE,
)


class ValidationError(ValueError):
    """Raised with a user-friendly message when input is not acceptable."""


def count_words(text: str) -> int:
    return len((text or "").split())


def validate_article(title: str, text: str, use_article: bool = True) -> tuple[str, str]:
    """Validate headline/article input and return the stripped values."""
    title = (title or "").strip()
    text = (text or "").strip()
    if use_article:
        if not title and not text:
            raise ValidationError("Please enter a headline and/or paste an article before analysing.")
        if not text:
            raise ValidationError(
                "Full-article mode needs article text. Paste the article, or switch to headline-only mode."
            )
        if count_words(text) < MIN_WORDS_ARTICLE:
            raise ValidationError(
                f"The article text is very short ({count_words(text)} words). Provide at least "
                f"{MIN_WORDS_ARTICLE} words, or use headline-only mode."
            )
    else:
        if not title:
            raise ValidationError("Headline-only mode needs a headline. Please enter one.")
        if count_words(title) < MIN_WORDS_HEADLINE:
            raise ValidationError(f"The headline is too short. Use at least {MIN_WORDS_HEADLINE} words.")
    if len(title) + len(text) > MAX_CHARS_PER_ARTICLE:
        raise ValidationError(f"The text is too large (limit {MAX_CHARS_PER_ARTICLE:,} characters).")
    return title, text


def validate_file(path, allowed_ext: set[str], max_bytes: int) -> Path:
    """Check existence, extension and size of a user-selected file."""
    p = Path(path)
    if not p.exists() or not p.is_file():
        raise ValidationError(f"File not found: {p.name}")
    if p.suffix.lower() not in allowed_ext:
        raise ValidationError(
            f"Unsupported file format '{p.suffix}'. Allowed: {', '.join(sorted(allowed_ext))}"
        )
    size = p.stat().st_size
    if size == 0:
        raise ValidationError("The selected file is empty.")
    if size > max_bytes:
        raise ValidationError(
            f"The file is too large ({size / 1_048_576:.1f} MB). Limit: {max_bytes / 1_048_576:.0f} MB."
        )
    return p


def read_text_file(path) -> str:
    """Safely read a TXT file as untrusted text (never executed)."""
    p = validate_file(path, ALLOWED_TEXT_EXT, MAX_TEXT_FILE_BYTES)
    raw = p.read_bytes()
    if b"\x00" in raw and not raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        raise ValidationError("This does not look like a plain-text file (binary content detected).")
    for encoding in ("utf-8-sig", "utf-16", "cp1252"):
        try:
            text = raw.decode(encoding)
            if text.strip():
                return text
            raise ValidationError("The text file contains no readable text.")
        except UnicodeDecodeError:
            continue
    raise ValidationError("Unsupported text encoding. Please save the file as UTF-8 and try again.")


def validate_csv_file(path) -> Path:
    return validate_file(path, ALLOWED_CSV_EXT, MAX_CSV_FILE_BYTES)


def suggest_column_mapping(columns: list[str]) -> dict[str, str | None]:
    """Guess which CSV columns hold the headline, article text and optional label."""
    lower = {c.lower().strip(): c for c in columns}

    def pick(*names):
        for name in names:
            if name in lower:
                return lower[name]
        return None

    return {
        "title": pick("title", "headline", "head", "heading"),
        "text": pick("text", "content", "article", "body", "story"),
        "label": pick("label", "class", "target", "true_label"),
    }


def validate_column_mapping(columns: list[str], mapping: dict[str, str | None]) -> None:
    """At least one of title/text must be mapped and exist in the CSV."""
    if not mapping.get("title") and not mapping.get("text"):
        raise ValidationError("Select at least a 'title' or a 'text' column.")
    for role, col in mapping.items():
        if col and col not in columns:
            raise ValidationError(f"Column '{col}' (for {role}) does not exist in the CSV file.")

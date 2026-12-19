"""Text cleaning shared by training AND prediction.

``TextCleaner`` is a scikit-learn transformer and is the first step of the
saved pipeline, so the exact same preprocessing is applied at training time
and at prediction time.
"""
from __future__ import annotations

import html
import re
from typing import Iterable

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+|pic\.twitter\.com/\S+", re.IGNORECASE)
# "WASHINGTON (Reuters) -" style datelines. Agency datelines are a well known
# shortcut in some datasets (e.g. ISOT), so they are removed by default to
# stop the model from just memorising "(Reuters)".
_DATELINE_RE = re.compile(r"(?:[A-Z][A-Z .,'/\-]{1,40})?\(Reuters\)\s*[-\u2013\u2014]*\s*")
_REUTERS_TAG_RE = re.compile(r"\(reuters\)", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")
_UNICODE_MAP = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"',
    "\u2013": "-", "\u2014": "-", "\u2212": "-",
    "\u2026": "...", "\u00a0": " ", "\u200b": "",
})


def clean_text(value, strip_source_markers: bool = True) -> str:
    """Return a cleaned, lower-cased version of ``value``.

    Punctuation such as ``!`` and ``?`` is deliberately kept because it can be
    informative. Stop words are *not* removed here.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = str(value)
    text = html.unescape(text)
    text = _HTML_TAG_RE.sub(" ", text)
    if strip_source_markers:
        text = _DATELINE_RE.sub(" ", text)
        text = _REUTERS_TAG_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = text.translate(_UNICODE_MAP)
    text = text.lower()
    text = "".join(ch if (ch.isprintable() or ch in "\n\t") else " " for ch in text)
    return _WHITESPACE_RE.sub(" ", text).strip()


def combine_title_text(title, text, use_article: bool = True) -> str:
    """Join headline and body into the single string given to the model."""
    title = "" if title is None or (isinstance(title, float) and np.isnan(title)) else str(title).strip()
    text = "" if text is None or (isinstance(text, float) and np.isnan(text)) else str(text).strip()
    if not use_article:
        return title
    if title and text:
        return f"{title}. {text}"
    return title or text


def normalized_key(value, length: int | None = None) -> str:
    """Aggressively normalised key (letters/digits only) for duplicate detection."""
    text = clean_text(value, strip_source_markers=False)
    text = re.sub(r"[^a-z0-9]+", " ", text).strip()
    return text[:length] if length else text


class TextCleaner(BaseEstimator, TransformerMixin):
    """scikit-learn compatible wrapper around :func:`clean_text`."""

    def __init__(self, strip_source_markers: bool = True):
        self.strip_source_markers = strip_source_markers

    def fit(self, X, y=None):  # noqa: N803 - sklearn naming
        return self

    def transform(self, X: Iterable):  # noqa: N803
        return [clean_text(item, self.strip_source_markers) for item in X]

    def get_feature_names_out(self, input_features=None):  # pragma: no cover
        return input_features

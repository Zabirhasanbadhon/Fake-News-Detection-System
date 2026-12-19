"""TF-IDF feature extraction and pipeline construction."""
from __future__ import annotations

from dataclasses import asdict, dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline

from src.text_preprocessing import TextCleaner

# Keeps words AND the "!" / "?" tokens, which can carry stylistic signal.
TOKEN_PATTERN = r"(?u)\b\w+\b|[!?]"


@dataclass
class FeatureConfig:
    """Settings for TF-IDF features (stored with the model)."""
    max_features: int = 50_000
    ngram_min: int = 1
    ngram_max: int = 2
    min_df: int = 3
    max_df: float = 0.95
    stop_words: str | None = None        # None keeps all words; "english" removes them
    sublinear_tf: bool = True
    use_char_ngrams: bool = False
    char_max_features: int = 30_000
    strip_source_markers: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "FeatureConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def build_vectorizer(cfg: FeatureConfig):
    """Return a TF-IDF vectorizer (word n-grams, optionally + char n-grams)."""
    word = TfidfVectorizer(
        max_features=cfg.max_features,
        ngram_range=(cfg.ngram_min, cfg.ngram_max),
        min_df=cfg.min_df,
        max_df=cfg.max_df,
        stop_words=cfg.stop_words,
        sublinear_tf=cfg.sublinear_tf,
        token_pattern=TOKEN_PATTERN,
        lowercase=False,                 # TextCleaner already lower-cases
    )
    if not cfg.use_char_ngrams:
        return word
    char = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), max_features=cfg.char_max_features,
        min_df=cfg.min_df, sublinear_tf=cfg.sublinear_tf, lowercase=False,
    )
    return FeatureUnion([("word", word), ("char", char)])


def build_pipeline(classifier, cfg: FeatureConfig) -> Pipeline:
    """cleaner -> tfidf -> classifier. Fitting happens on training data only."""
    return Pipeline([
        ("cleaner", TextCleaner(strip_source_markers=cfg.strip_source_markers)),
        ("tfidf", build_vectorizer(cfg)),
        ("clf", classifier),
    ])

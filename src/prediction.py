"""Prediction engine: loads the saved pipeline and classifies text."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np

from src import config
from src.config import LABEL_FAKE, LABEL_NAMES
from src.feature_extraction import FeatureConfig  # noqa: F401  (needed for unpickling context)
from src.text_preprocessing import TextCleaner, combine_title_text  # noqa: F401
from src.train_model import slugify

logger = logging.getLogger(__name__)


class ModelNotFoundError(RuntimeError):
    """Raised when no trained model is available."""


@dataclass
class PredictionResult:
    headline: str
    text: str
    label: int
    label_text: str
    confidence: float | None       # probability of the predicted class (None if unsupported)
    proba_fake: float | None
    model_name: str
    timestamp: str
    text_length: int
    word_count: int
    mode: str                      # "headline" or "article"
    source: str = "manual"

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def is_fake(self) -> bool:
        return self.label == LABEL_FAKE


class Predictor:
    """Wraps a fitted scikit-learn pipeline (cleaner -> TF-IDF -> classifier)."""

    def __init__(self, models_dir: Path = config.MODELS_DIR, model_name: str | None = None):
        self.models_dir = Path(models_dir)
        self.pipeline = None
        self.model_name = ""
        self.best_model_name = ""
        self.load(model_name)

    # ---- model loading
    def _read_config(self) -> dict:
        path = self.models_dir / "model_config.json"
        try:
            return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def available_models(self) -> list[str]:
        names = self._read_config().get("available_models", [])
        return [n for n in names if (self.models_dir / "candidates" / f"{slugify(n)}.pkl").exists()
                or n == self.best_model_name]

    def load(self, model_name: str | None = None) -> None:
        main = self.models_dir / "fake_news_model.pkl"
        if not main.exists():
            raise ModelNotFoundError("No trained model found. Open Settings and click 'Retrain model' "
                                     "(the dataset must be in the 'dataset' folder).")
        self.best_model_name = self._read_config().get("best_model", "Best saved model")
        path = main
        name = self.best_model_name
        if model_name and model_name != self.best_model_name:
            cand = self.models_dir / "candidates" / f"{slugify(model_name)}.pkl"
            if cand.exists():
                path, name = cand, model_name
            else:
                logger.warning("Model '%s' not found; using the best model.", model_name)
        try:
            self.pipeline = joblib.load(path)
        except Exception as exc:  # corrupt or incompatible pickle
            raise ModelNotFoundError(
                f"The saved model could not be loaded ({exc}). Retrain the model in Settings.") from exc
        self.model_name = name

    # ---- properties
    @property
    def supports_proba(self) -> bool:
        return hasattr(self.pipeline, "predict_proba")

    # ---- inference
    def predict_arrays(self, combined_texts: list[str]):
        """Return (labels, proba_fake_or_None) for already combined texts."""
        labels = np.asarray(self.pipeline.predict(combined_texts)).astype(int)
        proba_fake = None
        if self.supports_proba:
            proba = self.pipeline.predict_proba(combined_texts)
            classes = list(self.pipeline.classes_)
            proba_fake = proba[:, classes.index(LABEL_FAKE)]
        return labels, proba_fake

    def _make_result(self, title, text, label, pf, use_article, source) -> PredictionResult:
        combined = combine_title_text(title, text, use_article)
        confidence = None
        if pf is not None:
            confidence = float(pf if label == LABEL_FAKE else 1.0 - pf)
        return PredictionResult(
            headline=str(title or "").strip(), text=str(text or "").strip() if use_article else "",
            label=int(label), label_text=LABEL_NAMES[int(label)], confidence=confidence,
            proba_fake=None if pf is None else float(pf), model_name=self.model_name,
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"), text_length=len(combined),
            word_count=len(combined.split()), mode="article" if use_article else "headline", source=source)

    def predict_one(self, title: str, text: str = "", use_article: bool = True,
                    source: str = "manual") -> PredictionResult:
        combined = combine_title_text(title, text, use_article)
        if not combined.strip():
            raise ValueError("Cannot classify empty text.")
        labels, pf = self.predict_arrays([combined])
        return self._make_result(title, text, labels[0], None if pf is None else pf[0], use_article, source)

    def predict_many(self, titles: list[str], texts: list[str], use_article: bool = True,
                     source: str = "csv") -> list[PredictionResult]:
        combined = [combine_title_text(t, x, use_article) for t, x in zip(titles, texts)]
        labels, pf = self.predict_arrays(combined)
        return [self._make_result(t, x, labels[i], None if pf is None else pf[i], use_article, source)
                for i, (t, x) in enumerate(zip(titles, texts))]

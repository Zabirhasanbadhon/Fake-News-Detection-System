"""Application services shared by all GUI pages (one instance per app run)."""
from __future__ import annotations

import logging

import pandas as pd

from src import config
from src.app_settings import AppSettings
from src.batch_analysis import BatchResult
from src.data_loader import DatasetError, dataset_statistics, load_dataset, load_processed
from src.database import DatabaseError, PredictionDB
from src.prediction import ModelNotFoundError, PredictionResult, Predictor
from src.train_model import load_metrics

logger = logging.getLogger(__name__)


class AppServices:
    def __init__(self) -> None:
        config.ensure_directories()
        self.settings = AppSettings()
        self.db: PredictionDB | None = None
        self.db_error = ""
        try:
            self.db = PredictionDB()
        except DatabaseError as exc:
            self.db_error = str(exc)
            logger.error("Database unavailable: %s", exc)
        self.predictor: Predictor | None = None
        self.model_error = ""
        self.load_model()
        self._dataset: tuple[pd.DataFrame, dict, dict] | None = None
        self.dataset_error = ""
        self.last_result: PredictionResult | None = None
        self.last_batch: BatchResult | None = None

    # ---- model
    def load_model(self) -> bool:
        try:
            self.predictor = Predictor(model_name=self.settings.get("selected_model") or None)
            self.model_error = ""
            return True
        except ModelNotFoundError as exc:
            self.predictor, self.model_error = None, str(exc)
            return False

    @property
    def metrics(self) -> dict | None:
        return load_metrics()

    # ---- dataset (cached; processed CSV only - never triggers a slow rebuild)
    def dataset(self, force: bool = False):
        if force:
            self._dataset = None
        if self._dataset is None:
            loaded = load_processed()
            if loaded is None:
                self.dataset_error = "Dataset not prepared yet. Place the dataset CSV files in the 'dataset' folder " \
                                     "and click 'Prepare dataset' or train a model in Settings."
                return None
            df, report = loaded
            self._dataset = (df, report, dataset_statistics(df, report))
            self.dataset_error = ""
        return self._dataset

    def invalidate_dataset(self) -> None:
        self._dataset = None

    # ---- history
    def save_prediction(self, r: PredictionResult) -> int | None:
        if self.db is None:
            return None
        try:
            return self.db.add_prediction(
                r.headline, r.text, r.label_text, r.confidence, r.model_name, r.timestamp, r.source,
                store_full_text=self.settings.get("store_full_text"),
                excerpt_length=int(self.settings.get("excerpt_length") or 0), text_length=r.text_length)
        except DatabaseError as exc:
            logger.error("Could not save prediction: %s", exc)
            return None

    def save_batch(self, df: pd.DataFrame, source: str = "csv") -> int:
        if self.db is None or df.empty:
            return 0
        rows = [{"headline": str(r.title)[:500], "text": r.text, "category": r.prediction,
                 "confidence": None if pd.isna(r.confidence) else float(r.confidence), "model_name": r.model,
                 "source": source, "text_length": int(r.text_length)} for r in df.itertuples()]
        return self.db.add_many(rows, store_full_text=self.settings.get("store_full_text"),
                                excerpt_length=int(self.settings.get("excerpt_length") or 0))

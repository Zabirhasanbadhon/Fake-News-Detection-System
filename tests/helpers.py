"""Shared test fixtures.

NOTE: the tiny corpus below is a *plumbing fixture* used only by unit tests to
check that code paths run. It is never used to train the shipped model and its
scores mean nothing.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd

from src.feature_extraction import FeatureConfig
from src.train_model import TrainConfig, train_all

SENSATIONAL = ["shocking", "unbelievable", "exposed", "secret", "outrage", "miracle", "bombshell", "hoax"]
MEASURED = ["committee", "statement", "officials", "budget", "report", "department", "meeting", "policy"]


def toy_dataframe(n_per_class: int = 40) -> pd.DataFrame:
    rows = []
    for i in range(n_per_class):
        s = " ".join(SENSATIONAL[(i + k) % 8] for k in range(6))
        m = " ".join(MEASURED[(i + k) % 8] for k in range(6))
        rows.append({"title": f"{SENSATIONAL[i % 8]} story number {i} today", "text": f"{s} case {i} details {s} more {i}",
                     "subject": "news", "date": "2020-01-01", "label": 1})
        rows.append({"title": f"{MEASURED[i % 8]} update number {i} today", "text": f"{m} case {i} details {m} more {i}",
                     "subject": "politics", "date": "2020-01-02", "label": 0})
    return pd.DataFrame(rows)


def toy_train_config() -> TrainConfig:
    return TrainConfig(cv_folds=0, features=FeatureConfig(min_df=1, max_features=2000))


def train_toy_models(models_dir: Path) -> dict:
    return train_all(toy_dataframe(), toy_train_config(), models_dir=models_dir)


def temp_dir() -> tempfile.TemporaryDirectory:
    return tempfile.TemporaryDirectory()

"""Train, compare and persist the text-classification models.

Methodology
-----------
1. Combine headline + article text, then make a stratified train/test split
   (duplicates and near-duplicates were already removed by ``data_loader``).
2. The cleaner and TF-IDF vectorizer are fitted ONLY on the training split.
3. Every model is cross-validated on the training split with a full pipeline
   (so the vectorizer is re-fitted inside each fold - no leakage) and then
   evaluated once on the held-out test split.
4. The best model is chosen by cross-validated macro-F1 (a class-balanced
   metric computed on training data only), not by test accuracy.
"""
from __future__ import annotations

import json
import logging
import platform
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import BernoulliNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from src import config
from src.feature_extraction import FeatureConfig, build_pipeline, build_vectorizer
from src.text_preprocessing import TextCleaner, combine_title_text, normalized_key

logger = logging.getLogger(__name__)
ProgressFn = Callable[[str, float], None]


@dataclass
class TrainConfig:
    test_size: float = 0.2
    random_state: int = 42
    cv_folds: int = 3                 # 0 disables cross-validation
    cv_max_samples: int = 10_000      # CV runs on a capped sample of the training split
    max_samples: int | None = None    # optional cap on total rows (quick experiments)
    save_all_models: bool = True
    features: FeatureConfig = field(default_factory=FeatureConfig)

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


def _passive_aggressive(seed: int):
    """PassiveAggressiveClassifier is deprecated in scikit-learn >= 1.8 (removed in 1.10).
    Use it while available, otherwise the officially documented equivalent."""
    import warnings
    try:
        from sklearn.linear_model import PassiveAggressiveClassifier
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            return PassiveAggressiveClassifier(C=0.5, max_iter=1000, random_state=seed)
    except ImportError:
        return SGDClassifier(loss="hinge", penalty=None, learning_rate="pa1", eta0=0.5,
                             max_iter=1000, random_state=seed)


def model_factories(seed: int) -> dict[str, Callable[[], object]]:
    """The eight required classifiers."""
    return {
        "Logistic Regression": lambda: LogisticRegression(max_iter=1000, solver="liblinear", random_state=seed),
        "Multinomial Naive Bayes": lambda: MultinomialNB(alpha=0.1),
        "Bernoulli Naive Bayes": lambda: BernoulliNB(alpha=0.1),
        "Linear SVM": lambda: LinearSVC(C=1.0, dual="auto", random_state=seed),
        "Passive Aggressive": lambda: _passive_aggressive(seed),
        "Random Forest": lambda: RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed),
        "Decision Tree": lambda: DecisionTreeClassifier(min_samples_leaf=2, random_state=seed),
        "SGD Classifier": lambda: SGDClassifier(loss="modified_huber", alpha=1e-5, random_state=seed),
    }


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _scores(clf, X):
    """Return a continuous score for ROC-AUC (probability or margin)."""
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)[:, 1]
    if hasattr(clf, "decision_function"):
        return clf.decision_function(X)
    return None


def evaluate_classifier(clf, X_test, y_test) -> dict:
    """Compute every required metric for one fitted classifier."""
    y_pred = clf.predict(X_test)
    kw = dict(zero_division=0)
    m = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="macro", **kw),
        "recall": recall_score(y_test, y_pred, average="macro", **kw),
        "f1": f1_score(y_test, y_pred, average="macro", **kw),
        "precision_weighted": precision_score(y_test, y_pred, average="weighted", **kw),
        "recall_weighted": recall_score(y_test, y_pred, average="weighted", **kw),
        "f1_weighted": f1_score(y_test, y_pred, average="weighted", **kw),
        "precision_fake": precision_score(y_test, y_pred, pos_label=1, **kw),
        "recall_fake": recall_score(y_test, y_pred, pos_label=1, **kw),
        "f1_fake": f1_score(y_test, y_pred, pos_label=1, **kw),
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            y_test, y_pred, labels=[0, 1], target_names=["Real", "Fake"], output_dict=True, zero_division=0),
        "supports_proba": bool(hasattr(clf, "predict_proba")),
        "roc_auc": None, "roc_curve": None,
    }
    scores = _scores(clf, X_test)
    if scores is not None and len(set(y_test)) == 2:
        m["roc_auc"] = float(roc_auc_score(y_test, scores))
        fpr, tpr, _ = roc_curve(y_test, scores)
        if len(fpr) > 300:
            idx = np.linspace(0, len(fpr) - 1, 300).astype(int)
            fpr, tpr = fpr[idx], tpr[idx]
        m["roc_curve"] = {"fpr": [float(x) for x in fpr], "tpr": [float(x) for x in tpr]}
    for k, v in list(m.items()):
        if isinstance(v, (np.floating, np.integer)):
            m[k] = float(v)
    return m


def make_split(df: pd.DataFrame, cfg: TrainConfig):
    """Stratified, reproducible split on combined headline+text."""
    data = df
    if cfg.max_samples and len(data) > cfg.max_samples:
        data, _ = train_test_split(data, train_size=cfg.max_samples, stratify=data["label"],
                                   random_state=cfg.random_state)
    X = [combine_title_text(t, x) for t, x in zip(data["title"], data["text"])]
    y = data["label"].astype(int).to_numpy()
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=cfg.test_size, stratify=y, random_state=cfg.random_state)
    return X_tr, X_te, y_tr, y_te


def split_overlap(X_train: list[str], X_test: list[str]) -> int:
    """Count test articles whose normalised text also occurs in training data."""
    train_keys = {normalized_key(x) for x in X_train}
    return sum(1 for x in X_test if normalized_key(x) in train_keys)


def train_all(df: pd.DataFrame, cfg: TrainConfig | None = None, dataset_report: dict | None = None,
              models_dir: Path = config.MODELS_DIR, progress: ProgressFn | None = None) -> dict:
    """Train all models, evaluate, save the best pipeline and return the metrics dict."""
    cfg = cfg or TrainConfig()
    say = progress or (lambda msg, frac: None)
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    say("Splitting data (stratified)...", 0.02)
    X_tr, X_te, y_tr, y_te = make_split(df, cfg)
    if len(set(y_tr)) < 2 or len(set(y_te)) < 2:
        raise ValueError("Both classes are required in the training and test splits.")
    overlap = split_overlap(X_tr, X_te)
    say(f"Train: {len(X_tr):,} | Test: {len(X_te):,} | train/test text overlap: {overlap}", 0.04)

    say("Fitting cleaner + TF-IDF on training data only...", 0.06)
    cleaner = TextCleaner(strip_source_markers=cfg.features.strip_source_markers).fit(X_tr)
    vectorizer = build_vectorizer(cfg.features)
    Xtr_vec = vectorizer.fit_transform(cleaner.transform(X_tr))
    Xte_vec = vectorizer.transform(cleaner.transform(X_te))
    say(f"Vocabulary size: {Xtr_vec.shape[1]:,} features", 0.12)

    factories = model_factories(cfg.random_state)
    results: dict[str, dict] = {}
    fitted: dict[str, Pipeline] = {}
    n_models = len(factories)

    # Sample used for cross-validation (training data only).
    cv_idx = None
    if cfg.cv_folds and cfg.cv_folds >= 2:
        rng = np.random.RandomState(cfg.random_state)
        cv_idx = np.arange(len(X_tr))
        if len(cv_idx) > cfg.cv_max_samples:
            cv_idx = rng.choice(cv_idx, cfg.cv_max_samples, replace=False)
    for i, (name, make) in enumerate(factories.items()):
        frac = 0.12 + 0.80 * i / n_models
        say(f"[{i + 1}/{n_models}] Training {name}...", frac)
        try:
            t0 = time.time()
            cv_mean = cv_std = None
            if cv_idx is not None:
                Xs = [X_tr[j] for j in cv_idx]
                ys = y_tr[cv_idx]
                skf = StratifiedKFold(n_splits=cfg.cv_folds, shuffle=True, random_state=cfg.random_state)
                cv_scores = cross_val_score(build_pipeline(make(), cfg.features), Xs, ys,
                                            cv=skf, scoring="f1_macro")
                cv_mean, cv_std = float(np.mean(cv_scores)), float(np.std(cv_scores))
            clf = make().fit(Xtr_vec, y_tr)
            metrics = evaluate_classifier(clf, Xte_vec, y_te)
            metrics.update({"cv_f1_macro": cv_mean, "cv_f1_std": cv_std,
                            "train_seconds": round(time.time() - t0, 1)})
            results[name] = metrics
            fitted[name] = Pipeline([("cleaner", cleaner), ("tfidf", vectorizer), ("clf", clf)])
            say(f"    {name}: F1(macro)={metrics['f1']:.4f}, accuracy={metrics['accuracy']:.4f}", frac)
        except Exception as exc:  # keep training the rest
            logger.exception("Training %s failed", name)
            say(f"    {name} FAILED: {exc}", frac)
    if not results:
        raise RuntimeError("All models failed to train. See the log for details.")

    # ---- model selection (balanced, training-data-based when CV is available)
    if all(r.get("cv_f1_macro") is not None for r in results.values()):
        criterion = "cross-validated macro F1 (training data)"
        score = {n: r["cv_f1_macro"] for n, r in results.items()}
    else:
        criterion = "macro F1 on the test split (cross-validation disabled)"
        score = {n: r["f1"] for n, r in results.items()}
    best = max(score, key=lambda n: (score[n], results[n]["f1"]))

    say(f"Saving best model: {best}", 0.94)
    cand_dir = models_dir / "candidates"
    if cand_dir.exists():
        for old in cand_dir.glob("*.pkl"):
            old.unlink(missing_ok=True)
    joblib.dump(fitted[best], models_dir / "fake_news_model.pkl", compress=3)
    joblib.dump(fitted[best].named_steps["tfidf"], models_dir / "tfidf_vectorizer.pkl", compress=3)
    if cfg.save_all_models:
        cand_dir.mkdir(exist_ok=True)
        for name, pipe in fitted.items():
            joblib.dump(pipe, cand_dir / f"{slugify(name)}.pkl", compress=3)

    created = datetime.now().isoformat(timespec="seconds")
    metrics_doc = {
        "created": created,
        "best_model": best,
        "selection_criterion": criterion,
        "train_size": len(X_tr), "test_size": len(X_te),
        "train_class_counts": {"real": int((y_tr == 0).sum()), "fake": int((y_tr == 1).sum())},
        "test_class_counts": {"real": int((y_te == 0).sum()), "fake": int((y_te == 1).sum())},
        "train_test_text_overlap": overlap,
        "vocabulary_size": int(Xtr_vec.shape[1]),
        "dataset": {k: (dataset_report or {}).get(k) for k in
                    ("dataset", "final_rows", "fake_count", "real_count", "label_note", "label_check")},
        "models": results,
    }
    config_doc = {
        "created": created,
        "best_model": best,
        "available_models": sorted(fitted) if cfg.save_all_models else [best],
        "label_mapping": {"fake": config.LABEL_FAKE, "real": config.LABEL_REAL},
        "train_config": cfg.to_dict(),
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
    }
    (models_dir / "model_metrics.json").write_text(json.dumps(metrics_doc, indent=2), encoding="utf-8")
    (models_dir / "model_config.json").write_text(json.dumps(config_doc, indent=2), encoding="utf-8")
    metrics_doc["total_seconds"] = round(time.time() - started, 1)
    say(f"Training finished in {metrics_doc['total_seconds']}s. Best model: {best}", 1.0)
    return metrics_doc


def load_metrics(models_dir: Path = config.MODELS_DIR) -> dict | None:
    path = Path(models_dir) / "model_metrics.json"
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    except (OSError, json.JSONDecodeError) as exc:
        logger.error("Could not read metrics: %s", exc)
        return None


def run_full_training(cfg: TrainConfig | None = None, progress: ProgressFn | None = None) -> dict:
    """Load/clean the dataset and train (used by the GUI and the CLI)."""
    from src.data_loader import load_dataset
    say = progress or (lambda m, f: None)
    df, report = load_dataset(force_rebuild=True, progress=lambda m: say(m, 0.0))
    return train_all(df, cfg, dataset_report=report, progress=progress)


if __name__ == "__main__":  # python -m src.train_model
    logging.basicConfig(level=logging.INFO)
    out = run_full_training(progress=lambda m, f: print(f"[{f:5.0%}] {m}"))
    print("Best model:", out["best_model"])

"""Model-specific explanations: which learned n-grams pushed the prediction.

IMPORTANT: these are statistical associations learned from the training data.
They are NOT evidence that an article is fake or real.
"""
from __future__ import annotations

import re

import numpy as np

FAKE_DIR = "Fake-leaning"
REAL_DIR = "Real-leaning"
NEUTRAL_DIR = "Influential (direction n/a)"

EXPLANATION_CAVEAT = (
    "These terms are statistical associations learned from the training dataset. "
    "They are not proof that an article is fake or real, and they say nothing about factual accuracy."
)


def _weights(clf) -> tuple[np.ndarray | None, bool]:
    """Return (per-feature weight toward the 'fake' class, has_direction)."""
    if hasattr(clf, "coef_"):
        coef = np.asarray(clf.coef_)
        return (coef[0] if coef.ndim > 1 else coef), True
    if hasattr(clf, "feature_log_prob_"):
        flp = np.asarray(clf.feature_log_prob_)
        classes = list(clf.classes_)
        return flp[classes.index(1)] - flp[classes.index(0)], True
    if hasattr(clf, "feature_importances_"):
        return np.asarray(clf.feature_importances_), False
    return None, False


def _feature_names(vectorizer) -> np.ndarray:
    return np.asarray(vectorizer.get_feature_names_out())


def explain_text(pipeline, title: str, text: str, use_article: bool = True, top_n: int = 12) -> dict:
    """Return the most influential n-grams present in this text."""
    from src.text_preprocessing import combine_title_text
    combined = combine_title_text(title, text, use_article)
    cleaner, vectorizer, clf = (pipeline.named_steps[k] for k in ("cleaner", "tfidf", "clf"))
    weights, has_dir = _weights(clf)
    if weights is None:
        return {"supported": False, "terms": [], "caveat": EXPLANATION_CAVEAT,
                "reason": "This model type does not expose feature weights."}
    X = vectorizer.transform(cleaner.transform([combined]))
    row = X.tocsr()
    idx, vals = row.indices, row.data
    if len(idx) == 0:
        return {"supported": True, "terms": [], "caveat": EXPLANATION_CAVEAT,
                "reason": "None of the words in this text are in the model vocabulary."}
    names = _feature_names(vectorizer)
    if has_dir:
        # BernoulliNB looks at presence, other linear models at tf-idf magnitude
        contrib = weights[idx] * (np.ones_like(vals) if hasattr(clf, "feature_log_prob_")
                                  and clf.__class__.__name__ == "BernoulliNB" else vals)
    else:
        contrib = weights[idx] * vals
    order = np.argsort(-np.abs(contrib))[:top_n]
    terms = []
    for j in order:
        w = float(contrib[j])
        direction = NEUTRAL_DIR if not has_dir else (FAKE_DIR if w > 0 else REAL_DIR)
        terms.append({"term": str(names[idx[j]]).split("__", 1)[-1], "weight": w, "direction": direction})
    return {"supported": True, "terms": terms, "caveat": EXPLANATION_CAVEAT, "reason": ""}


def global_top_features(pipeline, n: int = 20) -> dict:
    """Most influential features of the whole model (not for one text)."""
    vectorizer, clf = pipeline.named_steps["tfidf"], pipeline.named_steps["clf"]
    weights, has_dir = _weights(clf)
    if weights is None:
        return {"supported": False}
    names = _feature_names(vectorizer)
    if has_dir:
        order = np.argsort(weights)
        return {"supported": True, "directional": True,
                "fake": [(str(names[i]), float(weights[i])) for i in order[::-1][:n]],
                "real": [(str(names[i]), float(weights[i])) for i in order[:n]]}
    order = np.argsort(-weights)[:n]
    return {"supported": True, "directional": False,
            "important": [(str(names[i]), float(weights[i])) for i in order]}


def highlight_spans(text: str, terms: list[dict]) -> list[tuple[int, int, str]]:
    """Find character spans in the ORIGINAL text for the influential terms."""
    spans: list[tuple[int, int, str]] = []
    for item in terms:
        words = item["term"].split()
        if not words:
            continue
        body = r"\W+".join(re.escape(w) for w in words)
        pattern = body if not words[0].isalnum() else r"(?<!\w)" + body + r"(?!\w)"
        for m in re.finditer(pattern, text, flags=re.IGNORECASE):
            spans.append((m.start(), m.end(), item["direction"]))
    return sorted(spans)

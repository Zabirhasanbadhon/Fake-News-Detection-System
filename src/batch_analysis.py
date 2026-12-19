"""Batch analysis of CSV files (and single TXT files) with chunked reading."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pandas as pd

from src import config
from src.prediction import Predictor
from src.text_preprocessing import combine_title_text
from src.validation import (ValidationError, count_words, read_text_file, validate_column_mapping,
                            validate_csv_file)

logger = logging.getLogger(__name__)
ENCODINGS = ("utf-8-sig", "cp1252")
_LABEL_VALUES = {"fake": 1, "1": 1, "real": 0, "0": 0}


@dataclass
class BatchResult:
    results: pd.DataFrame
    total_rows: int
    skipped: int
    skip_reasons: dict = field(default_factory=dict)
    evaluation: dict | None = None
    model_name: str = ""

    @property
    def fake_count(self) -> int:
        return int((self.results["prediction"] == config.TEXT_FAKE).sum()) if len(self.results) else 0

    @property
    def real_count(self) -> int:
        return int((self.results["prediction"] == config.TEXT_REAL).sum()) if len(self.results) else 0


def read_csv_header(path) -> list[str]:
    """Validate the file and return its column names."""
    p = validate_csv_file(path)
    for enc in ENCODINGS:
        try:
            return [str(c) for c in pd.read_csv(p, nrows=0, encoding=enc).columns]
        except UnicodeDecodeError:
            continue
        except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            raise ValidationError(f"The CSV file is invalid or empty: {exc}") from exc
    raise ValidationError("Unsupported text encoding in CSV file. Save it as UTF-8 and try again.")


def preview_csv(path, nrows: int = 25) -> pd.DataFrame:
    p = validate_csv_file(path)
    for enc in ENCODINGS:
        try:
            return pd.read_csv(p, nrows=nrows, encoding=enc, dtype=str, keep_default_na=False)
        except UnicodeDecodeError:
            continue
        except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            raise ValidationError(f"The CSV file is invalid or empty: {exc}") from exc
    raise ValidationError("Unsupported text encoding in CSV file. Save it as UTF-8 and try again.")


def _normalize_true_label(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().map(_LABEL_VALUES)


def _evaluate(df: pd.DataFrame) -> dict | None:
    """Retrospective evaluation if a usable true-label column was supplied."""
    if "true_label" not in df:
        return None
    truth = _normalize_true_label(df["true_label"])
    valid = truth.notna()
    if not valid.any():
        return {"note": "The label column contained no recognised values (use fake/real or 1/0; 1 = fake)."}
    pred = (df.loc[valid, "prediction"] == config.TEXT_FAKE).astype(int)
    truth = truth[valid].astype(int)
    tp = int(((pred == 1) & (truth == 1)).sum()); tn = int(((pred == 0) & (truth == 0)).sum())
    fp = int(((pred == 1) & (truth == 0)).sum()); fn = int(((pred == 0) & (truth == 1)).sum())
    n = tp + tn + fp + fn
    return {"evaluated_rows": n, "accuracy": (tp + tn) / n, "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "note": "Computed after prediction; the label column was never given to the model."}


def analyze_csv(path, mapping: dict, predictor: Predictor, use_article: bool = True,
                progress: Callable[[int], None] | None = None, max_rows: int = config.MAX_BATCH_ROWS,
                chunksize: int = config.CSV_CHUNK_SIZE) -> BatchResult:
    """Analyse a CSV in chunks. ``mapping`` = {'title': col|None, 'text': col|None, 'label': col|None}."""
    p = validate_csv_file(path)
    columns = read_csv_header(p)
    validate_column_mapping(columns, mapping)
    title_col, text_col, label_col = mapping.get("title"), mapping.get("text"), mapping.get("label")
    usecols = [c for c in {title_col, text_col, label_col} if c]
    last_error: Exception | None = None
    for enc in ENCODINGS:
        try:
            return _run_chunks(p, enc, usecols, title_col, text_col, label_col, predictor,
                               use_article, progress, max_rows, chunksize)
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
        except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            raise ValidationError(f"The CSV file could not be parsed: {exc}") from exc
    raise ValidationError(f"Unsupported text encoding in CSV file ({last_error}).")


def _run_chunks(p, enc, usecols, title_col, text_col, label_col, predictor, use_article,
                progress, max_rows, chunksize) -> BatchResult:
    frames: list[pd.DataFrame] = []
    skipped = {"empty": 0, "too short": 0}
    seen = 0
    for chunk in pd.read_csv(p, usecols=usecols, chunksize=chunksize, encoding=enc, dtype=str,
                             keep_default_na=False):
        if seen >= max_rows:
            break
        chunk = chunk.iloc[: max_rows - seen]
        seen += len(chunk)
        titles = chunk[title_col] if title_col else pd.Series([""] * len(chunk), index=chunk.index)
        texts = chunk[text_col] if text_col else pd.Series([""] * len(chunk), index=chunk.index)
        titles = titles.fillna("").str.strip()
        texts = texts.fillna("").str.strip().str.slice(0, config.MAX_CHARS_PER_ARTICLE)
        combined = [combine_title_text(t, x, use_article) for t, x in zip(titles, texts)]
        wc = pd.Series([count_words(c) for c in combined], index=chunk.index)
        ok = wc >= config.MIN_WORDS_HEADLINE
        skipped["empty"] += int((wc == 0).sum())
        skipped["too short"] += int(((wc > 0) & ~ok).sum())
        if ok.any():
            good = [c for c, k in zip(combined, ok) if k]
            labels, pf = predictor.predict_arrays(good)
            sub = chunk[ok.values]
            out = pd.DataFrame({
                "row_number": (chunk.index.to_numpy()[ok.values] + 2),  # +2 = header row + 1-based (index is global)
                "title": titles[ok].values,
                "text": texts[ok].values,
                "prediction": [config.LABEL_NAMES[int(l)] for l in labels],
                "confidence": ([None] * len(labels)) if pf is None else
                              [float(pf[i] if labels[i] == config.LABEL_FAKE else 1 - pf[i]) for i in range(len(labels))],
                "probability_fake": ([None] * len(labels)) if pf is None else [float(v) for v in pf],
                "text_length": [len(c) for c in good],
                "model": predictor.model_name,
            })
            if label_col:
                out["true_label"] = sub[label_col].values   # kept separate; never a model input
            frames.append(out)
        if progress:
            progress(seen)
    results = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["row_number", "title", "text", "prediction", "confidence", "probability_fake",
                 "text_length", "model"])
    total_skipped = sum(skipped.values())
    return BatchResult(results=results, total_rows=seen, skipped=total_skipped,
                       skip_reasons={k: v for k, v in skipped.items() if v},
                       evaluation=_evaluate(results) if label_col and len(results) else None,
                       model_name=predictor.model_name)


def analyze_text_file(path, predictor: Predictor, use_article: bool = True) -> BatchResult:
    """Analyse one TXT file as a single article (first line used as headline if short)."""
    content = read_text_file(path).strip()
    lines = content.splitlines()
    first = lines[0].strip() if lines else ""
    if len(lines) > 1 and 0 < len(first) <= 200:
        title, text = first, "\n".join(lines[1:]).strip()
    else:
        title, text = Path(path).stem, content
    combined = combine_title_text(title, text, use_article)
    if count_words(combined) < config.MIN_WORDS_HEADLINE:
        raise ValidationError("The text file is too short to analyse.")
    return BatchResult(
        results=_single_row(title, text, combined, predictor),
        total_rows=1, skipped=0, model_name=predictor.model_name)


def _single_row(title, text, combined, predictor) -> pd.DataFrame:
    labels, pf = predictor.predict_arrays([combined])
    lab = int(labels[0])
    conf = None if pf is None else float(pf[0] if lab == config.LABEL_FAKE else 1 - pf[0])
    return pd.DataFrame([{"row_number": 1, "title": title, "text": text,
                          "prediction": config.LABEL_NAMES[lab], "confidence": conf,
                          "probability_fake": None if pf is None else float(pf[0]),
                          "text_length": len(combined), "model": predictor.model_name}])


def export_results_csv(df: pd.DataFrame, path, include_text: bool = False) -> int:
    """Export results; full article text is excluded unless requested."""
    out = df.copy()
    if not include_text and "text" in out:
        out["text_excerpt"] = out["text"].astype(str).str.slice(0, 300)
        out = out.drop(columns=["text"])
    if "confidence" in out:
        out["confidence"] = out["confidence"].apply(lambda v: "" if v is None or pd.isna(v) else round(float(v), 4))
    out.to_csv(path, index=False, encoding="utf-8-sig")
    return len(out)

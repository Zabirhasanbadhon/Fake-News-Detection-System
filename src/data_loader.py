"""Dataset discovery, loading, validation and cleaning.

Supported datasets (neither is bundled; both are public on Kaggle):
  * ISOT  - ``Fake.csv`` + ``True.csv``           (primary)
  * WELFake - ``WELFake_Dataset.csv``              (alternative)

Internal label encoding: Fake = 1, Real = 0.
"""
from __future__ import annotations

import json
import logging
import shutil
import warnings
from pathlib import Path
from typing import Callable

import pandas as pd

from src import config
from src.text_preprocessing import combine_title_text, normalized_key

logger = logging.getLogger(__name__)

MANUAL_INSTRUCTIONS = (
    "Dataset not found.\n\n"
    "Download ONE of these public datasets manually and place the CSV file(s) in the "
    f"'dataset' folder ({config.DATASET_DIR}):\n\n"
    f"  1. ISOT (recommended): {config.DATASET_SOURCES['ISOT']}\n"
    "     -> put Fake.csv and True.csv in dataset/\n"
    f"  2. WELFake (alternative): {config.DATASET_SOURCES['WELFake']}\n"
    "     -> put WELFake_Dataset.csv in dataset/\n\n"
    "Then restart the app or click 'Retrain model' in Settings."
)


class DatasetError(RuntimeError):
    """Raised when the dataset is missing or invalid (message is user-friendly)."""


# --------------------------------------------------------------------------- discovery
def available_dataset() -> str | None:
    """Return 'isot', 'welfake' or None depending on which files exist."""
    if config.FAKE_CSV.exists() and config.TRUE_CSV.exists():
        return "isot"
    if config.WELFAKE_CSV.exists():
        return "welfake"
    return None


def try_download(name: str = "ISOT") -> str:
    """Download a dataset with ``kagglehub`` when it is installed.

    Returns a status message. Automatic download needs the optional
    ``kagglehub`` package and internet access; otherwise manual instructions are
    returned in a DatasetError.
    """
    try:
        import kagglehub  # type: ignore
    except ImportError as exc:
        raise DatasetError(
            "Automatic download needs the optional 'kagglehub' package "
            "(python -m pip install kagglehub).\n\n" + MANUAL_INSTRUCTIONS
        ) from exc
    handle = config.KAGGLE_HANDLES.get(name)
    if not handle:
        raise DatasetError(f"Unknown dataset '{name}'.")
    try:
        src_dir = Path(kagglehub.dataset_download(handle))
    except Exception as exc:  # network/auth errors vary widely
        raise DatasetError(f"Automatic download failed ({exc}).\n\n" + MANUAL_INSTRUCTIONS) from exc
    wanted = {"Fake.csv", "True.csv", "WELFake_Dataset.csv"}
    copied = []
    for file in src_dir.rglob("*.csv"):
        if file.name in wanted:
            config.DATASET_DIR.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file, config.DATASET_DIR / file.name)
            copied.append(file.name)
    if not copied:
        raise DatasetError("Download finished but expected CSV files were not found.\n\n" + MANUAL_INSTRUCTIONS)
    return f"Downloaded: {', '.join(copied)}"


# --------------------------------------------------------------------------- loading
def _read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, encoding="utf-8", on_bad_lines="skip", engine="python")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1", on_bad_lines="skip", engine="python")
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise DatasetError(f"Could not read '{path.name}': {exc}") from exc


def _require_columns(df: pd.DataFrame, cols: list[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise DatasetError(f"'{name}' is missing required column(s): {', '.join(missing)}. Found: {list(df.columns)}")


def load_isot() -> pd.DataFrame:
    """Load Fake.csv/True.csv and assign Fake=1, Real=0."""
    fake, real = _read_csv(config.FAKE_CSV), _read_csv(config.TRUE_CSV)
    for df, name in ((fake, "Fake.csv"), (real, "True.csv")):
        _require_columns(df, ["title", "text"], name)
    fake = fake.copy(); real = real.copy()
    fake["label"] = config.LABEL_FAKE
    real["label"] = config.LABEL_REAL
    fake["source_file"], real["source_file"] = "Fake.csv", "True.csv"
    combined = pd.concat([fake, real], ignore_index=True)
    for col in ("subject", "date"):
        if col not in combined.columns:
            combined[col] = pd.NA
    return combined[["title", "text", "subject", "date", "label", "source_file"]]


def _reuters_rate(df: pd.DataFrame, label: int) -> float:
    sub = df[df["label"] == label]
    if sub.empty:
        return 0.0
    head = sub["text"].fillna("").astype(str).str.slice(0, 120)
    return float(head.str.contains(r"\(Reuters\)", regex=True).mean())


def validate_label_mapping(df: pd.DataFrame, strict: bool = True) -> str:
    """Sanity-check the Fake=1/Real=0 mapping.

    Wire-agency datelines ("(Reuters)") belong overwhelmingly to the *real* class
    in these datasets. If they are far more common in the class labelled *fake*,
    the labels are probably inverted.
    """
    r_fake, r_real = _reuters_rate(df, config.LABEL_FAKE), _reuters_rate(df, config.LABEL_REAL)
    if r_fake > 0.05 and r_fake > 2 * r_real:
        msg = (f"Label mapping looks inverted: '(Reuters)' datelines appear in {r_fake:.0%} of 'fake' "
               f"articles but only {r_real:.0%} of 'real' ones.")
        if strict:
            raise DatasetError(msg)
        return msg
    return (f"Label mapping check passed ('(Reuters)' dateline rate: fake {r_fake:.1%}, real {r_real:.1%}).")


def load_welfake() -> pd.DataFrame:
    """Load WELFake and *infer* the label direction instead of trusting it.

    The dataset documentation and users disagree about whether 1 means real or
    fake, so the class that contains most wire-agency datelines is treated as
    "real". If the evidence is inconclusive the documented encoding
    (0 = fake, 1 = real) is used and a warning is logged.
    """
    df = _read_csv(config.WELFAKE_CSV)
    _require_columns(df, ["title", "text", "label"], "WELFake_Dataset.csv")
    df = df.copy()
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df[df["label"].isin([0, 1])].copy()
    df["label"] = df["label"].astype(int)
    rate = {v: _reuters_rate(df, v) for v in (0, 1)}
    if abs(rate[0] - rate[1]) >= 0.03:
        real_value = max(rate, key=rate.get)
        note = f"inferred from dateline evidence (raw label {real_value} = real)"
    else:
        real_value = 1
        note = "documented encoding assumed (raw 1 = real); evidence inconclusive"
        logger.warning("WELFake label direction could not be verified automatically.")
    df["label"] = df["label"].apply(lambda v: config.LABEL_REAL if v == real_value else config.LABEL_FAKE)
    df["subject"] = pd.NA
    df["date"] = pd.NA
    df["source_file"] = "WELFake_Dataset.csv"
    df.attrs["label_note"] = note
    return df[["title", "text", "subject", "date", "label", "source_file"]]


# --------------------------------------------------------------------------- cleaning
def clean_dataset(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Validate, de-duplicate and clean a raw combined dataset.

    Returns ``(clean_df, report)``; the report describes what was removed.
    """
    report: dict = {"raw_rows": int(len(raw))}
    df = raw.copy()
    df["title"] = df["title"].astype("string")
    df["text"] = df["text"].astype("string")
    report["missing_title"] = int(df["title"].isna().sum() + (df["title"].str.strip() == "").sum())
    report["missing_text"] = int(df["text"].isna().sum() + (df["text"].str.strip() == "").sum())
    report["missing_subject"] = int(df["subject"].isna().sum()) if "subject" in df else None
    report["missing_date"] = int(df["date"].isna().sum()) if "date" in df else None
    report["raw_exact_duplicates"] = int(df.duplicated(subset=["title", "text"]).sum())

    df["title"] = df["title"].fillna("").str.strip()
    df["text"] = df["text"].fillna("").str.strip()

    # 1) remove records without a usable body or headline
    before = len(df)
    df = df[(df["text"].str.len() >= 10) & (df["title"].str.len() >= 3)]
    report["empty_removed"] = int(before - len(df))
    if df.empty:
        raise DatasetError("No usable records remain: every row has an empty headline or article text.")

    # 2) conflicting duplicates (same article, different label) are ambiguous -> drop all
    df = df.copy()
    df["_key"] = [normalized_key(combine_title_text(t, x)) for t, x in zip(df["title"], df["text"])]
    nun = df.groupby("_key")["label"].transform("nunique")
    report["conflicting_removed"] = int((nun > 1).sum())
    df = df[nun == 1]

    # 3) exact duplicates, then near duplicates (same first 300 chars of body)
    before = len(df)
    df = df.drop_duplicates(subset="_key", keep="first")
    report["exact_duplicates_removed"] = int(before - len(df))
    df["_near"] = pd.Series([normalized_key(x, 300) for x in df["text"]], index=df.index, dtype="object")
    before = len(df)
    df = df[~(df.duplicated(subset="_near", keep="first") & (df["_near"].str.len() >= 100))]
    report["near_duplicates_removed"] = int(before - len(df))
    df = df.drop(columns=["_key", "_near"]).reset_index(drop=True)

    # 4) optional metadata
    df["subject"] = df["subject"].astype("string").str.strip()
    parsed = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    if df["date"].notna().any():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = pd.to_datetime(df["date"], errors="coerce", format="mixed")
    valid_dates = int(parsed.notna().sum())
    report["has_subject"] = bool(df["subject"].notna().any())
    report["has_date"] = bool(valid_dates >= 0.5 * max(len(df), 1))
    report["valid_dates"] = valid_dates
    df["date"] = parsed.dt.strftime("%Y-%m-%d")

    report["final_rows"] = int(len(df))
    report["fake_count"] = int((df["label"] == config.LABEL_FAKE).sum())
    report["real_count"] = int((df["label"] == config.LABEL_REAL).sum())
    if df.empty:
        raise DatasetError("No usable records remain after cleaning the dataset.")
    if df["label"].nunique() < 2:
        raise DatasetError("The dataset contains only one class after cleaning; cannot train a classifier.")
    return df, report


# --------------------------------------------------------------------------- public API
def build_dataset(prefer: str | None = None,
                  progress: Callable[[str], None] | None = None) -> tuple[pd.DataFrame, dict]:
    """Load raw files, validate labels, clean, and save ``processed_news.csv``."""
    say = progress or (lambda m: None)
    kind = prefer if prefer in ("isot", "welfake") and _files_exist(prefer) else available_dataset()
    if kind is None:
        raise DatasetError(MANUAL_INSTRUCTIONS)
    say(f"Loading {kind.upper()} dataset...")
    raw = load_isot() if kind == "isot" else load_welfake()
    label_note = raw.attrs.get("label_note", "labels assigned from file names (Fake.csv=1, True.csv=0)")
    say("Validating labels, removing missing/duplicate records...")
    mapping_msg = validate_label_mapping(raw, strict=(kind == "isot"))
    df, report = clean_dataset(raw)
    report.update({"dataset": kind.upper(), "label_note": label_note, "label_check": mapping_msg,
                   "source_url": config.DATASET_SOURCES["ISOT" if kind == "isot" else "WELFake"]})
    try:
        config.DATASET_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(config.PROCESSED_CSV, index=False, encoding="utf-8")
        config.DATASET_REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    except OSError as exc:
        logger.error("Could not save processed dataset: %s", exc)
    say(f"Dataset ready: {report['final_rows']:,} articles.")
    return df, report


def _files_exist(kind: str) -> bool:
    if kind == "isot":
        return config.FAKE_CSV.exists() and config.TRUE_CSV.exists()
    return config.WELFAKE_CSV.exists()


def load_processed() -> tuple[pd.DataFrame, dict] | None:
    """Load the cached processed dataset (no rebuild). Returns None if absent."""
    if not config.PROCESSED_CSV.exists():
        return None
    try:
        df = pd.read_csv(config.PROCESSED_CSV, encoding="utf-8", keep_default_na=True)
        df["title"] = df["title"].fillna("").astype(str)
        df["text"] = df["text"].fillna("").astype(str)
        report = {}
        if config.DATASET_REPORT_JSON.exists():
            report = json.loads(config.DATASET_REPORT_JSON.read_text(encoding="utf-8"))
        return df, report
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        logger.error("Processed dataset unreadable: %s", exc)
        return None


def load_dataset(force_rebuild: bool = False,
                 progress: Callable[[str], None] | None = None) -> tuple[pd.DataFrame, dict]:
    """Return (df, report), rebuilding from raw CSVs when necessary."""
    if not force_rebuild:
        cached = load_processed()
        if cached is not None:
            return cached
    return build_dataset(progress=progress)


def dataset_statistics(df: pd.DataFrame, report: dict) -> dict:
    """Statistics computed from the real data (columns that don't exist are None)."""
    stats = {
        "total": int(len(df)),
        "fake": int((df["label"] == config.LABEL_FAKE).sum()),
        "real": int((df["label"] == config.LABEL_REAL).sum()),
        "duplicates_in_processed": int(df.duplicated(subset=["title", "text"]).sum()),
        "missing": {c: int(df[c].isna().sum()) for c in df.columns},
        "subjects": None,
        "dates": None,
        "report": report,
    }
    if "subject" in df and df["subject"].notna().any():
        stats["subjects"] = df.groupby(["subject", "label"]).size().unstack(fill_value=0)
    if "date" in df and df["date"].notna().sum() > 0.5 * len(df):
        d = pd.to_datetime(df["date"], errors="coerce").dropna()
        stats["dates"] = d.dt.to_period("M").value_counts().sort_index()
    return stats

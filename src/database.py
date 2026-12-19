"""SQLite storage for prediction history (parameterised queries only)."""
from __future__ import annotations

import logging
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import pandas as pd

from src import config

logger = logging.getLogger(__name__)

SORTABLE = {"id": "id", "headline": "headline COLLATE NOCASE", "category": "predicted_category",
            "confidence": "confidence", "model": "model_name", "timestamp": "timestamp",
            "source": "input_source"}
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class DatabaseError(RuntimeError):
    """User-friendly wrapper for sqlite3 errors."""


class PredictionDB:
    def __init__(self, path: Path = config.DB_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _conn(self):
        try:
            conn = sqlite3.connect(self.path, timeout=10)
            conn.row_factory = sqlite3.Row
        except sqlite3.Error as exc:
            raise DatabaseError(f"Cannot open the database: {exc}") from exc
        try:
            yield conn
            conn.commit()
        except sqlite3.Error as exc:
            conn.rollback()
            logger.error("Database error: %s", exc)
            raise DatabaseError(f"Database error: {exc}") from exc
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._conn() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                headline TEXT NOT NULL,
                article_text TEXT,
                predicted_category TEXT NOT NULL,
                confidence REAL,
                model_name TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                input_source TEXT NOT NULL,
                text_length INTEGER DEFAULT 0)""")
            c.execute("CREATE INDEX IF NOT EXISTS idx_pred_time ON predictions(timestamp)")

    # ---- writes
    @staticmethod
    def _prepare_text(text: str, store_full_text: bool, excerpt_length: int) -> str | None:
        if not store_full_text:
            return None
        text = text or ""
        return text[:excerpt_length] if excerpt_length and excerpt_length > 0 else text

    def add_prediction(self, headline: str, text: str, category: str, confidence: float | None,
                       model_name: str, timestamp: str | None, source: str,
                       store_full_text: bool = True, excerpt_length: int = 0, text_length: int = 0) -> int:
        row = (headline or "(no headline)", self._prepare_text(text, store_full_text, excerpt_length),
               category, confidence, model_name, timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
               source, text_length)
        with self._conn() as c:
            cur = c.execute("""INSERT INTO predictions (headline, article_text, predicted_category,
                confidence, model_name, timestamp, input_source, text_length)
                VALUES (?,?,?,?,?,?,?,?)""", row)
            return int(cur.lastrowid)

    def add_many(self, rows: list[dict], store_full_text: bool = True, excerpt_length: int = 0) -> int:
        """Insert many predictions. Each dict needs the add_prediction field names."""
        data = [(r["headline"] or "(no headline)", self._prepare_text(r.get("text", ""), store_full_text, excerpt_length),
                 r["category"], r.get("confidence"), r["model_name"],
                 r.get("timestamp") or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                 r["source"], r.get("text_length", 0)) for r in rows]
        with self._conn() as c:
            c.executemany("""INSERT INTO predictions (headline, article_text, predicted_category,
                confidence, model_name, timestamp, input_source, text_length)
                VALUES (?,?,?,?,?,?,?,?)""", data)
        return len(data)

    def delete(self, ids: list[int]) -> int:
        if not ids:
            return 0
        with self._conn() as c:
            cur = c.executemany("DELETE FROM predictions WHERE id = ?", [(int(i),) for i in ids])
            return cur.rowcount

    def clear(self) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM predictions")
            c.execute("DELETE FROM sqlite_sequence WHERE name = 'predictions'")

    # ---- reads
    def search(self, query: str = "", category: str | None = None, date_from: str | None = None,
               date_to: str | None = None, source: str | None = None, sort_by: str = "timestamp",
               descending: bool = True, limit: int | None = 2000) -> list[dict]:
        where, params = [], []
        if query:
            where.append("headline LIKE ? ESCAPE '\\'")
            esc = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            params.append(f"%{esc}%")
        if category and category != "All":
            where.append("predicted_category = ?"); params.append(category)
        if source and source != "All":
            where.append("input_source = ?"); params.append(source)
        for value, op in ((date_from, ">="), (date_to, "<=")):
            if value:
                if not _DATE_RE.match(value):
                    raise ValueError(f"Dates must use YYYY-MM-DD format (got '{value}').")
                where.append(f"substr(timestamp, 1, 10) {op} ?"); params.append(value)
        order_col = SORTABLE.get(sort_by, "timestamp")
        sql = "SELECT * FROM predictions"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += f" ORDER BY {order_col} {'DESC' if descending else 'ASC'}, id DESC"
        if limit:
            sql += " LIMIT ?"; params.append(int(limit))
        with self._conn() as c:
            return [dict(r) for r in c.execute(sql, params).fetchall()]

    def get(self, pred_id: int) -> dict | None:
        with self._conn() as c:
            row = c.execute("SELECT * FROM predictions WHERE id = ?", (int(pred_id),)).fetchone()
            return dict(row) if row else None

    def count(self) -> int:
        with self._conn() as c:
            return int(c.execute("SELECT COUNT(*) FROM predictions").fetchone()[0])

    def category_counts(self) -> dict[str, int]:
        with self._conn() as c:
            rows = c.execute("SELECT predicted_category, COUNT(*) n FROM predictions GROUP BY 1").fetchall()
        return {r["predicted_category"]: int(r["n"]) for r in rows}

    def stats(self) -> dict:
        counts = self.category_counts()
        fake, real = counts.get(config.TEXT_FAKE, 0), counts.get(config.TEXT_REAL, 0)
        total = fake + real
        return {"total": total, "fake": fake, "real": real, "fake_pct": (100.0 * fake / total) if total else 0.0}

    def daily_counts(self) -> pd.DataFrame:
        """Predictions per day and category (for the trend chart)."""
        with self._conn() as c:
            rows = c.execute("""SELECT substr(timestamp,1,10) AS day, predicted_category AS category,
                COUNT(*) AS n FROM predictions GROUP BY 1, 2 ORDER BY 1""").fetchall()
        return pd.DataFrame([dict(r) for r in rows], columns=["day", "category", "n"])

    def to_dataframe(self, **filters) -> pd.DataFrame:
        rows = self.search(limit=None, **filters)
        cols = ["id", "headline", "article_text", "predicted_category", "confidence", "model_name",
                "timestamp", "input_source", "text_length"]
        return pd.DataFrame(rows, columns=cols)

    def export_csv(self, path, **filters) -> int:
        df = self.to_dataframe(**filters)
        df.to_csv(path, index=False, encoding="utf-8-sig")
        return len(df)

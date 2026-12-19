"""Prediction History page (SQLite)."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from gui import styles as S
from gui.widgets import (BasePage, DataTable, ScrollText, ask_save_path, danger_button, pct, primary_button,
                         secondary_button)
from src import config
from src.database import DatabaseError
from src.report_generator import ReportError, individual_report, history_report

SORT_CHOICES = {"Newest first": ("timestamp", True), "Oldest first": ("timestamp", False),
                "Headline A-Z": ("headline", False), "Category": ("category", False),
                "Highest confidence": ("confidence", True), "Model": ("model", False)}


class PredictionHistoryPage(BasePage):
    title = "Prediction History"
    subtitle = "Stored locally on this computer in database/fake_news.db"

    def build(self) -> None:
        bar = tk.Frame(self.content, bg=S.WHITE, highlightbackground=S.BORDER, highlightthickness=1)
        bar.pack(fill="x")
        inner = tk.Frame(bar, bg=S.WHITE)
        inner.pack(fill="x", padx=12, pady=10)
        self.q = tk.StringVar()
        self.cat = tk.StringVar(value="All")
        self.src = tk.StringVar(value="All")
        self.dfrom, self.dto = tk.StringVar(), tk.StringVar()
        self.sort = tk.StringVar(value="Newest first")
        fields = [("Search headline", ttk.Entry(inner, textvariable=self.q, width=26)),
                  ("Category", ttk.Combobox(inner, textvariable=self.cat, state="readonly", width=16,
                                            values=["All", config.TEXT_FAKE, config.TEXT_REAL])),
                  ("Source", ttk.Combobox(inner, textvariable=self.src, state="readonly", width=8,
                                          values=["All", "manual", "csv", "txt"])),
                  ("From (YYYY-MM-DD)", ttk.Entry(inner, textvariable=self.dfrom, width=13)),
                  ("To (YYYY-MM-DD)", ttk.Entry(inner, textvariable=self.dto, width=13)),
                  ("Sort", ttk.Combobox(inner, textvariable=self.sort, state="readonly", width=18,
                                        values=list(SORT_CHOICES)))]
        for i, (label, widget) in enumerate(fields):
            tk.Label(inner, text=label, bg=S.WHITE, fg=S.MUTED, font=S.F_SMALL).grid(row=0, column=i, sticky="w", padx=4)
            widget.grid(row=1, column=i, padx=4, sticky="ew")
        primary_button(inner, "Apply", self.refresh).grid(row=1, column=len(fields), padx=(8, 2))
        secondary_button(inner, "Reset", self.reset).grid(row=1, column=len(fields) + 1, padx=2)
        self.table = DataTable(self.content, [("id", "ID", 50, "center"), ("headline", "Headline", 380, "w"),
                                              ("cat", "Prediction", 120, "center"), ("conf", "Confidence", 80, "center"),
                                              ("model", "Model", 140, "w"), ("time", "Time", 135, "center"),
                                              ("src", "Source", 65, "center")], height=14)
        self.table.pack(fill="both", expand=True, pady=10)
        self.table.bind_double(self.view_full)
        row = tk.Frame(self.content, bg=S.BG)
        row.pack(fill="x")
        self.count_label = tk.Label(row, text="", bg=S.BG, fg=S.MUTED)
        self.count_label.pack(side="left")
        for text, cmd, kind in (("Clear history", self.clear_all, "danger"), ("Delete selected", self.delete_selected, "danger"),
                                ("Export PDF", self.export_pdf, "sec"), ("Export CSV", self.export_csv, "sec"),
                                ("Selected: PDF report", self.selected_pdf, "sec"), ("View full text", self.view_full, "pri")):
            maker = {"danger": danger_button, "sec": secondary_button, "pri": primary_button}[kind]
            maker(row, text, cmd).pack(side="right", padx=4)

    def _filters(self) -> dict:
        key, desc = SORT_CHOICES[self.sort.get()]
        return {"query": self.q.get().strip(), "category": self.cat.get(), "source": self.src.get(),
                "date_from": self.dfrom.get().strip() or None, "date_to": self.dto.get().strip() or None,
                "sort_by": key, "descending": desc}

    def on_show(self) -> None:
        self.refresh()

    def reset(self) -> None:
        self.q.set(""); self.cat.set("All"); self.src.set("All")
        self.dfrom.set(""); self.dto.set(""); self.sort.set("Newest first")
        self.refresh()

    def refresh(self) -> None:
        if not self.require_db():
            return
        try:
            rows = self.services.db.search(limit=5000, **self._filters())
            total = self.services.db.count()
        except ValueError as exc:
            self.warn(str(exc), "Invalid filter")
            return
        except DatabaseError as exc:
            self.error(str(exc), "Database error")
            return
        self.table.clear()
        for r in rows:
            self.table.add((r["id"], r["headline"][:120], r["predicted_category"],
                            "n/a" if r["confidence"] is None else pct(r["confidence"]), r["model_name"],
                            r["timestamp"], r["input_source"]), iid=r["id"],
                           tags=("fake" if "Fake" in r["predicted_category"] else "real",))
        self.count_label.config(text=f"Showing {len(rows):,} of {total:,} records")

    def _selected_record(self) -> dict | None:
        ids = self.table.selected_ids()
        if not ids:
            self.warn("Select a record first.")
            return None
        try:
            return self.services.db.get(int(ids[0]))
        except DatabaseError as exc:
            self.error(str(exc), "Database error")
            return None

    def view_full(self) -> None:
        rec = self._selected_record()
        if rec is None:
            return
        win = tk.Toplevel(self)
        win.title(f"Prediction #{rec['id']}")
        win.geometry("760x560")
        win.configure(bg=S.WHITE)
        conf = "n/a" if rec["confidence"] is None else pct(rec["confidence"])
        header = (f"{rec['predicted_category']}   |   confidence: {conf}   |   {rec['model_name']}   |   {rec['timestamp']}   |   source: {rec['input_source']}")
        tk.Label(win, text=header, bg=S.WHITE, fg=S.NAVY, font=S.F_BOLD, wraplength=720, justify="left").pack(
            fill="x", padx=14, pady=(12, 4))
        body = ScrollText(win, height=20, readonly=True)
        body.pack(fill="both", expand=True, padx=14, pady=6)
        text = rec["article_text"] if rec["article_text"] is not None else "(Article text was not stored - privacy setting.)"
        body.set(f"{rec['headline']}\n\n{text}")
        tk.Label(win, text=config.DISCLAIMER_SHORT, bg=S.WHITE, fg=S.RED, font=S.F_SMALL, wraplength=720,
                 justify="left").pack(fill="x", padx=14, pady=(0, 10))

    def delete_selected(self) -> None:
        ids = self.table.selected_ids()
        if not ids:
            self.warn("Select one or more records to delete.")
            return
        if not self.confirm(f"Delete {len(ids)} selected record(s)? This cannot be undone."):
            return
        try:
            self.services.db.delete([int(i) for i in ids])
        except DatabaseError as exc:
            self.error(str(exc), "Database error")
        self.refresh()

    def clear_all(self) -> None:
        if not self.require_db():
            return
        if not self.confirm("Delete ALL prediction history? This cannot be undone."):
            return
        try:
            self.services.db.clear()
        except DatabaseError as exc:
            self.error(str(exc), "Database error")
        self.refresh()

    def export_csv(self) -> None:
        if not self.require_db():
            return
        path = ask_save_path("Export history", "prediction_history.csv", ".csv")
        if not path:
            return
        try:
            f = self._filters()
            n = self.services.db.export_csv(path, **f)
            self.info(f"{n:,} records exported to:\n{path}")
        except (DatabaseError, OSError, ValueError) as exc:
            self.error(str(exc), "Export failed")

    def export_pdf(self) -> None:
        if not self.require_db():
            return
        path = ask_save_path("Export history report", "prediction_history_report.pdf", ".pdf")
        if not path:
            return
        try:
            df = self.services.db.to_dataframe(**self._filters())
            history_report(path, df, self.services.metrics)
            self.info(f"Report saved to:\n{path}")
        except (DatabaseError, ReportError, ValueError) as exc:
            self.error(str(exc), "PDF export failed")

    def selected_pdf(self) -> None:
        rec = self._selected_record()
        if rec is None:
            return
        path = ask_save_path("Save analysis report", f"analysis_{rec['id']}.pdf", ".pdf")
        if not path:
            return
        try:
            individual_report(path, {"headline": rec["headline"], "text": rec["article_text"] or "",
                                     "label_text": rec["predicted_category"], "confidence": rec["confidence"],
                                     "model_name": rec["model_name"], "timestamp": rec["timestamp"],
                                     "text_length": rec["text_length"]}, self.services.metrics)
            self.info(f"Report saved to:\n{path}")
        except ReportError as exc:
            self.error(str(exc), "PDF export failed")

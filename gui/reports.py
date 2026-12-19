"""Reports page: PDF/CSV exports."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

import pandas as pd

from gui import styles as S
from gui.widgets import BasePage, Card, ask_save_path, info_label, secondary_button, primary_button
from src.database import DatabaseError
from src.report_generator import (ReportError, batch_report, export_csv, history_report, individual_report,
                                  model_performance_report)

LAST = "Last analysis (this session)"


class ReportsPage(BasePage):
    title = "Reports"
    subtitle = "Generate PDF or CSV reports. Reports repeat the model's limitations and the fact-checking disclaimer."

    def build(self) -> None:
        self.content.grid_columnconfigure(0, weight=1, uniform="r")
        self.content.grid_columnconfigure(1, weight=1, uniform="r")
        # individual
        c1 = Card(self.content, "Individual news analysis report")
        c1.grid(row=0, column=0, sticky="nsew", padx=(0, 6), pady=(0, 10))
        info_label(c1.body, "Choose the last analysis or a record from your history.", wrap=420, fg=S.MUTED).pack(fill="x")
        self.pick = tk.StringVar(value=LAST)
        self.pick_box = ttk.Combobox(c1.body, textvariable=self.pick, state="readonly", width=60, values=[LAST])
        self.pick_box.pack(fill="x", pady=6)
        r = tk.Frame(c1.body, bg=S.WHITE); r.pack(fill="x")
        primary_button(r, "Generate PDF", self.individual_pdf).pack(side="left")
        secondary_button(r, "Export CSV", self.individual_csv).pack(side="left", padx=6)
        # batch
        c2 = Card(self.content, "Batch analysis report")
        c2.grid(row=0, column=1, sticky="nsew", padx=(6, 0), pady=(0, 10))
        info_label(c2.body, "Uses the most recent batch analysis from the Batch page.", wrap=420, fg=S.MUTED).pack(fill="x")
        r = tk.Frame(c2.body, bg=S.WHITE); r.pack(fill="x", pady=(40, 0))
        primary_button(r, "Generate PDF", self.batch_pdf).pack(side="left")
        secondary_button(r, "Export CSV", self.batch_csv).pack(side="left", padx=6)
        # history
        c3 = Card(self.content, "Prediction history report")
        c3.grid(row=1, column=0, sticky="nsew", padx=(0, 6))
        info_label(c3.body, "Includes every record currently stored in the history database.", wrap=420, fg=S.MUTED).pack(fill="x")
        r = tk.Frame(c3.body, bg=S.WHITE); r.pack(fill="x", pady=(40, 0))
        primary_button(r, "Generate PDF", self.history_pdf).pack(side="left")
        secondary_button(r, "Export CSV", self.history_csv).pack(side="left", padx=6)
        # model
        c4 = Card(self.content, "Model performance report")
        c4.grid(row=1, column=1, sticky="nsew", padx=(6, 0))
        info_label(c4.body, "Metrics for all trained models plus dataset information.", wrap=420, fg=S.MUTED).pack(fill="x")
        r = tk.Frame(c4.body, bg=S.WHITE); r.pack(fill="x", pady=(40, 0))
        primary_button(r, "Generate PDF", self.model_pdf).pack(side="left")
        secondary_button(r, "Export CSV", self.model_csv).pack(side="left", padx=6)

    def on_show(self) -> None:
        values = [LAST]
        if self.services.db is not None:
            try:
                values += [f"#{r['id']} | {r['headline'][:70]}" for r in self.services.db.search(limit=100)]
            except DatabaseError:
                pass
        self.pick_box.config(values=values)

    def _guard(self, func) -> None:
        try:
            func()
        except (ReportError, DatabaseError, OSError, ValueError) as exc:
            self.error(str(exc), "Export failed")

    def _record(self) -> dict | None:
        choice = self.pick.get()
        if choice == LAST:
            r = self.services.last_result
            if r is None:
                self.warn("No analysis has been run in this session. Pick a record from history instead.")
                return None
            return r.to_dict() | {"label_text": r.label_text}
        rec = self.services.db.get(int(choice.split("|")[0].strip("# ").strip()))
        if rec is None:
            self.warn("That record no longer exists.")
            return None
        return {"headline": rec["headline"], "text": rec["article_text"] or "", "label_text": rec["predicted_category"],
                "confidence": rec["confidence"], "model_name": rec["model_name"], "timestamp": rec["timestamp"],
                "text_length": rec["text_length"]}

    def _done(self, path) -> None:
        self.info(f"Saved to:\n{path}")

    def individual_pdf(self) -> None:
        def go():
            rec = self._record()
            path = rec and ask_save_path("Save report", "news_analysis_report.pdf", ".pdf")
            if path:
                individual_report(path, rec, self.services.metrics); self._done(path)
        self._guard(go)

    def individual_csv(self) -> None:
        def go():
            rec = self._record()
            path = rec and ask_save_path("Save CSV", "news_analysis.csv", ".csv")
            if path:
                export_csv(pd.DataFrame([{k: rec.get(k) for k in ("headline", "label_text", "confidence", "model_name",
                                                                 "timestamp", "text_length")}]), path); self._done(path)
        self._guard(go)

    def _batch(self):
        b = self.services.last_batch
        if b is None or b.results.empty:
            self.warn("Run a batch analysis first.")
            return None
        return b

    def batch_pdf(self) -> None:
        def go():
            b = self._batch()
            path = b and ask_save_path("Save report", "batch_report.pdf", ".pdf")
            if path:
                batch_report(path, b.results, self.services.metrics, b.model_name); self._done(path)
        self._guard(go)

    def batch_csv(self) -> None:
        def go():
            from src.batch_analysis import export_results_csv
            b = self._batch()
            path = b and ask_save_path("Save CSV", "batch_predictions.csv", ".csv")
            if path:
                export_results_csv(b.results, path); self._done(path)
        self._guard(go)

    def history_pdf(self) -> None:
        def go():
            if not self.require_db():
                return
            path = ask_save_path("Save report", "prediction_history_report.pdf", ".pdf")
            if path:
                history_report(path, self.services.db.to_dataframe(), self.services.metrics); self._done(path)
        self._guard(go)

    def history_csv(self) -> None:
        def go():
            if not self.require_db():
                return
            path = ask_save_path("Save CSV", "prediction_history.csv", ".csv")
            if path:
                self.services.db.export_csv(path); self._done(path)
        self._guard(go)

    def model_pdf(self) -> None:
        def go():
            path = ask_save_path("Save report", "model_performance_report.pdf", ".pdf")
            if path:
                model_performance_report(path, self.services.metrics); self._done(path)
        self._guard(go)

    def model_csv(self) -> None:
        def go():
            m = self.services.metrics
            if not m:
                self.warn("No trained models yet."); return
            rows = [{"model": n, **{k: r.get(k) for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "cv_f1_macro")}}
                    for n, r in m["models"].items()]
            path = ask_save_path("Save CSV", "model_metrics.csv", ".csv")
            if path:
                export_csv(pd.DataFrame(rows), path); self._done(path)
        self._guard(go)

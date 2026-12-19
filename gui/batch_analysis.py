"""Batch Article Analysis page (CSV / TXT)."""
from __future__ import annotations

import logging
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

from gui import styles as S
from gui.widgets import (BasePage, Card, DataTable, FigureFrame, ask_save_path, info_label, pct, primary_button,
                         run_async, secondary_button)
from src import analytics, config
from src.batch_analysis import (analyze_csv, analyze_text_file, export_results_csv, preview_csv, read_csv_header)
from src.database import DatabaseError
from src.report_generator import ReportError, batch_report
from src.validation import ValidationError, suggest_column_mapping

logger = logging.getLogger(__name__)
NONE_CHOICE = "(none)"
MAX_ROWS_SHOWN = 2000


class BatchAnalysisPage(BasePage):
    title = "Batch Article Analysis"
    subtitle = "Analyse many articles from a CSV file (or a single TXT file) and export the predictions"

    def build(self) -> None:
        self.path: Path | None = None
        self.columns: list[str] = []
        self.batch = None
        self._busy = False
        top = Card(self.content, "1. Select file and map columns")
        top.pack(fill="x")
        b = top.body
        row = tk.Frame(b, bg=S.WHITE)
        row.pack(fill="x")
        self.path_var = tk.StringVar()
        ttk.Entry(row, textvariable=self.path_var, state="readonly").pack(side="left", fill="x", expand=True)
        secondary_button(row, "Browse CSV / TXT...", self.browse).pack(side="left", padx=(8, 0))
        maprow = tk.Frame(b, bg=S.WHITE)
        maprow.pack(fill="x", pady=(8, 0))
        self.map_vars = {k: tk.StringVar(value=NONE_CHOICE) for k in ("title", "text", "label")}
        self.map_boxes = {}
        for i, (key, label) in enumerate((("title", "Headline column"), ("text", "Article text column"),
                                          ("label", "True label column (optional, evaluation only)"))):
            tk.Label(maprow, text=label, bg=S.WHITE, font=S.F_SMALL, fg=S.MUTED).grid(row=0, column=i, sticky="w", padx=4)
            box = ttk.Combobox(maprow, textvariable=self.map_vars[key], state="readonly", width=28, values=[NONE_CHOICE])
            box.grid(row=1, column=i, sticky="ew", padx=4)
            maprow.grid_columnconfigure(i, weight=1)
            self.map_boxes[key] = box
        optrow = tk.Frame(b, bg=S.WHITE)
        optrow.pack(fill="x", pady=(8, 0))
        self.use_article = tk.BooleanVar(value=True)
        ttk.Checkbutton(optrow, text="Use article text (untick = headline only)", variable=self.use_article).pack(side="left")
        self.save_hist = tk.BooleanVar(value=True)
        ttk.Checkbutton(optrow, text="Save results to prediction history", variable=self.save_hist).pack(side="left", padx=16)
        self.analyze_btn = primary_button(optrow, "Analyze all valid records", self.run)
        self.analyze_btn.pack(side="right")
        self.progress = ttk.Progressbar(b, mode="determinate")
        self.progress.pack(fill="x", pady=(8, 0))
        self.status = info_label(b, "No file selected.", wrap=1000, fg=S.MUTED)
        self.status.pack(fill="x")

        mid = tk.Frame(self.content, bg=S.BG)
        mid.pack(fill="both", expand=True, pady=(10, 0))
        mid.grid_columnconfigure(0, weight=3)
        mid.grid_columnconfigure(1, weight=2)
        mid.grid_rowconfigure(0, weight=1)
        self.tabs = ttk.Notebook(mid)
        self.tabs.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        self.preview = DataTable(self.tabs, [("a", "Preview appears here", 300, "w")], height=8, selectmode="browse")
        self.results = DataTable(self.tabs, self._result_columns(), height=8, selectmode="browse")
        self.tabs.add(self.preview, text="File preview")
        self.tabs.add(self.results, text="Predictions")
        side = Card(mid, "Summary")
        side.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        self.summary = info_label(side.body, "Run an analysis to see results.", wrap=380)
        self.summary.pack(fill="x")
        self.chart = FigureFrame(side.body)
        self.chart.pack(fill="both", expand=True, pady=6)
        row = tk.Frame(side.body, bg=S.WHITE)
        row.pack(fill="x")
        secondary_button(row, "Export CSV", self.export_csv).pack(side="left")
        secondary_button(row, "Export PDF", self.export_pdf).pack(side="left", padx=8)

    @staticmethod
    def _result_columns():
        return [("row", "Row", 55, "center"), ("title", "Headline", 380, "w"), ("pred", "Prediction", 120, "center"),
                ("conf", "Confidence", 85, "center"), ("len", "Length", 70, "center")]

    # ---------------------------------------------------------------- file handling
    def browse(self) -> None:
        chosen = filedialog.askopenfilename(parent=self, title="Select a CSV or TXT file",
                                            filetypes=[("CSV or TXT", "*.csv *.txt"), ("CSV files", "*.csv"), ("Text files", "*.txt")])
        if not chosen:
            return
        path = Path(chosen)
        try:
            if path.suffix.lower() == ".csv":
                self.columns = read_csv_header(path)
                preview = preview_csv(path)
            elif path.suffix.lower() == ".txt":
                self.columns, preview = [], None
            else:
                raise ValidationError(f"Unsupported file format '{path.suffix}'. Use .csv or .txt.")
        except ValidationError as exc:
            self.error(str(exc), "Cannot use this file")
            return
        except Exception as exc:  # noqa: BLE001
            logger.exception("Could not open file")
            self.error(f"The file could not be read: {exc}", "Cannot use this file")
            return
        self.path = path
        self.path_var.set(str(path))
        self.batch = None
        self.results.clear()
        if preview is not None:
            guess = suggest_column_mapping(self.columns)
            for key, box in self.map_boxes.items():
                box.config(values=[NONE_CHOICE] + self.columns, state="readonly")
                self.map_vars[key].set(guess.get(key) or NONE_CHOICE)
            cols = [(c, c, 150, "w") for c in self.columns[:12]]
            self.preview.set_columns(cols)
            self.preview.clear()
            for _, r in preview.iterrows():
                self.preview.add([str(r[c])[:120] for c in self.columns[:12]])
            self.tabs.select(self.preview)
            self.status.config(text=f"{path.name}: {len(self.columns)} columns detected. Check the column mapping, then analyse.",
                               fg=S.MUTED)
        else:
            for box in self.map_boxes.values():
                box.config(state="disabled")
            self.preview.set_columns([("a", "TXT file", 500, "w")])
            self.preview.clear()
            self.preview.add([f"{path.name} will be analysed as a single article."])
            self.status.config(text="TXT file selected (single article).", fg=S.MUTED)

    def _mapping(self) -> dict:
        return {k: (None if v.get() == NONE_CHOICE else v.get()) for k, v in self.map_vars.items()}

    # ---------------------------------------------------------------- analysis
    def run(self) -> None:
        if self._busy:
            return
        if not self.require_model():
            return
        if self.path is None:
            self.warn("Select a CSV or TXT file first.")
            return
        predictor, path, use_article = self.services.predictor, self.path, self.use_article.get()
        mapping = self._mapping()
        is_csv = path.suffix.lower() == ".csv"
        self._busy = True
        self.analyze_btn.config(state="disabled")
        self.progress.config(mode="indeterminate")
        self.progress.start(12)
        self.status.config(text="Analysing... this can take a while for large files.", fg=S.MUTED)

        def work(progress):
            if is_csv:
                return analyze_csv(path, mapping, predictor, use_article=use_article,
                                   progress=lambda n: progress(n))
            return analyze_text_file(path, predictor, use_article=use_article)

        run_async(self, work, self._done, self._failed, lambda n: self.status.config(text=f"Processed {n:,} rows..."))

    def _finish_ui(self) -> None:
        self._busy = False
        self.progress.stop()
        self.progress.config(mode="determinate", value=0)
        self.analyze_btn.config(state="normal")

    def _failed(self, exc: Exception) -> None:
        self._finish_ui()
        self.status.config(text="Analysis failed.", fg=S.RED)
        self.error(str(exc), "Batch analysis failed")

    def _done(self, batch) -> None:
        self._finish_ui()
        self.batch = batch
        self.services.last_batch = batch
        df = batch.results
        self.results.set_columns(self._result_columns())
        self.results.clear()
        for r in df.head(MAX_ROWS_SHOWN).itertuples():
            conf = "n/a" if r.confidence is None or r.confidence != r.confidence else pct(r.confidence)
            self.results.add((r.row_number, str(r.title)[:140], r.prediction, conf, r.text_length),
                             tags=("fake" if r.prediction == config.TEXT_FAKE else "real",))
        self.tabs.select(self.results)
        n = len(df)
        lines = [f"Rows in file: {batch.total_rows:,}", f"Analysed: {n:,}", f"Skipped: {batch.skipped:,}"
                 + (f" ({', '.join(f'{k}: {v}' for k, v in batch.skip_reasons.items())})" if batch.skip_reasons else ""),
                 f"Potentially fake: {batch.fake_count:,}", f"Potentially real: {batch.real_count:,}",
                 f"Model: {batch.model_name}"]
        if n > MAX_ROWS_SHOWN:
            lines.append(f"(Table shows the first {MAX_ROWS_SHOWN:,}; export for all rows.)")
        if batch.evaluation:
            ev = batch.evaluation
            lines.append("")
            lines.append(f"Retrospective check vs. your label column: accuracy {ev['accuracy']:.1%} on {ev['evaluated_rows']:,} rows"
                         if "accuracy" in ev else ev["note"])
        self.summary.config(text="\n".join(lines))
        self.chart.show(analytics.class_distribution(batch.fake_count, batch.real_count,
                                                     "Prediction distribution", "Articles"))
        self.status.config(text=f"Done: {n:,} articles analysed.", fg=S.GREEN)
        if self.save_hist.get() and n and self.services.db is not None:
            try:
                saved = self.services.save_batch(df, "csv" if self.path.suffix.lower() == ".csv" else "txt")
                self.status.config(text=f"Done: {n:,} articles analysed; {saved:,} saved to history.", fg=S.GREEN)
            except DatabaseError as exc:
                self.error(str(exc), "Could not save to history")

    # ---------------------------------------------------------------- export
    def _need_results(self) -> bool:
        if self.batch is None or self.batch.results.empty:
            self.warn("Run an analysis first.")
            return False
        return True

    def export_csv(self) -> None:
        if not self._need_results():
            return
        path = ask_save_path("Export predictions", "batch_predictions.csv", ".csv")
        if not path:
            return
        try:
            n = export_results_csv(self.batch.results, path)
            self.info(f"{n:,} rows exported to:\n{path}")
        except OSError as exc:
            self.error(f"Could not write the CSV file: {exc}", "Export failed")

    def export_pdf(self) -> None:
        if not self._need_results():
            return
        path = ask_save_path("Export PDF report", "batch_report.pdf", ".pdf")
        if not path:
            return
        try:
            batch_report(path, self.batch.results, self.services.metrics, self.batch.model_name)
            self.info(f"Report saved to:\n{path}")
        except ReportError as exc:
            self.error(str(exc), "PDF export failed")

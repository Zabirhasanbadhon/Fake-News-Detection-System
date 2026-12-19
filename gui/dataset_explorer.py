"""Dataset Explorer page."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from gui import styles as S
from gui.widgets import BasePage, Card, DataTable, info_label, primary_button, run_async, secondary_button
from src import config
from src.data_loader import DatasetError, available_dataset, build_dataset

MAX_ROWS = 500


class DatasetExplorerPage(BasePage):
    title = "Dataset Explorer"
    subtitle = "Statistics and samples from the training dataset (not your prediction history)"

    def build(self) -> None:
        self.message = tk.Frame(self.content, bg="#FFF4E0", highlightbackground="#F0C36D", highlightthickness=1)
        self.message_label = info_label(self.message, "", bg="#FFF4E0", wrap=900)
        self.message_label.pack(side="left", padx=12, pady=8)
        self.prepare_btn = primary_button(self.message, "Prepare dataset", self.prepare)
        self.prepare_btn.pack(side="right", padx=12, pady=6)

        self.stats_card = Card(self.content, "Dataset statistics")
        self.stats_label = info_label(self.stats_card.body, "", wrap=1000)
        self.stats_label.pack(fill="x")

        bar = tk.Frame(self.content, bg=S.BG)
        self.bar = bar
        self.q = tk.StringVar()
        self.cls = tk.StringVar(value="All")
        self.subject = tk.StringVar(value="All")
        ttk.Entry(bar, textvariable=self.q, width=34).pack(side="left")
        ttk.Combobox(bar, textvariable=self.cls, state="readonly", width=10, values=["All", "Fake", "Real"]).pack(side="left", padx=6)
        self.subject_box = ttk.Combobox(bar, textvariable=self.subject, state="readonly", width=18, values=["All"])
        self.subject_box.pack(side="left", padx=6)
        primary_button(bar, "Search / filter", self.apply).pack(side="left", padx=6)
        secondary_button(bar, "Random sample", self.sample).pack(side="left")
        self.table = DataTable(self.content, [("label", "Class", 60, "center"), ("title", "Headline", 480, "w"),
                                              ("subject", "Subject", 110, "w"), ("date", "Date", 90, "center"),
                                              ("words", "Words", 60, "center")], height=12, selectmode="browse")
        self.count = tk.Label(self.content, text="", bg=S.BG, fg=S.MUTED)

    def on_show(self) -> None:
        data = self.services.dataset()
        for w in (self.stats_card, self.bar, self.table, self.count):
            w.pack_forget()
        self.message.pack_forget()
        if data is None:
            raw = available_dataset()
            self.message_label.config(text=(self.services.dataset_error if raw is None else
                                            f"Raw {raw.upper()} files found but not prepared yet. Click 'Prepare dataset' "
                                            "(takes a minute: validates labels, removes duplicates)."))
            self.prepare_btn.config(state="normal" if raw else "disabled")
            self.message.pack(fill="x", pady=(0, 8))
            return
        df, report, st = data
        self.df = df
        lines = [f"Dataset: {report.get('dataset', 'unknown')}   |   Records after cleaning: {st['total']:,}",
                 f"Fake: {st['fake']:,} ({100 * st['fake'] / max(st['total'], 1):.1f}%)   |   "
                 f"Real: {st['real']:,} ({100 * st['real'] / max(st['total'], 1):.1f}%)"]
        if report:
            lines.append(f"Raw rows: {report.get('raw_rows', 0):,}   |   raw exact duplicates: {report.get('raw_exact_duplicates', 0):,}   |   "
                         f"removed - empty: {report.get('empty_removed', 0):,}, conflicting: {report.get('conflicting_removed', 0):,}, "
                         f"duplicates: {report.get('exact_duplicates_removed', 0):,}, near-duplicates: {report.get('near_duplicates_removed', 0):,}")
            lines.append(f"Missing values in raw data - title: {report.get('missing_title', 0):,}, text: {report.get('missing_text', 0):,}"
                         + (f", subject: {report['missing_subject']:,}" if report.get("missing_subject") is not None else "")
                         + (f", date: {report['missing_date']:,}" if report.get("missing_date") is not None else ""))
            lines.append(f"Label check: {report.get('label_check', 'n/a')}")
        lines.append("Subject column: " + (f"{len(st['subjects'])} subjects" if st["subjects"] is not None else "not available in this dataset"))
        if st["dates"] is not None and len(st["dates"]):
            lines.append(f"Publication dates: {st['dates'].index.min()} to {st['dates'].index.max()} ({int(st['dates'].sum()):,} valid dates)")
        else:
            lines.append("Publication dates: not available / unreliable in this dataset")
        self.stats_label.config(text="\n".join(lines))
        subjects = ["All"] + (sorted(map(str, df["subject"].dropna().unique())) if st["subjects"] is not None else [])
        self.subject_box.config(values=subjects)
        self.stats_card.pack(fill="x")
        self.bar.pack(fill="x", pady=8)
        self.table.pack(fill="both", expand=True)
        self.count.pack(fill="x")
        self.sample()

    def _fill(self, frame) -> None:
        self.table.clear()
        for r in frame.head(MAX_ROWS).itertuples():
            self.table.add(("Fake" if r.label == config.LABEL_FAKE else "Real", str(r.title)[:150],
                            "" if r.subject != r.subject or r.subject is None else str(r.subject),
                            "" if r.date != r.date or r.date is None else str(r.date), len(str(r.text).split())),
                           tags=("fake" if r.label == config.LABEL_FAKE else "real",))
        self.count.config(text=f"Showing {min(len(frame), MAX_ROWS):,} of {len(frame):,} matching records")

    def apply(self) -> None:
        df = self.df
        if self.cls.get() != "All":
            df = df[df["label"] == (config.LABEL_FAKE if self.cls.get() == "Fake" else config.LABEL_REAL)]
        if self.subject.get() != "All":
            df = df[df["subject"].astype(str) == self.subject.get()]
        q = self.q.get().strip()
        if q:
            mask = df["title"].str.contains(q, case=False, regex=False) | df["text"].str.contains(q, case=False, regex=False)
            df = df[mask]
        self._fill(df)

    def sample(self) -> None:
        self.q.set(""); self.cls.set("All"); self.subject.set("All")
        self._fill(self.df.sample(min(50, len(self.df)), random_state=None))

    def prepare(self) -> None:
        self.prepare_btn.config(state="disabled")
        self.message_label.config(text="Preparing dataset... please wait.")

        def work(progress):
            return build_dataset(progress=lambda m: progress(m))

        def done(_):
            self.services.invalidate_dataset()
            self.on_show()

        def failed(exc):
            self.prepare_btn.config(state="normal")
            self.error(str(exc), "Dataset error")
            self.message_label.config(text=str(exc)[:300])

        run_async(self, work, done, failed, lambda m: self.message_label.config(text=m))

"""Analytics page: ten charts built from real data."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from gui import styles as S
from gui.widgets import BasePage, FigureFrame, ask_save_path, primary_button, secondary_button
from src import analytics
from src.database import DatabaseError


class AnalyticsPage(BasePage):
    title = "Analytics"
    subtitle = "Charts use your real dataset, prediction history and saved model metrics"

    def build(self) -> None:
        bar = tk.Frame(self.content, bg=S.BG)
        bar.pack(fill="x", pady=(0, 8))
        self.chart_var = tk.StringVar(value=analytics.CHART_NAMES[0])
        self.model_var = tk.StringVar()
        ttk.Combobox(bar, textvariable=self.chart_var, values=analytics.CHART_NAMES, state="readonly", width=40).pack(side="left")
        self.model_box = ttk.Combobox(bar, textvariable=self.model_var, state="readonly", width=24, values=[])
        self.model_box.pack(side="left", padx=8)
        tk.Label(bar, text="(model applies to confusion matrix / ROC)", bg=S.BG, fg=S.MUTED, font=S.F_SMALL).pack(side="left")
        primary_button(bar, "Show chart", self.draw).pack(side="left", padx=8)
        secondary_button(bar, "Save as PNG", self.save).pack(side="right")
        self.frame = FigureFrame(self.content)
        self.frame.pack(fill="both", expand=True)
        self.chart_var.trace_add("write", lambda *a: self.draw())
        self.model_var.trace_add("write", lambda *a: self.draw())
        self._ready = False

    def on_show(self) -> None:
        m = self.services.metrics
        self._ready = False
        self.model_box.config(values=list(m["models"]) if m else [])
        if m and not self.model_var.get():
            self.model_var.set(m["best_model"])
        self._ready = True
        self.draw()

    def draw(self) -> None:
        if not self._ready:
            return
        sv = self.services
        ds = sv.dataset()
        hist, daily = {"total": 0, "fake": 0, "real": 0}, None
        if sv.db is not None:
            try:
                hist, daily = sv.db.stats(), sv.db.daily_counts()
            except DatabaseError as exc:
                self.error(str(exc), "Database error")
        try:
            fig = analytics.build_chart(self.chart_var.get(), ds[2] if ds else None, hist, daily, sv.metrics,
                                        self.model_var.get() or None)
            self.frame.show(fig)
        except Exception as exc:  # noqa: BLE001 - never crash the UI on a chart
            self.error(f"The chart could not be drawn: {exc}", "Chart error")

    def save(self) -> None:
        path = ask_save_path("Save chart", "chart.png", ".png")
        if not path:
            return
        try:
            self.frame.save(path)
            self.info(f"Chart saved to:\n{path}")
        except Exception as exc:  # noqa: BLE001
            self.error(str(exc), "Save failed")

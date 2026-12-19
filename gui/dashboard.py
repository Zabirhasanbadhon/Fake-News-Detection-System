"""Dashboard: summary cards, recent predictions, dataset statistics."""
from __future__ import annotations

import tkinter as tk

from gui import styles as S
from gui.widgets import BasePage, Card, DataTable, StatCard, info_label, primary_button
from src.database import DatabaseError


class DashboardPage(BasePage):
    title = "Dashboard"
    subtitle = "Overview of your analysis activity and the trained model"

    def build(self) -> None:
        self.banner = tk.Frame(self.content, bg="#FFF4E0", highlightbackground="#F0C36D", highlightthickness=1)
        self.banner_label = info_label(self.banner, "", bg="#FFF4E0", wrap=900)
        self.banner_label.pack(side="left", padx=12, pady=8)
        primary_button(self.banner, "Open Settings", lambda: self.app.show_page("Settings")).pack(
            side="right", padx=12, pady=6)

        grid = tk.Frame(self.content, bg=S.BG)
        grid.pack(fill="x", pady=(4, 12))
        self.stats_grid = grid
        specs = [("total", "Articles analyzed", S.NAVY), ("fake", "Potentially fake", S.RED),
                 ("real", "Potentially real", S.GREEN), ("pct", "Fake prediction share", S.ORANGE),
                 ("model", "Best-performing model", S.BLUE), ("acc", "Model accuracy (test split)", S.BLUE)]
        self.cards: dict[str, StatCard] = {}
        for i, (key, title, color) in enumerate(specs):
            card = StatCard(grid, title, color)
            card.grid(row=i // 3, column=i % 3, sticky="nsew", padx=6, pady=6)
            grid.grid_columnconfigure(i % 3, weight=1)
            self.cards[key] = card

        lower = tk.Frame(self.content, bg=S.BG)
        lower.pack(fill="both", expand=True)
        lower.grid_columnconfigure(0, weight=3)
        lower.grid_columnconfigure(1, weight=2)
        lower.grid_rowconfigure(0, weight=1)
        recent = Card(lower, "Recent analyzed articles")
        recent.grid(row=0, column=0, sticky="nsew", padx=(6, 6))
        self.table = DataTable(recent.body, [("headline", "Headline", 330, "w"), ("cat", "Prediction", 120, "center"),
                                              ("conf", "Confidence", 80, "center"), ("time", "Time", 130, "center")],
                               height=9, selectmode="browse")
        self.table.pack(fill="both", expand=True)
        ds = Card(lower, "Dataset statistics")
        ds.grid(row=0, column=1, sticky="nsew", padx=(6, 6))
        self.ds_label = info_label(ds.body, "", wrap=360)
        self.ds_label.pack(fill="both", expand=True)

    def on_show(self) -> None:
        sv = self.services
        metrics = sv.metrics
        if sv.predictor is None:
            self.banner_label.config(text=sv.model_error or "No trained model available.")
            self.banner.pack(fill="x", pady=(0, 6), before=self.stats_grid)
        else:
            self.banner.pack_forget()
        stats = {"total": 0, "fake": 0, "real": 0, "fake_pct": 0.0}
        rows = []
        if sv.db is not None:
            try:
                stats = sv.db.stats()
                rows = sv.db.search(limit=10)
            except DatabaseError as exc:
                self.error(str(exc), "Database error")
        self.cards["total"].set(f"{stats['total']:,}", "from your prediction history")
        self.cards["fake"].set(f"{stats['fake']:,}")
        self.cards["real"].set(f"{stats['real']:,}")
        self.cards["pct"].set(f"{stats['fake_pct']:.1f}%" if stats["total"] else "-", "of analysed articles")
        if metrics:
            best = metrics["best_model"]
            self.cards["model"].set(best, f"trained {metrics.get('created', '')[:10]}")
            self.cards["acc"].set(f"{metrics['models'][best]['accuracy']:.2%}", "held-out test split, not real-world")
        else:
            self.cards["model"].set("-", "not trained yet")
            self.cards["acc"].set("-", "")
        self.table.clear()
        for r in rows:
            conf = "n/a" if r["confidence"] is None else f"{r['confidence']:.0%}"
            self.table.add((r["headline"][:90], r["predicted_category"], conf, r["timestamp"]),
                           tags=("fake" if "Fake" in r["predicted_category"] else "real",))
        data = sv.dataset()
        if data is None:
            self.ds_label.config(text=sv.dataset_error)
        else:
            _, report, st = data
            lines = [f"Dataset: {report.get('dataset', 'unknown')}",
                     f"Articles: {st['total']:,}",
                     f"Fake: {st['fake']:,}   Real: {st['real']:,}",
                     f"Fake share: {100 * st['fake'] / max(st['total'], 1):.1f}%"]
            if report:
                lines += [f"Raw rows loaded: {report.get('raw_rows', 0):,}",
                          f"Duplicates removed: {report.get('exact_duplicates_removed', 0) + report.get('near_duplicates_removed', 0):,}",
                          f"Empty records removed: {report.get('empty_removed', 0):,}"]
            self.ds_label.config(text="\n".join(lines))

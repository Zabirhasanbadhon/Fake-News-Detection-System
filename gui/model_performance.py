"""Model Performance page."""
from __future__ import annotations

import tkinter as tk

from gui import styles as S
from gui.widgets import (BasePage, Card, DataTable, FigureFrame, ScrollText, ask_save_path, info_label,
                         secondary_button)
from src import analytics
from src.explainability import EXPLANATION_CAVEAT, global_top_features
from src.report_generator import ReportError, model_performance_report

GENERALISATION_NOTE = ("Performance depends on the training dataset and may not generalise to different news sources, "
                       "topics, languages or time periods. These scores describe a held-out split of the same dataset "
                       "and are not a measure of real-world fact-checking ability.")


class ModelPerformancePage(BasePage):
    title = "Model Performance"
    subtitle = "Comparison of all trained models on the same held-out test split"

    def build(self) -> None:
        self.info_card = Card(self.content)
        self.info_card.pack(fill="x")
        self.info_label = info_label(self.info_card.body, "", wrap=1050)
        self.info_label.pack(fill="x")
        self.table = DataTable(self.content, [("model", "Model", 190, "w"), ("acc", "Accuracy", 80, "center"),
                                              ("prec", "Precision", 80, "center"), ("rec", "Recall", 80, "center"),
                                              ("f1", "F1-score", 80, "center"), ("auc", "ROC-AUC", 80, "center"),
                                              ("cv", "CV macro-F1", 90, "center"), ("proba", "Probabilities", 90, "center"),
                                              ("time", "Train (s)", 70, "center")], height=8, selectmode="browse")
        self.table.pack(fill="x", pady=8)
        self.table.bind_select(self.on_select)
        lower = tk.Frame(self.content, bg=S.BG)
        lower.pack(fill="both", expand=True)
        for c in range(3):
            lower.grid_columnconfigure(c, weight=1, uniform="p")
        lower.grid_rowconfigure(0, weight=1)
        self.cm_frame = FigureFrame(lower)
        self.cm_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        self.roc_frame = FigureFrame(lower)
        self.roc_frame.grid(row=0, column=1, sticky="nsew", padx=4)
        rep = Card(lower, "Classification report")
        rep.grid(row=0, column=2, sticky="nsew", padx=(4, 0))
        self.report = ScrollText(rep.body, height=10, font=S.F_MONO, readonly=True)
        self.report.pack(fill="both", expand=True)
        row = tk.Frame(self.content, bg=S.BG)
        row.pack(fill="x", pady=(6, 0))
        info_label(row, GENERALISATION_NOTE, bg=S.BG, wrap=760, fg=S.MUTED, font=S.F_SMALL).pack(side="left")
        secondary_button(row, "Export PDF report", self.export_pdf).pack(side="right")
        secondary_button(row, "Top model features", self.show_features).pack(side="right", padx=6)
        self.metrics = None

    def on_show(self) -> None:
        self.metrics = self.services.metrics
        self.table.clear()
        m = self.metrics
        if not m:
            self.info_label.config(text="No trained models found. Open Settings and click 'Retrain model' "
                                        "(the dataset must be available).")
            self.cm_frame.show(analytics.confusion_matrix_fig(None))
            self.roc_frame.show(analytics.roc_curve_fig(None))
            self.report.set("")
            return
        ds = m.get("dataset", {})
        self.info_label.config(text=(
            f"Best model: {m['best_model']} (selected by {m.get('selection_criterion')})   |   "
            f"Training set: {m['train_size']:,}   Test set: {m['test_size']:,}   |   Vocabulary: {m.get('vocabulary_size', 0):,} features   |   "
            f"Dataset: {ds.get('dataset', 'n/a')} ({ds.get('final_rows') or 0:,} articles)   |   Trained: {m.get('created', '')}"))
        for name, r in m["models"].items():
            self.table.add((name, f"{r['accuracy']:.4f}", f"{r['precision']:.4f}", f"{r['recall']:.4f}", f"{r['f1']:.4f}",
                            "n/a" if r.get("roc_auc") is None else f"{r['roc_auc']:.4f}",
                            "n/a" if r.get("cv_f1_macro") is None else f"{r['cv_f1_macro']:.4f}",
                            "yes" if r.get("supports_proba") else "no", r.get("train_seconds", "")),
                           iid=name, tags=("best",) if name == m["best_model"] else ())
        self.table.tree.selection_set(m["best_model"])

    def _selected(self) -> str | None:
        ids = self.table.selected_ids()
        return ids[0] if ids else (self.metrics or {}).get("best_model")

    def on_select(self) -> None:
        if not self.metrics:
            return
        name = self._selected()
        self.cm_frame.show(analytics.confusion_matrix_fig(self.metrics, name))
        self.roc_frame.show(analytics.roc_curve_fig(self.metrics, name))
        rep = self.metrics["models"][name]["classification_report"]
        lines = [f"{'':14}{'precision':>10}{'recall':>9}{'f1':>8}{'support':>9}"]
        for key in ("Real", "Fake", "macro avg", "weighted avg"):
            r = rep.get(key)
            if r:
                lines.append(f"{key:14}{r['precision']:>10.4f}{r['recall']:>9.4f}{r['f1-score']:>8.4f}{int(r['support']):>9}")
        lines.append(f"\naccuracy: {self.metrics['models'][name]['accuracy']:.4f}")
        self.report.set("\n".join(lines))

    def show_features(self) -> None:
        pred = self.services.predictor
        if pred is None:
            self.warn("No trained model loaded.")
            return
        info = global_top_features(pred.pipeline, 20)
        win = tk.Toplevel(self)
        win.title(f"Top features - {pred.model_name}")
        win.geometry("620x560")
        win.configure(bg=S.WHITE)
        box = ScrollText(win, height=24, font=S.F_MONO, readonly=True)
        box.pack(fill="both", expand=True, padx=12, pady=12)
        if not info.get("supported"):
            box.set("This model type does not expose feature weights.")
        elif info["directional"]:
            lines = ["Terms most associated with the FAKE class in training data:"] + \
                    [f"  {t:35} {w:+.3f}" for t, w in info["fake"]] + \
                    ["", "Terms most associated with the REAL class in training data:"] + \
                    [f"  {t:35} {w:+.3f}" for t, w in info["real"]]
            box.set("\n".join(lines) + f"\n\n{EXPLANATION_CAVEAT}")
        else:
            box.set("Most important features (tree-based model, no direction):\n" +
                    "\n".join(f"  {t:35} {w:.4f}" for t, w in info["important"]) + f"\n\n{EXPLANATION_CAVEAT}")

    def export_pdf(self) -> None:
        path = ask_save_path("Export model report", "model_performance_report.pdf", ".pdf")
        if not path:
            return
        try:
            model_performance_report(path, self.metrics)
            self.info(f"Report saved to:\n{path}")
        except ReportError as exc:
            self.error(str(exc), "PDF export failed")

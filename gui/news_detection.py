"""News Detection page: analyse one headline or article."""
from __future__ import annotations

import logging
import tkinter as tk
from tkinter import filedialog, ttk

from gui import styles as S
from gui.widgets import (BasePage, Card, DataTable, FactCheckPanel, ScrollText, ask_save_path, danger_button,
                         info_label, pct, primary_button, secondary_button)
from src import config
from src.explainability import FAKE_DIR, REAL_DIR, EXPLANATION_CAVEAT, explain_text, highlight_spans
from src.prediction import PredictionResult
from src.report_generator import ReportError, individual_report
from src.validation import ValidationError, count_words, read_text_file, validate_article

logger = logging.getLogger(__name__)


class NewsDetectionPage(BasePage):
    title = "News Detection"
    subtitle = "Analyse a headline or a full article for language patterns that resemble fake or real news"

    def build(self) -> None:
        self.content.grid_columnconfigure(0, weight=1, uniform="c")
        self.content.grid_columnconfigure(1, weight=1, uniform="c")
        self.content.grid_rowconfigure(0, weight=1)
        self._result: PredictionResult | None = None
        self._build_input()
        self._build_result()

    # ---------------------------------------------------------------- input
    def _build_input(self) -> None:
        card = Card(self.content, "Input")
        card.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        b = card.body
        self.mode = tk.StringVar(value="article")
        mode_row = tk.Frame(b, bg=S.WHITE)
        mode_row.pack(fill="x", pady=(0, 8))
        tk.Label(mode_row, text="Analysis mode:", bg=S.WHITE, font=S.F_BOLD).pack(side="left")
        ttk.Radiobutton(mode_row, text="Full article (headline + text)", variable=self.mode,
                        value="article").pack(side="left", padx=10)
        ttk.Radiobutton(mode_row, text="Headline only", variable=self.mode, value="headline").pack(side="left")

        tk.Label(b, text="News headline", bg=S.WHITE, font=S.F_BOLD, anchor="w").pack(fill="x")
        self.headline = tk.StringVar()
        self.headline_entry = ttk.Entry(b, textvariable=self.headline, font=S.F_BASE)
        self.headline_entry.pack(fill="x", pady=(2, 8))
        self.headline.trace_add("write", lambda *a: self._update_counter())

        tk.Label(b, text="Full article text", bg=S.WHITE, font=S.F_BOLD, anchor="w").pack(fill="x")
        self.article = ScrollText(b, height=12)
        self.article.pack(fill="both", expand=True, pady=(2, 4))
        self.article.text.bind("<KeyRelease>", lambda e: self._update_counter())
        self.counter = tk.Label(b, text="0 characters | 0 words", bg=S.WHITE, fg=S.MUTED, font=S.F_SMALL, anchor="w")
        self.counter.pack(fill="x")

        row = tk.Frame(b, bg=S.WHITE)
        row.pack(fill="x", pady=(10, 0))
        self.analyze_btn = primary_button(row, "Analyze News", self.analyze)
        self.analyze_btn.pack(side="left")
        secondary_button(row, "Load TXT File", self.load_txt).pack(side="left", padx=8)
        secondary_button(row, "Clear", self.clear).pack(side="left")

    def _update_counter(self) -> None:
        text = self.article.get()
        head = self.headline.get()
        self.counter.config(text=f"{len(text) + len(head):,} characters | {count_words(text) + count_words(head):,} words")

    def clear(self) -> None:
        self.headline.set("")
        self.article.set("")
        self._update_counter()
        self._result = None
        self._reset_result()

    def load_txt(self) -> None:
        path = filedialog.askopenfilename(parent=self, title="Select a TXT file",
                                          filetypes=[("Text files", "*.txt")])
        if not path:
            return
        try:
            content = read_text_file(path).strip()
        except ValidationError as exc:
            self.error(str(exc), "Cannot load file")
            return
        except OSError as exc:
            self.error(f"The file could not be read: {exc}", "Cannot load file")
            return
        lines = content.splitlines()
        first = lines[0].strip() if lines else ""
        if len(lines) > 1 and 0 < len(first) <= 200:
            self.headline.set(first)
            self.article.set("\n".join(lines[1:]).strip())
        else:
            self.article.set(content)
        self.mode.set("article")
        self._update_counter()

    # ---------------------------------------------------------------- result
    def _build_result(self) -> None:
        card = Card(self.content, "Prediction result")
        card.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        b = card.body
        self.badge = tk.Label(b, text="No analysis yet", bg="#E8ECF4", fg=S.MUTED, font=S.F_BIG, pady=14)
        self.badge.pack(fill="x")
        grid = tk.Frame(b, bg=S.WHITE)
        grid.pack(fill="x", pady=8)
        self.fields: dict[str, tk.Label] = {}
        names = [("conf", "Model confidence"), ("model", "Model"), ("len", "Text length"),
                 ("time", "Prediction time"), ("input", "Input headline")]
        for i, (key, label) in enumerate(names):
            tk.Label(grid, text=label + ":", bg=S.WHITE, fg=S.MUTED, font=S.F_SMALL, anchor="w").grid(
                row=i, column=0, sticky="nw", pady=1)
            val = info_label(grid, "-", wrap=330)
            val.grid(row=i, column=1, sticky="w", padx=8, pady=1)
            self.fields[key] = val
        self.explain = info_label(b, "", wrap=470, fg=S.TEXT)
        self.explain.pack(fill="x", pady=(2, 4))
        self.terms = DataTable(b, [("term", "Influential term / n-gram", 220, "w"), ("dir", "Learned association", 150, "w"),
                                   ("w", "Weight", 80, "center")], height=5, selectmode="browse")
        self.terms.pack(fill="x")
        self.terms.tree.tag_configure("fakeish", background=S.RED_BG)
        self.terms.tree.tag_configure("realish", background=S.GREEN_BG)
        self.caveat = info_label(b, "", wrap=470, fg=S.MUTED, font=S.F_SMALL)
        self.caveat.pack(fill="x", pady=(2, 2))
        self.highlight = ScrollText(b, height=5, readonly=True)
        self.highlight.pack(fill="both", expand=True, pady=(2, 4))
        self.highlight.text.tag_configure("fakeish", background="#F8C9C9")
        self.highlight.text.tag_configure("realish", background="#C5ECD3")
        self.highlight.text.tag_configure("neutral", background="#FFE8A8")
        self.disclaimer = info_label(b, config.DISCLAIMER_SHORT, wrap=470, fg=S.RED, font=S.F_SMALL)
        self.disclaimer.pack(fill="x", pady=(2, 4))
        row = tk.Frame(b, bg=S.WHITE)
        row.pack(fill="x")
        secondary_button(row, "Save PDF report", self.save_pdf).pack(side="left")
        FactCheckPanel(b).pack(fill="x", pady=(8, 0))

    def _reset_result(self) -> None:
        self.badge.config(text="No analysis yet", bg="#E8ECF4", fg=S.MUTED)
        for lbl in self.fields.values():
            lbl.config(text="-")
        self.explain.config(text="")
        self.caveat.config(text="")
        self.terms.clear()
        self.highlight.set("")

    # ---------------------------------------------------------------- analysis
    def analyze(self) -> None:
        if not self.require_model():
            return
        use_article = self.mode.get() == "article"
        try:
            title, text = validate_article(self.headline.get(), self.article.get(), use_article)
        except ValidationError as exc:
            self.warn(str(exc), "Invalid input")
            return
        try:
            result = self.services.predictor.predict_one(title, text, use_article, source="manual")
        except Exception as exc:  # noqa: BLE001
            logger.exception("Prediction failed")
            self.error(f"The analysis failed: {exc}")
            return
        self._result = result
        self.services.last_result = result
        self._show(result, title, text, use_article)
        self.services.save_prediction(result)

    def _show(self, r: PredictionResult, title: str, text: str, use_article: bool) -> None:
        fake = r.is_fake
        self.badge.config(text=r.label_text.upper(), bg=S.RED if fake else S.GREEN, fg=S.WHITE)
        conf = (f"{pct(r.confidence)} for the predicted class  (P(fake) = {pct(r.proba_fake)})"
                if r.confidence is not None else "Not available (this model does not output probabilities)")
        self.fields["conf"].config(text=conf)
        self.fields["model"].config(text=r.model_name)
        self.fields["len"].config(text=f"{r.text_length:,} characters, {r.word_count:,} words ({r.mode} mode)")
        self.fields["time"].config(text=r.timestamp)
        self.fields["input"].config(text=(r.headline or "(none)")[:200])
        kind = "article" if use_article else "headline"
        msg = (f"The model found language patterns in this {kind} that resemble "
               f"{'FAKE' if fake else 'REAL'} news examples in its training dataset. "
               f"{config.CONFIDENCE_NOTE}")
        if not use_article:
            msg += " Headline-only results are less reliable: the model was trained on headline + article text."
        self.explain.config(text=msg)
        self.terms.clear()
        self.caveat.config(text="")
        combined = f"{title}\n\n{text}".strip() if use_article else title
        shown = combined[:20000]
        self.highlight.set(shown)
        for tag in ("fakeish", "realish", "neutral"):
            self.highlight.text.tag_remove(tag, "1.0", "end")
        if self.services.settings.get("show_explanations"):
            try:
                info = explain_text(self.services.predictor.pipeline, title, text, use_article)
            except Exception as exc:  # noqa: BLE001 - explanation is optional
                logger.warning("Explanation failed: %s", exc)
                info = {"supported": False, "terms": [], "reason": "Explanation unavailable.", "caveat": EXPLANATION_CAVEAT}
            if info["terms"]:
                for t in info["terms"]:
                    tag = "fakeish" if t["direction"] == FAKE_DIR else "realish" if t["direction"] == REAL_DIR else ""
                    self.terms.add((t["term"], t["direction"], f"{t['weight']:+.3f}"), tags=(tag,))
                text_widget = self.highlight.text
                for start, end, direction in highlight_spans(shown, info["terms"]):
                    tag = "fakeish" if direction == FAKE_DIR else "realish" if direction == REAL_DIR else "neutral"
                    text_widget.tag_add(tag, f"1.0+{start}c", f"1.0+{end}c")
            self.caveat.config(text=info["caveat"] + (" " + info["reason"] if info.get("reason") else ""))

    def save_pdf(self) -> None:
        if self._result is None:
            self.warn("Analyse an article first, then save its report.")
            return
        path = ask_save_path("Save analysis report", "news_analysis_report.pdf", ".pdf")
        if not path:
            return
        try:
            individual_report(path, self._result.to_dict() | {"label_text": self._result.label_text},
                              self.services.metrics)
            self.info(f"Report saved to:\n{path}")
        except ReportError as exc:
            self.error(str(exc), "PDF export failed")

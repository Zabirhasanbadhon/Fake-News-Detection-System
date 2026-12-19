"""About page."""
from __future__ import annotations

import tkinter as tk

from gui import styles as S
from gui.widgets import BasePage, Card, FactCheckPanel, info_label, open_url
from src import config

ABOUT = (f"{config.APP_NAME} v{config.APP_VERSION}\n\n"
         "A desktop tool that screens news headlines and articles with machine-learning text classifiers "
         "(TF-IDF + scikit-learn). It estimates whether a text resembles examples of real or fake news in its "
         "training dataset.\n\n"
         "IMPORTANT: the application identifies language patterns. It cannot verify facts, and a prediction is "
         "not proof that an article is fake or real. Performance may not carry over to other sources, topics, "
         "languages or time periods. Always confirm claims with independent fact-checkers.\n\n"
         "Privacy: articles are processed locally; nothing is sent to external servers. Prediction history is "
         "stored in a local SQLite database and you can disable full-text storage in Settings.")


class AboutPage(BasePage):
    title = "About"
    subtitle = "Purpose, limitations and resources"

    def build(self) -> None:
        c = Card(self.content, "About this application")
        c.pack(fill="x")
        info_label(c.body, ABOUT, wrap=1000).pack(fill="x")
        f = Card(self.content, "Fact-checking resources")
        f.pack(fill="x")
        FactCheckPanel(f.body).pack(fill="x")
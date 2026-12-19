"""Main window: sidebar navigation + page container."""
from __future__ import annotations

import logging
import tkinter as tk
from tkinter import messagebox

from gui import styles as S
from gui.about import AboutPage
from gui.analytics_page import AnalyticsPage
from gui.batch_analysis import BatchAnalysisPage
from gui.dashboard import DashboardPage
from gui.dataset_explorer import DatasetExplorerPage
from gui.model_performance import ModelPerformancePage
from gui.news_detection import NewsDetectionPage
from gui.prediction_history import PredictionHistoryPage
from gui.reports import ReportsPage
from gui.settings import SettingsPage
from src import config
from src.services import AppServices

logger = logging.getLogger(__name__)

PAGES = [("Dashboard", DashboardPage), ("News Detection", NewsDetectionPage),
         ("Batch Article Analysis", BatchAnalysisPage), ("Prediction History", PredictionHistoryPage),
         ("Dataset Explorer", DatasetExplorerPage), ("Model Performance", ModelPerformancePage),
         ("Analytics", AnalyticsPage), ("Reports", ReportsPage), ("Settings", SettingsPage), ("About", AboutPage)]


class FakeNewsApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title(f"{config.APP_NAME}")
        self.geometry("1320x820")
        self.minsize(1080, 680)
        S.apply_theme(self)
        self._set_icon()
        self.services = AppServices()
        self.report_callback_exception = self._on_error
        sidebar = tk.Frame(self, bg=S.NAVY, width=235)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)
        tk.Label(sidebar, text="ZaBir HaSan", bg=S.NAVY, fg=S.WHITE, font=(S.FONT, 15, "bold"),
                 justify="left", anchor="w").pack(fill="x", padx=20, pady=(22, 2))
        tk.Label(sidebar, text="Text-pattern screening tool", bg=S.NAVY, fg="#8FA6C9", font=S.F_SMALL,
                 anchor="w").pack(fill="x", padx=20, pady=(0, 18))
        self.container = tk.Frame(self, bg=S.BG)
        self.container.pack(side="left", fill="both", expand=True)
        self.pages: dict[str, tk.Frame] = {}
        self.nav: dict[str, tk.Button] = {}
        for name, cls in PAGES:
            btn = tk.Button(sidebar, text=f"   {name}", anchor="w", relief="flat", bd=0, bg=S.NAVY, fg="#C9D6EE",
                            activebackground=S.NAVY_LIGHT, activeforeground=S.WHITE, font=S.F_BASE, pady=9,
                            cursor="hand2", command=lambda n=name: self.show_page(n))
            btn.pack(fill="x", padx=8, pady=1)
            self.nav[name] = btn
            try:
                page = cls(self.container, self)
            except Exception:  # keep the app usable if one page fails to build
                logger.exception("Page %s failed to build", name)
                page = tk.Frame(self.container, bg=S.BG)
                tk.Label(page, text=f"The '{name}' page could not be loaded. See logs/app.log.", bg=S.BG).pack(pady=40)
            self.pages[name] = page
        tk.Label(sidebar, text=f"v{config.APP_VERSION}", bg=S.NAVY, fg="#8FA6C9", font=S.F_SMALL).pack(
            side="bottom", pady=12)
        self.current: str | None = None
        self.show_page("Dashboard")

    def _set_icon(self) -> None:
        try:
            from PIL import Image, ImageTk
            from src.icon import ensure_icon
            self._icon = ImageTk.PhotoImage(Image.open(ensure_icon()))
            self.iconphoto(True, self._icon)
        except Exception as exc:  # icon is cosmetic
            logger.warning("Icon not loaded: %s", exc)

    def show_page(self, name: str) -> None:
        if self.current:
            self.pages[self.current].pack_forget()
            self.nav[self.current].config(bg=S.NAVY, fg="#C9D6EE")
        page = self.pages[name]
        page.pack(fill="both", expand=True)
        self.nav[name].config(bg=S.BLUE, fg=S.WHITE)
        self.current = name
        try:
            page.on_show()
        except Exception as exc:  # noqa: BLE001
            logger.exception("Page %s failed to refresh", name)
            messagebox.showerror("Error", f"Could not refresh this page:\n{exc}")

    def _on_error(self, exc, val, tb) -> None:
        logger.error("Unhandled GUI error", exc_info=(exc, val, tb))
        messagebox.showerror("Unexpected error", f"{val}\n\nDetails were written to logs/app.log.")

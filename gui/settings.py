"""Settings page: model, training, dataset, database and privacy."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from gui import styles as S
from gui.widgets import (BasePage, Card, ScrollText, ask_save_path, danger_button, info_label, open_folder,
                         primary_button, run_async, secondary_button)
from src import config
from src.data_loader import DatasetError, available_dataset, try_download
from src.database import DatabaseError
from src.feature_extraction import FeatureConfig
from src.train_model import TrainConfig, run_full_training


class SettingsPage(BasePage):
    title = "Settings"
    subtitle = "Model selection, retraining, dataset, database and privacy"

    def build(self) -> None:
        self._training = False
        self.content.grid_columnconfigure(0, weight=1, uniform="s")
        self.content.grid_columnconfigure(1, weight=1, uniform="s")
        self.content.grid_rowconfigure(1, weight=1)
        # --- model
        mc = Card(self.content, "Model")
        mc.grid(row=0, column=0, sticky="nsew", padx=(0, 6), pady=(0, 8))
        self.model_info = info_label(mc.body, "", wrap=460)
        self.model_info.pack(fill="x")
        row = tk.Frame(mc.body, bg=S.WHITE); row.pack(fill="x", pady=6)
        self.sel = tk.StringVar()
        self.sel_box = ttk.Combobox(row, textvariable=self.sel, state="readonly", width=28, values=[])
        self.sel_box.pack(side="left")
        secondary_button(row, "Use selected model", self.apply_model).pack(side="left", padx=8)
        # --- privacy
        pc = Card(self.content, "Privacy & history")
        pc.grid(row=0, column=1, sticky="nsew", padx=(6, 0), pady=(0, 8))
        self.store_text = tk.BooleanVar()
        self.explain_on = tk.BooleanVar()
        self.excerpt = tk.StringVar()
        ttk.Checkbutton(pc.body, text="Save full article text in history (untick = headline + metadata only)",
                        variable=self.store_text).pack(anchor="w")
        ttk.Checkbutton(pc.body, text="Show explanations (influential n-grams)", variable=self.explain_on).pack(anchor="w")
        r = tk.Frame(pc.body, bg=S.WHITE); r.pack(fill="x", pady=4)
        tk.Label(r, text="Store only first N characters (0 = all):", bg=S.WHITE).pack(side="left")
        ttk.Entry(r, textvariable=self.excerpt, width=8).pack(side="left", padx=6)
        r = tk.Frame(pc.body, bg=S.WHITE); r.pack(fill="x", pady=4)
        primary_button(r, "Save privacy settings", self.save_privacy).pack(side="left")
        secondary_button(r, "Export history CSV", self.export_history).pack(side="left", padx=6)
        danger_button(r, "Clear prediction history", self.clear_history).pack(side="left")
        self.db_info = info_label(pc.body, "", wrap=460, fg=S.MUTED, font=S.F_SMALL)
        self.db_info.pack(fill="x", pady=(6, 0))
        # --- training
        tc = Card(self.content, "Dataset & training")
        tc.grid(row=1, column=0, columnspan=2, sticky="nsew", pady=(0, 8))
        self.ds_info = info_label(tc.body, "", wrap=1050)
        self.ds_info.pack(fill="x")
        opts = tk.Frame(tc.body, bg=S.WHITE); opts.pack(fill="x", pady=6)
        self.v_feat, self.v_cv, self.v_test = tk.StringVar(value="50000"), tk.StringVar(value="3"), tk.StringVar(value="0.2")
        self.v_cap = tk.StringVar(value="")
        self.v_char, self.v_stop = tk.BooleanVar(value=False), tk.BooleanVar(value=False)
        for i, (label, var, w) in enumerate((("Max TF-IDF features", self.v_feat, 9), ("CV folds (0=off)", self.v_cv, 5),
                                             ("Test size", self.v_test, 6), ("Limit rows (blank = all)", self.v_cap, 9))):
            tk.Label(opts, text=label, bg=S.WHITE, fg=S.MUTED, font=S.F_SMALL).grid(row=0, column=i, sticky="w", padx=4)
            ttk.Entry(opts, textvariable=var, width=w).grid(row=1, column=i, sticky="w", padx=4)
        ttk.Checkbutton(opts, text="Add character n-grams", variable=self.v_char).grid(row=1, column=4, padx=10)
        ttk.Checkbutton(opts, text="Remove English stop words", variable=self.v_stop).grid(row=1, column=5, padx=4)
        r = tk.Frame(tc.body, bg=S.WHITE); r.pack(fill="x", pady=4)
        self.train_btn = primary_button(r, "Retrain model", self.retrain)
        self.train_btn.pack(side="left")
        secondary_button(r, "Download dataset (needs kagglehub)", self.download).pack(side="left", padx=6)
        secondary_button(r, "Open dataset folder", lambda: open_folder(config.DATASET_DIR)).pack(side="left")
        self.progress = ttk.Progressbar(tc.body, maximum=1.0)
        self.progress.pack(fill="x", pady=4)
        self.log = ScrollText(tc.body, height=7, font=S.F_MONO, readonly=True)
        self.log.pack(fill="both", expand=True)
        tk.Label(self.content, text=f"{config.APP_NAME} v{config.APP_VERSION}  |  Python/Tkinter  |  all data stays on this computer",
                 bg=S.BG, fg=S.MUTED, font=S.F_SMALL).grid(row=2, column=0, columnspan=2, sticky="w")

    def on_show(self) -> None:
        sv = self.services
        m = sv.metrics
        pred = sv.predictor
        if pred:
            names = pred.available_models() or [pred.best_model_name]
            self.sel_box.config(values=names)
            self.sel.set(pred.model_name)
            self.model_info.config(text=f"Active model: {pred.model_name}\nBest model from last training: {pred.best_model_name}"
                                        f"\nConfidence shown: {'yes' if pred.supports_proba else 'no (model has no probabilities)'}"
                                        f"\nModel folder: {config.MODELS_DIR}")
        else:
            self.model_info.config(text=sv.model_error)
        self.store_text.set(bool(sv.settings.get("store_full_text")))
        self.explain_on.set(bool(sv.settings.get("show_explanations")))
        self.excerpt.set(str(sv.settings.get("excerpt_length") or 0))
        n = sv.db.count() if sv.db else 0
        self.db_info.config(text=f"Database: {config.DB_PATH}  |  {n:,} records" if sv.db else sv.db_error)
        data = sv.dataset()
        raw = available_dataset()
        self.ds_info.config(text=(f"Raw files detected: {raw.upper() if raw else 'none'}   |   Prepared dataset: "
                                  f"{'%d articles' % data[2]['total'] if data else 'not prepared'}   |   Folder: {config.DATASET_DIR}"
                                  + ("" if raw else "\nPlace Fake.csv + True.csv (ISOT) or WELFake_Dataset.csv in the dataset folder.")))

    def apply_model(self) -> None:
        self.services.settings.set("selected_model", self.sel.get())
        self.services.settings.save()
        if self.services.load_model():
            self.info(f"Now using: {self.services.predictor.model_name}")
        self.on_show()

    def save_privacy(self) -> None:
        try:
            n = int(self.excerpt.get() or 0)
            if n < 0:
                raise ValueError
        except ValueError:
            self.warn("Character limit must be a whole number (0 or more).")
            return
        s = self.services.settings
        s.set("store_full_text", self.store_text.get()); s.set("excerpt_length", n)
        s.set("show_explanations", self.explain_on.get())
        self.info("Settings saved." if s.save() else "Settings could not be written to disk.")

    def export_history(self) -> None:
        if not self.require_db():
            return
        path = ask_save_path("Export history", "prediction_history.csv", ".csv")
        if path:
            try:
                self.info(f"{self.services.db.export_csv(path):,} records exported.")
            except (DatabaseError, OSError) as exc:
                self.error(str(exc))

    def clear_history(self) -> None:
        if self.require_db() and self.confirm("Delete ALL prediction history? This cannot be undone."):
            try:
                self.services.db.clear(); self.on_show()
            except DatabaseError as exc:
                self.error(str(exc))

    def download(self) -> None:
        try:
            self.info(try_download("ISOT"), "Dataset")
            self.on_show()
        except DatasetError as exc:
            self.error(str(exc), "Dataset not downloaded")

    def _train_cfg(self) -> TrainConfig:
        try:
            feats = int(self.v_feat.get()); cv = int(self.v_cv.get()); test = float(self.v_test.get())
            cap = int(self.v_cap.get()) if self.v_cap.get().strip() else None
        except ValueError:
            raise ValueError("Training options must be numbers.")
        if feats < 100 or not 0.05 <= test <= 0.5 or cv < 0 or cv == 1 or (cap is not None and cap < 200):
            raise ValueError("Check the options: features >= 100, test size 0.05-0.5, CV folds 0 or >= 2, row limit >= 200.")
        fc = FeatureConfig(max_features=feats, use_char_ngrams=self.v_char.get(),
                           stop_words="english" if self.v_stop.get() else None)
        return TrainConfig(test_size=test, cv_folds=cv, max_samples=cap, features=fc)

    def retrain(self) -> None:
        if self._training:
            return
        if available_dataset() is None:
            self.error("Dataset not found.\n\nPlace Fake.csv + True.csv (ISOT) or WELFake_Dataset.csv in:\n"
                       f"{config.DATASET_DIR}\n\nSee README for download links.", "Dataset missing")
            return
        try:
            cfg = self._train_cfg()
        except ValueError as exc:
            self.warn(str(exc))
            return
        if not self.confirm("Retraining replaces the saved model and can take several minutes. Continue?"):
            return
        self._training = True
        self.train_btn.config(state="disabled")
        self.log.set("")

        def on_progress(msg, frac):
            self.log.append(msg + "\n"); self.progress.config(value=frac)

        def done(metrics):
            self._training = False; self.train_btn.config(state="normal"); self.progress.config(value=1)
            self.services.invalidate_dataset(); self.services.load_model(); self.on_show()
            self.info(f"Training complete. Best model: {metrics['best_model']}", "Training")

        def failed(exc):
            self._training = False; self.train_btn.config(state="normal")
            self.log.append(f"FAILED: {exc}\n")
            self.error(str(exc), "Training failed")

        run_async(self, lambda p: run_full_training(cfg, lambda m, f: p(m, f)), done, failed, on_progress)

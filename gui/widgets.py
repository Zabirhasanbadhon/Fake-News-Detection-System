"""Reusable Tkinter widgets and helpers."""
from __future__ import annotations

import logging
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Callable

from gui import styles as S
from src import config

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------------- buttons
def _button(parent, text, command, bg, fg, active, **kw) -> tk.Button:
    return tk.Button(parent, text=text, command=command, bg=bg, fg=fg, activebackground=active,
                     activeforeground=fg, relief="flat", bd=0, padx=14, pady=7, cursor="hand2",
                     font=S.F_BOLD, disabledforeground="#B8C2D6", **kw)


def primary_button(parent, text, command, **kw):
    return _button(parent, text, command, S.BLUE, S.WHITE, S.BLUE_DARK, **kw)


def secondary_button(parent, text, command, **kw):
    return _button(parent, text, command, "#E3E9F4", S.NAVY, "#D3DCEC", **kw)


def danger_button(parent, text, command, **kw):
    return _button(parent, text, command, S.RED, S.WHITE, "#B53636", **kw)


# ----------------------------------------------------------------------------- cards
class Card(tk.Frame):
    """White rounded-looking panel with an optional title."""

    def __init__(self, parent, title: str | None = None, **kw):
        super().__init__(parent, bg=S.WHITE, highlightbackground=S.BORDER, highlightthickness=1, **kw)
        if title:
            tk.Label(self, text=title, bg=S.WHITE, fg=S.NAVY, font=S.F_H2, anchor="w").pack(
                fill="x", padx=14, pady=(12, 4))
        self.body = tk.Frame(self, bg=S.WHITE)
        self.body.pack(fill="both", expand=True, padx=14, pady=(4, 12))


class StatCard(tk.Frame):
    def __init__(self, parent, title: str, color: str = S.NAVY):
        super().__init__(parent, bg=S.WHITE, highlightbackground=S.BORDER, highlightthickness=1)
        tk.Frame(self, bg=color, width=5).pack(side="left", fill="y")
        inner = tk.Frame(self, bg=S.WHITE)
        inner.pack(side="left", fill="both", expand=True, padx=12, pady=10)
        tk.Label(inner, text=title, bg=S.WHITE, fg=S.MUTED, font=S.F_SMALL, anchor="w").pack(fill="x")
        self.value = tk.Label(inner, text="-", bg=S.WHITE, fg=color, font=(S.FONT, 18, "bold"), anchor="w")
        self.value.pack(fill="x")
        self.sub = tk.Label(inner, text="", bg=S.WHITE, fg=S.MUTED, font=S.F_SMALL, anchor="w")
        self.sub.pack(fill="x")

    def set(self, value: str, sub: str = "") -> None:
        self.value.config(text=value)
        self.sub.config(text=sub)


def info_label(parent, text="", bg=S.WHITE, fg=S.TEXT, wrap=480, font=S.F_BASE, **kw) -> tk.Label:
    return tk.Label(parent, text=text, bg=bg, fg=fg, font=font, wraplength=wrap, justify="left", anchor="w", **kw)


# ----------------------------------------------------------------------------- tables / text
class DataTable(tk.Frame):
    """Treeview with scrollbars. ``columns`` = [(key, heading, width, anchor), ...]."""

    def __init__(self, parent, columns, height=10, selectmode="extended"):
        super().__init__(parent, bg=S.WHITE)
        self.tree = ttk.Treeview(self, show="headings", height=height, selectmode=selectmode)
        ys = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        xs = ttk.Scrollbar(self, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        ys.grid(row=0, column=1, sticky="ns")
        xs.grid(row=1, column=0, sticky="ew")
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)
        self.tree.tag_configure("fake", background=S.RED_BG)
        self.tree.tag_configure("real", background=S.WHITE)
        self.tree.tag_configure("best", background=S.GREEN_BG)
        self.set_columns(columns)

    def set_columns(self, columns) -> None:
        self.tree["columns"] = [c[0] for c in columns]
        for key, heading, width, anchor in columns:
            self.tree.heading(key, text=heading)
            self.tree.column(key, width=width, anchor=anchor, stretch=True, minwidth=40)

    def clear(self) -> None:
        self.tree.delete(*self.tree.get_children())

    def add(self, values, iid=None, tags=()) -> None:
        kw = {"iid": str(iid)} if iid is not None else {}
        self.tree.insert("", "end", values=values, tags=tags, **kw)

    def selected_ids(self) -> list[str]:
        return list(self.tree.selection())

    def bind_double(self, callback) -> None:
        self.tree.bind("<Double-1>", lambda e: callback())

    def bind_select(self, callback) -> None:
        self.tree.bind("<<TreeviewSelect>>", lambda e: callback())


class ScrollText(tk.Frame):
    def __init__(self, parent, height=8, wrap="word", font=S.F_BASE, readonly=False):
        super().__init__(parent, bg=S.WHITE, highlightbackground=S.BORDER, highlightthickness=1)
        self.text = tk.Text(self, height=height, wrap=wrap, font=font, relief="flat", bd=0, padx=8, pady=6,
                            bg=S.WHITE, fg=S.TEXT, undo=True)
        sb = ttk.Scrollbar(self, orient="vertical", command=self.text.yview)
        self.text.configure(yscrollcommand=sb.set)
        self.text.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.readonly = readonly
        if readonly:
            self.text.config(state="disabled")

    def get(self) -> str:
        return self.text.get("1.0", "end-1c")

    def set(self, content: str) -> None:
        self.text.config(state="normal")
        self.text.delete("1.0", "end")
        self.text.insert("1.0", content)
        if self.readonly:
            self.text.config(state="disabled")

    def append(self, content: str) -> None:
        self.text.config(state="normal")
        self.text.insert("end", content)
        self.text.see("end")
        if self.readonly:
            self.text.config(state="disabled")


class FigureFrame(tk.Frame):
    """Embeds a Matplotlib Figure."""

    def __init__(self, parent):
        super().__init__(parent, bg=S.WHITE)
        self.canvas = None
        self.figure = None

    def show(self, fig) -> None:
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        if self.canvas is not None:
            self.canvas.get_tk_widget().destroy()
        self.figure = fig
        self.canvas = FigureCanvasTkAgg(fig, master=self)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def save(self, path) -> None:
        if self.figure is None:
            raise RuntimeError("Nothing to save.")
        self.figure.savefig(path, dpi=150, bbox_inches="tight")


class FactCheckPanel(tk.Frame):
    """Links to independent fact-checkers; a site opens only when the user clicks."""

    def __init__(self, parent, bg=S.WHITE):
        super().__init__(parent, bg=bg)
        tk.Label(self, text="Independent fact-checking resources (opens in your browser)", bg=bg, fg=S.MUTED,
                 font=S.F_SMALL, anchor="w").pack(fill="x", pady=(0, 4))
        row = tk.Frame(self, bg=bg)
        row.pack(fill="x")
        for i, (name, url) in enumerate(config.FACT_CHECK_LINKS):
            b = tk.Button(row, text=name, command=lambda u=url: open_url(u), bg="#E3E9F4", fg=S.BLUE_DARK,
                          relief="flat", bd=0, padx=10, pady=4, cursor="hand2", font=S.F_SMALL)
            b.grid(row=i // 3, column=i % 3, padx=3, pady=3, sticky="ew")
            row.grid_columnconfigure(i % 3, weight=1)


# ----------------------------------------------------------------------------- helpers
def open_url(url: str) -> None:
    if not url.startswith("https://"):
        return
    try:
        webbrowser.open(url)
    except Exception as exc:  # pragma: no cover
        messagebox.showerror("Cannot open link", str(exc))


def open_folder(path: Path) -> None:
    try:
        path.mkdir(parents=True, exist_ok=True)
        if sys.platform.startswith("win"):
            os.startfile(str(path))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])
    except Exception as exc:
        messagebox.showerror("Cannot open folder", str(exc))


def ask_save_path(title: str, default_name: str, ext: str, initialdir: Path = config.REPORTS_DIR) -> Path | None:
    initialdir.mkdir(parents=True, exist_ok=True)
    kind = {".pdf": "PDF files", ".csv": "CSV files", ".png": "PNG images"}.get(ext, "Files")
    chosen = filedialog.asksaveasfilename(title=title, initialdir=str(initialdir), initialfile=default_name,
                                          defaultextension=ext, filetypes=[(kind, f"*{ext}")])
    return Path(chosen) if chosen else None


def run_async(widget: tk.Misc, func: Callable, on_done: Callable, on_error: Callable | None = None,
              on_progress: Callable | None = None) -> None:
    """Run ``func(progress_cb)`` in a worker thread; callbacks run on the Tk thread."""
    q: queue.Queue = queue.Queue()

    def worker():
        try:
            q.put(("done", func(lambda *a: q.put(("progress", a)))))
        except Exception as exc:  # noqa: BLE001 - surfaced to the user
            logger.exception("Background task failed")
            q.put(("error", exc))

    def poll():
        if not widget.winfo_exists():
            return
        try:
            while True:
                kind, payload = q.get_nowait()
                if kind == "progress":
                    if on_progress:
                        on_progress(*payload)
                elif kind == "done":
                    on_done(payload)
                    return
                else:
                    (on_error or (lambda e: messagebox.showerror("Error", str(e))))(payload)
                    return
        except queue.Empty:
            pass
        widget.after(80, poll)

    threading.Thread(target=worker, daemon=True).start()
    widget.after(80, poll)


class BasePage(tk.Frame):
    """Base class for every sidebar page."""
    title = ""
    subtitle = ""

    def __init__(self, parent, app):
        super().__init__(parent, bg=S.BG)
        self.app = app
        self.services = app.services
        header = tk.Frame(self, bg=S.BG)
        header.pack(fill="x", padx=24, pady=(18, 8))
        tk.Label(header, text=self.title, bg=S.BG, fg=S.NAVY, font=S.F_H1, anchor="w").pack(fill="x")
        if self.subtitle:
            tk.Label(header, text=self.subtitle, bg=S.BG, fg=S.MUTED, font=S.F_BASE, anchor="w").pack(fill="x")
        self.content = tk.Frame(self, bg=S.BG)
        self.content.pack(fill="both", expand=True, padx=24, pady=(0, 16))
        self.build()

    def build(self) -> None:  # override
        pass

    def on_show(self) -> None:  # override: refresh data when page becomes visible
        pass

    # convenience dialogs
    def error(self, msg: str, title: str = "Error") -> None:
        messagebox.showerror(title, msg, parent=self)

    def info(self, msg: str, title: str = "Done") -> None:
        messagebox.showinfo(title, msg, parent=self)

    def warn(self, msg: str, title: str = "Please check") -> None:
        messagebox.showwarning(title, msg, parent=self)

    def confirm(self, msg: str, title: str = "Please confirm") -> bool:
        return messagebox.askyesno(title, msg, parent=self, icon="warning")

    def require_model(self) -> bool:
        if self.services.predictor is None:
            self.warn(self.services.model_error or "No trained model is available. Open Settings and train a model.",
                      "No trained model")
            return False
        return True

    def require_db(self) -> bool:
        if self.services.db is None:
            self.error(self.services.db_error or "The database is unavailable.", "Database error")
            return False
        return True


def pct(value) -> str:
    return "n/a" if value is None else f"{value:.1%}"

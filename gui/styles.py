"""Colours, fonts and ttk styling for the news/media-inspired theme."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

NAVY = "#0B1F3A"
NAVY_LIGHT = "#16335C"
BLUE = "#2E6FDB"
BLUE_DARK = "#2358B0"
BG = "#F1F4F9"
WHITE = "#FFFFFF"
TEXT = "#1B2638"
MUTED = "#6B778C"
BORDER = "#D9E0EC"
GREEN = "#1E9E5A"
GREEN_BG = "#E6F6EC"
RED = "#D64545"
RED_BG = "#FDECEC"
ORANGE = "#E08A1E"

FONT = "Segoe UI"
F_BASE = (FONT, 10)
F_SMALL = (FONT, 9)
F_BOLD = (FONT, 10, "bold")
F_H1 = (FONT, 20, "bold")
F_H2 = (FONT, 13, "bold")
F_BIG = (FONT, 22, "bold")
F_MONO = ("Consolas", 10)


def apply_theme(root: tk.Misc) -> None:
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass
    root.configure(bg=BG)
    style.configure(".", font=F_BASE, background=BG, foreground=TEXT)
    style.configure("TFrame", background=BG)
    style.configure("Card.TFrame", background=WHITE)
    style.configure("TLabel", background=BG, foreground=TEXT)
    style.configure("Card.TLabel", background=WHITE)
    style.configure("Muted.TLabel", background=BG, foreground=MUTED, font=F_SMALL)
    style.configure("TCheckbutton", background=WHITE)
    style.configure("TRadiobutton", background=WHITE)
    style.configure("TEntry", fieldbackground=WHITE, padding=4)
    style.configure("TCombobox", fieldbackground=WHITE, padding=4)
    style.configure("Treeview", rowheight=26, background=WHITE, fieldbackground=WHITE, bordercolor=BORDER,
                    font=F_BASE)
    style.configure("Treeview.Heading", background=NAVY, foreground=WHITE, font=F_BOLD, relief="flat",
                    padding=(6, 6))
    style.map("Treeview.Heading", background=[("active", NAVY_LIGHT)])
    style.map("Treeview", background=[("selected", BLUE)], foreground=[("selected", WHITE)])
    style.configure("Horizontal.TProgressbar", troughcolor=BORDER, background=BLUE, thickness=10)
    style.configure("TNotebook", background=BG)
    style.configure("TNotebook.Tab", padding=(14, 6), font=F_BASE)

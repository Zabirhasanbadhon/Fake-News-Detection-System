"""Matplotlib chart builders. All functions return ``matplotlib.figure.Figure``
objects built from real dataset / prediction-history / metrics values."""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src import config

NAVY, BLUE, GREEN, RED, GREY = "#0B1F3A", "#2E6FDB", "#1E9E5A", "#D64545", "#8A94A6"
CHART_NAMES = [
    "Fake vs Real Dataset Distribution", "Prediction History Distribution", "News Subject Distribution",
    "Model Accuracy Comparison", "Model Precision Comparison", "Model Recall Comparison",
    "Model F1-score Comparison", "Confusion Matrix", "ROC Curve", "Prediction Trends Over Time",
]


def _fig(figsize=(7, 4.2)) -> tuple[Figure, object]:
    fig = Figure(figsize=figsize, dpi=100, facecolor="white")
    return fig, fig.add_subplot(111)


def _empty(message: str, title: str) -> Figure:
    fig, ax = _fig()
    ax.set_title(title, color=NAVY, fontweight="bold")
    ax.text(0.5, 0.5, message, ha="center", va="center", wrap=True, color=GREY, fontsize=11)
    ax.set_axis_off()
    return fig


def _bar_labels(ax, bars, fmt="{:.0f}"):
    for b in bars:
        ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    ha="center", va="bottom", fontsize=9, xytext=(0, 2), textcoords="offset points")


def class_distribution(fake: int, real: int, title: str, ylabel: str = "Articles") -> Figure:
    if fake + real == 0:
        return _empty("No data available yet.", title)
    fig, ax = _fig()
    bars = ax.bar(["Real", "Fake"], [real, fake], color=[GREEN, RED], width=0.55)
    _bar_labels(ax, bars)
    ax.set_title(title, color=NAVY, fontweight="bold"); ax.set_ylabel(ylabel); ax.set_xlabel("Class")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def dataset_distribution(stats: dict) -> Figure:
    return class_distribution(stats["fake"], stats["real"], "Fake vs Real Dataset Distribution",
                              "Training articles")


def prediction_distribution(stats: dict) -> Figure:
    if not stats["total"]:
        return _empty("No predictions yet. Analyse some articles first.", "Prediction History Distribution")
    return class_distribution(stats["fake"], stats["real"],
                              "Prediction History Distribution (model predictions, not verified labels)",
                              "Predictions")


def subject_distribution(stats: dict) -> Figure:
    title = "News Subject Distribution"
    sub = stats.get("subjects")
    if sub is None or sub.empty:
        return _empty("The dataset has no 'subject' column.", title)
    sub = sub.rename(columns={config.LABEL_FAKE: "Fake", config.LABEL_REAL: "Real"})
    for col in ("Real", "Fake"):
        if col not in sub:
            sub[col] = 0
    sub = sub.assign(total=sub["Real"] + sub["Fake"]).sort_values("total", ascending=True)
    fig, ax = _fig((7.5, 4.6))
    y = np.arange(len(sub))
    ax.barh(y, sub["Real"], color=GREEN, label="Real")
    ax.barh(y, sub["Fake"], left=sub["Real"], color=RED, label="Fake")
    ax.set_yticks(y, [str(s) for s in sub.index]); ax.set_xlabel("Articles"); ax.set_ylabel("Subject")
    ax.set_title(title, color=NAVY, fontweight="bold"); ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


_METRIC_TITLES = {"accuracy": "Model Accuracy Comparison", "precision": "Model Precision Comparison",
                  "recall": "Model Recall Comparison", "f1": "Model F1-score Comparison"}


def metric_comparison(metrics: dict | None, metric: str) -> Figure:
    title = _METRIC_TITLES[metric]
    if not metrics or not metrics.get("models"):
        return _empty("No trained models yet. Train models in Settings.", title)
    names = list(metrics["models"])
    vals = [metrics["models"][n][metric] for n in names]
    order = np.argsort(vals)
    fig, ax = _fig((7.5, 4.6))
    colors = [BLUE if names[i] != metrics.get("best_model") else GREEN for i in order]
    bars = ax.barh([names[i] for i in order], [vals[i] for i in order], color=colors)
    for b, v in zip(bars, [vals[i] for i in order]):
        ax.text(v + 0.002, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=9)
    lo = max(0.0, min(vals) - 0.05)
    ax.set_xlim(lo, min(1.02, max(vals) + 0.03))
    label = metric.upper() if metric == "f1" else metric.capitalize()
    ax.set_xlabel(f"{label} (macro average, test split)"); ax.set_ylabel("Model")
    ax.set_title(f"{title}  (green = selected best)", color=NAVY, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def confusion_matrix_fig(metrics: dict | None, model: str | None = None) -> Figure:
    title = "Confusion Matrix"
    if not metrics or not metrics.get("models"):
        return _empty("No trained models yet.", title)
    model = model if model in metrics["models"] else metrics["best_model"]
    cm = np.array(metrics["models"][model]["confusion_matrix"])
    fig, ax = _fig((5.2, 4.4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center",
                color="white" if v > cm.max() / 2 else NAVY, fontsize=13, fontweight="bold")
    ax.set_xticks([0, 1], ["Real", "Fake"]); ax.set_yticks([0, 1], ["Real", "Fake"])
    ax.set_xlabel("Predicted label"); ax.set_ylabel("Dataset label")
    ax.set_title(f"{title} - {model}", color=NAVY, fontweight="bold")
    fig.tight_layout()
    return fig


def roc_curve_fig(metrics: dict | None, model: str | None = None, all_models: bool = False) -> Figure:
    title = "ROC Curve"
    if not metrics or not metrics.get("models"):
        return _empty("No trained models yet.", title)
    fig, ax = _fig((6.2, 4.6))
    models = metrics["models"]
    chosen = list(models) if all_models else [model if model in models else metrics["best_model"]]
    drawn = False
    for name in chosen:
        m = models[name]
        if m.get("roc_curve"):
            ax.plot(m["roc_curve"]["fpr"], m["roc_curve"]["tpr"], lw=2 if not all_models else 1.4,
                    label=f"{name} (AUC {m['roc_auc']:.4f})")
            drawn = True
    if not drawn:
        return _empty("ROC curve is not available for this model.", title)
    ax.plot([0, 1], [0, 1], "--", color=GREY, label="Chance")
    ax.set_xlabel("False positive rate (real flagged as fake)"); ax.set_ylabel("True positive rate")
    ax.set_title(title, color=NAVY, fontweight="bold"); ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def prediction_trends(daily: pd.DataFrame) -> Figure:
    title = "Prediction Trends Over Time"
    if daily is None or daily.empty:
        return _empty("No prediction history yet.", title)
    pivot = daily.pivot_table(index="day", columns="category", values="n", aggfunc="sum", fill_value=0)
    pivot.index = pd.to_datetime(pivot.index)
    fig, ax = _fig((7.5, 4.2))
    for cat, color in ((config.TEXT_REAL, GREEN), (config.TEXT_FAKE, RED)):
        if cat in pivot:
            ax.plot(pivot.index, pivot[cat], marker="o", color=color, label=cat)
    ax.set_xlabel("Date"); ax.set_ylabel("Predictions per day")
    ax.set_title(title, color=NAVY, fontweight="bold"); ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def build_chart(name: str, dataset_stats: dict | None, history_stats: dict, daily: pd.DataFrame,
                metrics: dict | None, model: str | None = None) -> Figure:
    """Dispatch by chart name (see CHART_NAMES)."""
    if name == CHART_NAMES[0]:
        return dataset_distribution(dataset_stats) if dataset_stats else _empty("Dataset not loaded.", name)
    if name == CHART_NAMES[1]:
        return prediction_distribution(history_stats)
    if name == CHART_NAMES[2]:
        return subject_distribution(dataset_stats) if dataset_stats else _empty("Dataset not loaded.", name)
    for key, idx in (("accuracy", 3), ("precision", 4), ("recall", 5), ("f1", 6)):
        if name == CHART_NAMES[idx]:
            return metric_comparison(metrics, key)
    if name == CHART_NAMES[7]:
        return confusion_matrix_fig(metrics, model)
    if name == CHART_NAMES[8]:
        return roc_curve_fig(metrics, model)
    if name == CHART_NAMES[9]:
        return prediction_trends(daily)
    return _empty("Unknown chart.", name)

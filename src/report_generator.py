"""CSV and PDF report generation (ReportLab)."""
from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src import config

logger = logging.getLogger(__name__)
NAVY = colors.HexColor("#0B1F3A")
BLUE = colors.HexColor("#2E6FDB")
LIMITATIONS = [
    "The model identifies language patterns that resemble examples in its training dataset.",
    "A prediction is not proof that an article is fake or real, and it does not verify facts.",
    "Performance depends on the training dataset and may not generalise to other sources, "
    "topics, languages or time periods.",
    "Model confidence is not the probability that an article is factually true or false.",
]
FACT_CHECK_NOTE = ("Independent fact-checking is necessary. This application has not verified any claim. "
                   "Consult organisations such as " + ", ".join(n for n, _ in config.FACT_CHECK_LINKS) + ".")


class ReportError(RuntimeError):
    pass


def _styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("t", parent=base["Title"], textColor=NAVY, fontSize=20, spaceAfter=4),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], textColor=BLUE, spaceBefore=12, spaceAfter=4),
        "body": ParagraphStyle("b", parent=base["BodyText"], fontSize=9.5, leading=13),
        "small": ParagraphStyle("s", parent=base["BodyText"], fontSize=8, leading=10, textColor=colors.grey),
        "cell": ParagraphStyle("c", parent=base["BodyText"], fontSize=8, leading=10),
    }


def _p(text, style):
    return Paragraph(escape(str(text)).replace("\n", "<br/>"), style)


def _table(rows, col_widths=None, header=True):
    t = Table(rows, colWidths=col_widths, repeatRows=1 if header else 0)
    style = [("GRID", (0, 0), (-1, -1), 0.4, colors.lightgrey), ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("FONTSIZE", (0, 0), (-1, -1), 8), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F6FB")])]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                  ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
    t.setStyle(TableStyle(style))
    return t


def _kv_table(pairs, st):
    rows = [[_p(k, st["cell"]), _p(v, st["cell"])] for k, v in pairs]
    t = Table(rows, colWidths=[4.5 * cm, 12.5 * cm])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.lightgrey),
                           ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EAF0FA")),
                           ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return t


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.grey)
    canvas.drawString(2 * cm, 1.2 * cm, f"{config.APP_NAME} v{config.APP_VERSION} - not a fact-check")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


def _build(path, title: str, story_builder) -> Path:
    path = Path(path)
    st = _styles()
    story = [_p(title, st["title"]),
             _p(f"{config.APP_NAME} - generated {datetime.now():%Y-%m-%d %H:%M:%S}", st["small"]), Spacer(1, 8)]
    story += story_builder(st)
    story += [Paragraph("Important limitations", st["h2"])]
    story += [_p("- " + item, st["body"]) for item in LIMITATIONS]
    story += [Paragraph("Fact-checking disclaimer", st["h2"]), _p(FACT_CHECK_NOTE, st["body"])]
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        SimpleDocTemplate(str(path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                          bottomMargin=2 * cm, title=title, author=config.APP_NAME).build(
            story, onFirstPage=_footer, onLaterPages=_footer)
    except (OSError, Exception) as exc:  # reportlab raises various errors
        logger.exception("PDF export failed")
        raise ReportError(f"Could not create the PDF: {exc}") from exc
    return path


def _conf_text(value) -> str:
    return "Not available for this model" if value is None or pd.isna(value) else f"{float(value):.1%}"


def _performance_summary(metrics: dict | None, st) -> list:
    if not metrics or not metrics.get("models"):
        return [_p("No trained model metrics are available.", st["body"])]
    rows = [["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]]
    for name, m in metrics["models"].items():
        rows.append([name, f"{m['accuracy']:.4f}", f"{m['precision']:.4f}", f"{m['recall']:.4f}",
                     f"{m['f1']:.4f}", "n/a" if m.get("roc_auc") is None else f"{m['roc_auc']:.4f}"])
    return [_p(f"Best model: {metrics['best_model']} (selected by {metrics.get('selection_criterion', 'n/a')}). "
               f"Train/test sizes: {metrics['train_size']:,} / {metrics['test_size']:,}. "
               "Scores are macro averages on a held-out split of the training dataset.", st["body"]),
            Spacer(1, 4), _table(rows, [5 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm])]


# ----------------------------------------------------------------------------- public API
def export_csv(df: pd.DataFrame, path) -> int:
    try:
        df.to_csv(path, index=False, encoding="utf-8-sig")
    except OSError as exc:
        raise ReportError(f"Could not write the CSV file: {exc}") from exc
    return len(df)


def individual_report(path, record: dict, metrics: dict | None = None) -> Path:
    """``record`` keys: headline, text, label_text, confidence, model_name, timestamp, text_length."""
    def build(st):
        text = record.get("text") or record.get("article_text") or ""
        summary = (text[:700] + "...") if len(text) > 700 else (text or "(article text not stored)")
        return [
            Paragraph("Analysis result", st["h2"]),
            _kv_table([("Headline", record.get("headline", "")), ("Analysed text summary", summary),
                       ("Predicted classification", record.get("label_text") or record.get("predicted_category", "")),
                       ("Model confidence", _conf_text(record.get("confidence"))),
                       ("Model", record.get("model_name", "")),
                       ("Prediction time", record.get("timestamp", "")),
                       ("Text length (characters)", record.get("text_length", ""))], st),
            _p(config.CONFIDENCE_NOTE, st["small"]),
            Paragraph("Model performance summary", st["h2"]), *_performance_summary(metrics, st)]
    return _build(path, "News Analysis Report", build)


def batch_report(path, results: pd.DataFrame, metrics: dict | None = None, model_name: str = "",
                 max_rows: int = 200) -> Path:
    def build(st):
        n = len(results)
        fake = int((results["prediction"] == config.TEXT_FAKE).sum())
        story = [Paragraph("Batch summary", st["h2"]),
                 _kv_table([("Articles analysed", f"{n:,}"), ("Potentially fake", f"{fake:,}"),
                            ("Potentially real", f"{n - fake:,}"),
                            ("Potentially fake share", f"{(100 * fake / n) if n else 0:.1f}%"),
                            ("Model", model_name)], st),
                 Paragraph(f"Predictions (first {min(n, max_rows)} of {n:,})", st["h2"])]
        rows = [["#", "Headline", "Prediction", "Confidence"]]
        for i, r in results.head(max_rows).iterrows():
            rows.append([str(i + 1), _p(str(r["title"])[:140], st["cell"]), r["prediction"], _conf_text(r.get("confidence"))])
        story.append(_table(rows, [1.1 * cm, 9.4 * cm, 3.4 * cm, 3.1 * cm]))
        story += [Paragraph("Model performance summary", st["h2"]), *_performance_summary(metrics, st)]
        return story
    return _build(path, "Batch News Analysis Report", build)


def history_report(path, df: pd.DataFrame, metrics: dict | None = None, max_rows: int = 300) -> Path:
    def build(st):
        n = len(df)
        fake = int((df["predicted_category"] == config.TEXT_FAKE).sum()) if n else 0
        rows = [["ID", "Headline", "Prediction", "Conf.", "Model", "Time"]]
        for _, r in df.head(max_rows).iterrows():
            rows.append([str(r["id"]), _p(str(r["headline"])[:110], st["cell"]), _p(r["predicted_category"], st["cell"]),
                         _conf_text(r["confidence"]), _p(r["model_name"], st["cell"]), _p(r["timestamp"], st["cell"])])
        return [Paragraph("History summary", st["h2"]),
                _kv_table([("Records", f"{n:,}"), ("Potentially fake", f"{fake:,}"),
                           ("Potentially real", f"{n - fake:,}")], st),
                Paragraph(f"Records (first {min(n, max_rows)} of {n:,})", st["h2"]),
                _table(rows, [1 * cm, 6.2 * cm, 2.8 * cm, 1.6 * cm, 2.9 * cm, 2.9 * cm]),
                Paragraph("Model performance summary", st["h2"]), *_performance_summary(metrics, st)]
    return _build(path, "Prediction History Report", build)


def model_performance_report(path, metrics: dict | None) -> Path:
    if not metrics or not metrics.get("models"):
        raise ReportError("No trained model metrics are available. Train the models first.")

    def build(st):
        best = metrics["models"][metrics["best_model"]]
        conf = best["confusion_matrix"]
        story = [Paragraph("Model comparison", st["h2"]), *_performance_summary(metrics, st),
                 Paragraph(f"Confusion matrix - {metrics['best_model']}", st["h2"]),
                 _table([["", "Predicted Real", "Predicted Fake"], ["Actual Real", f"{conf[0][0]:,}", f"{conf[0][1]:,}"],
                         ["Actual Fake", f"{conf[1][0]:,}", f"{conf[1][1]:,}"]], [4 * cm, 4 * cm, 4 * cm]),
                 Paragraph("Dataset", st["h2"]),
                 _kv_table([(k, v) for k, v in (metrics.get("dataset") or {}).items() if v is not None] +
                           [("Trained", metrics.get("created", ""))], st)]
        return story
    return _build(path, "Model Performance Report", build)

import unittest
from pathlib import Path

import pandas as pd

from src.batch_analysis import analyze_csv, analyze_text_file, export_results_csv, preview_csv, read_csv_header
from src.prediction import Predictor
from src.report_generator import (ReportError, batch_report, history_report, individual_report,
                                  model_performance_report)
from src.validation import ValidationError
from tests.helpers import temp_dir, train_toy_models


class BatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = temp_dir()
        cls.dir = Path(cls._tmp.name)
        cls.metrics = train_toy_models(cls.dir / "models")
        cls.pred = Predictor(cls.dir / "models", model_name="Logistic Regression")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _csv(self, name, df, **kw):
        p = self.dir / name
        df.to_csv(p, index=False, **kw)
        return p

    def test_csv_analysis_skips_bad_rows_and_keeps_labels_separate(self):
        df = pd.DataFrame({"headline": ["shocking secret exposed today", "committee budget report meeting", "", "hi"],
                           "body": ["", "", "", ""], "truth": ["fake", "real", "fake", "real"]})
        path = self._csv("a.csv", df)
        self.assertEqual(read_csv_header(path), ["headline", "body", "truth"])
        res = analyze_csv(path, {"title": "headline", "text": "body", "label": "truth"}, self.pred, use_article=True)
        self.assertEqual(res.total_rows, 4)
        self.assertEqual(len(res.results), 2)
        self.assertEqual(res.skipped, 2)
        self.assertEqual(res.fake_count + res.real_count, 2)
        self.assertIsNotNone(res.evaluation)
        self.assertEqual(res.results["row_number"].tolist(), [2, 3])

    def test_chunking_gives_same_row_count(self):
        n = 25
        df = pd.DataFrame({"title": [f"shocking secret exposed story {i}" for i in range(n)], "text": ["more words here"] * n})
        res = analyze_csv(self._csv("big.csv", df), {"title": "title", "text": "text", "label": None},
                          self.pred, chunksize=7)
        self.assertEqual(len(res.results), n)
        self.assertEqual(res.results["row_number"].iloc[-1], n + 1)

    def test_invalid_csv_and_columns(self):
        bad = self.dir / "bad.csv"; bad.write_text("")
        with self.assertRaises(ValidationError):
            read_csv_header(bad)
        ok = self._csv("ok.csv", pd.DataFrame({"a": ["x"]}))
        with self.assertRaises(ValidationError):
            analyze_csv(ok, {"title": "missing", "text": None, "label": None}, self.pred)
        notcsv = self.dir / "x.xlsx"; notcsv.write_text("a")
        with self.assertRaises(ValidationError):
            preview_csv(notcsv)

    def test_text_file_and_export(self):
        t = self.dir / "story.txt"
        t.write_text("Shocking secret exposed today\n" + "committee statement officials budget " * 10, encoding="utf-8")
        res = analyze_text_file(t, self.pred)
        self.assertEqual(len(res.results), 1)
        out = self.dir / "o.csv"
        self.assertEqual(export_results_csv(res.results, out), 1)
        self.assertIn("text_excerpt", pd.read_csv(out).columns)

    def test_pdf_reports(self):
        r = self.pred.predict_one("shocking secret exposed today", "", use_article=False)
        p1 = individual_report(self.dir / "i.pdf", {**r.to_dict(), "label_text": r.label_text}, self.metrics)
        df = pd.DataFrame([{"title": "t <b>&", "prediction": r.label_text, "confidence": r.confidence}])
        p2 = batch_report(self.dir / "b.pdf", df, self.metrics, "m")
        hist = pd.DataFrame([{"id": 1, "headline": "h & <x>", "predicted_category": r.label_text, "confidence": None,
                              "model_name": "m", "timestamp": "2024-01-01 00:00:00"}])
        p3 = history_report(self.dir / "h.pdf", hist, self.metrics)
        p4 = model_performance_report(self.dir / "m.pdf", self.metrics)
        for p in (p1, p2, p3, p4):
            self.assertTrue(Path(p).read_bytes().startswith(b"%PDF"))
        with self.assertRaises(ReportError):
            model_performance_report(self.dir / "n.pdf", None)

    def test_charts_build(self):
        from src import analytics
        stats = {"fake": 3, "real": 4, "total": 7, "subjects": None}
        for name in analytics.CHART_NAMES:
            fig = analytics.build_chart(name, stats, {"total": 0, "fake": 0, "real": 0}, pd.DataFrame(), self.metrics)
            self.assertIsNotNone(fig)


if __name__ == "__main__":
    unittest.main()

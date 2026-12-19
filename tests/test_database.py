import unittest
from pathlib import Path

from src.database import PredictionDB
from tests.helpers import temp_dir


class DatabaseTests(unittest.TestCase):
    def setUp(self):
        self._tmp = temp_dir()
        self.db = PredictionDB(Path(self._tmp.name) / "t.db")

    def tearDown(self):
        self._tmp.cleanup()

    def _add(self, headline="H", cat="Potentially Fake", conf=0.9, ts="2024-05-01 10:00:00", **kw):
        return self.db.add_prediction(headline, "full text", cat, conf, "Model X", ts, "manual", **kw)

    def test_add_get_delete_clear(self):
        pid = self._add()
        self.assertEqual(self.db.get(pid)["headline"], "H")
        self.assertEqual(self.db.count(), 1)
        self.assertEqual(self.db.delete([pid]), 1)
        self._add(); self._add()
        self.db.clear()
        self.assertEqual(self.db.count(), 0)

    def test_privacy_setting_drops_text(self):
        pid = self._add(store_full_text=False)
        self.assertIsNone(self.db.get(pid)["article_text"])

    def test_excerpt_length(self):
        pid = self._add(excerpt_length=4)
        self.assertEqual(self.db.get(pid)["article_text"], "full")

    def test_search_filters_and_sql_injection_safe(self):
        self._add("Alpha news", "Potentially Fake", ts="2024-05-01 10:00:00")
        self._add("Beta news", "Potentially Real", None, ts="2024-06-01 10:00:00")
        self.assertEqual(len(self.db.search(query="alpha")), 1)
        self.assertEqual(len(self.db.search(category="Potentially Real")), 1)
        self.assertEqual(len(self.db.search(date_from="2024-05-15")), 1)
        self.assertEqual(len(self.db.search(date_to="2024-05-15")), 1)
        self.assertEqual(self.db.search(query="'; DROP TABLE predictions; --"), [])
        self.assertEqual(self.db.count(), 2)
        self.assertEqual(len(self.db.search(query="%")), 0)           # wildcard is escaped
        with self.assertRaises(ValueError):
            self.db.search(date_from="01/05/2024")

    def test_sorting_whitelist(self):
        self._add("b", ts="2024-01-01 00:00:00"); self._add("a", ts="2024-01-02 00:00:00")
        asc = self.db.search(sort_by="headline", descending=False)
        self.assertEqual([r["headline"] for r in asc], ["a", "b"])
        self.db.search(sort_by="evil; DROP TABLE x")  # unknown column falls back safely

    def test_stats_and_export(self):
        self._add(cat="Potentially Fake"); self._add(cat="Potentially Real"); self._add(cat="Potentially Real")
        s = self.db.stats()
        self.assertEqual((s["total"], s["fake"], s["real"]), (3, 1, 2))
        out = Path(self._tmp.name) / "e.csv"
        self.assertEqual(self.db.export_csv(out), 3)
        self.assertTrue(out.exists())
        self.assertFalse(self.db.daily_counts().empty)


if __name__ == "__main__":
    unittest.main()

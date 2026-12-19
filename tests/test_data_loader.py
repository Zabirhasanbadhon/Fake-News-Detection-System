import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from src import config, data_loader
from src.data_loader import DatasetError, clean_dataset, validate_label_mapping
from tests.helpers import temp_dir


def _raw(rows):
    df = pd.DataFrame(rows, columns=["title", "text", "subject", "date", "label"])
    df["source_file"] = "x"
    return df


class DataLoaderTests(unittest.TestCase):
    def test_clean_removes_empty_duplicates_and_conflicts(self):
        body = "a long enough body text for the article number {}"
        rows = [
            ("Title T1", body.format(1), "s", "2020-01-01", 1),
            ("Title T1", body.format(1), "s", "2020-01-01", 1),            # exact duplicate
            ("Title T2", "", "s", "2020-01-01", 0),                          # empty text
            ("Title T3", body.format(3), "s", "2020-01-01", 0),
            ("Title T3", body.format(3), "s", "2020-01-01", 1),            # conflicting labels
            ("Title T4", body.format(4), "s", "not a date", 0),
            (None, body.format(5), "s", "2020-01-01", 0),             # missing title
        ]
        df, rep = clean_dataset(_raw(rows))
        self.assertEqual(rep["empty_removed"], 2)
        self.assertEqual(rep["conflicting_removed"], 2)
        self.assertEqual(rep["exact_duplicates_removed"], 1)
        self.assertEqual(rep["final_rows"], len(df))
        self.assertEqual(set(df["label"]), {0, 1})

    def test_single_class_rejected(self):
        with self.assertRaises(DatasetError):
            clean_dataset(_raw([("Title T1", "a long enough body text here", "s", "2020-01-01", 1)]))

    def test_label_check_detects_inversion(self):
        rows = [("t", "WASHINGTON (Reuters) - news body here", "s", "d", 1)] * 20 + \
               [("t", "plain body text without agency", "s", "d", 0)] * 20
        with self.assertRaises(DatasetError):
            validate_label_mapping(_raw(rows))
        ok_rows = [("t", "WASHINGTON (Reuters) - news body here", "s", "d", 0)] * 20 + \
                  [("t", "plain body text without agency", "s", "d", 1)] * 20
        self.assertIn("passed", validate_label_mapping(_raw(ok_rows)))

    def test_isot_loading_assigns_labels(self):
        with temp_dir() as d:
            d = Path(d)
            fake_p, true_p = d / "Fake.csv", d / "True.csv"
            pd.DataFrame({"title": ["f"], "text": ["fake body"], "subject": ["news"], "date": ["May 1, 2017"]}).to_csv(fake_p, index=False)
            pd.DataFrame({"title": ["r"], "text": ["real body"], "subject": ["worldnews"], "date": ["May 2, 2017"]}).to_csv(true_p, index=False)
            with mock.patch.object(config, "FAKE_CSV", fake_p), mock.patch.object(config, "TRUE_CSV", true_p):
                df = data_loader.load_isot()
        self.assertEqual(df.loc[df["title"] == "f", "label"].iloc[0], config.LABEL_FAKE)
        self.assertEqual(df.loc[df["title"] == "r", "label"].iloc[0], config.LABEL_REAL)

    def test_missing_columns_and_missing_dataset(self):
        with temp_dir() as d:
            d = Path(d)
            bad = d / "Fake.csv"; pd.DataFrame({"foo": [1]}).to_csv(bad, index=False)
            ok = d / "True.csv"; pd.DataFrame({"title": ["a"], "text": ["b"]}).to_csv(ok, index=False)
            with mock.patch.object(config, "FAKE_CSV", bad), mock.patch.object(config, "TRUE_CSV", ok):
                with self.assertRaises(DatasetError):
                    data_loader.load_isot()
            with mock.patch.object(config, "FAKE_CSV", d / "nope1.csv"), \
                 mock.patch.object(config, "TRUE_CSV", d / "nope2.csv"), \
                 mock.patch.object(config, "WELFAKE_CSV", d / "nope3.csv"):
                self.assertIsNone(data_loader.available_dataset())
                with self.assertRaises(DatasetError):
                    data_loader.build_dataset()


if __name__ == "__main__":
    unittest.main()

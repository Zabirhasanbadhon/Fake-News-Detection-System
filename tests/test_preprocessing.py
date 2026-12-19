import unittest

import numpy as np

from src.text_preprocessing import TextCleaner, clean_text, combine_title_text, normalized_key


class PreprocessingTests(unittest.TestCase):
    def test_lowercase_html_url_whitespace(self):
        out = clean_text("<p>Hello   WORLD</p> see https://example.com/x  now")
        self.assertEqual(out, "hello world see now")

    def test_keeps_exclamation_and_question_marks(self):
        self.assertIn("!", clean_text("Unbelievable!"))
        self.assertIn("?", clean_text("Really?"))

    def test_missing_values(self):
        self.assertEqual(clean_text(None), "")
        self.assertEqual(clean_text(float("nan")), "")
        self.assertEqual(clean_text(np.nan), "")

    def test_dateline_removed_by_default_only(self):
        raw = "WASHINGTON (Reuters) - The senate met."
        self.assertNotIn("reuters", clean_text(raw))
        self.assertIn("reuters", clean_text(raw, strip_source_markers=False))

    def test_unicode_quotes_normalised(self):
        self.assertEqual(clean_text("\u201cquoted\u201d \u2019s"), '"quoted" \'s')

    def test_combine(self):
        self.assertEqual(combine_title_text("Head", "Body"), "Head. Body")
        self.assertEqual(combine_title_text("Head", "Body", use_article=False), "Head")
        self.assertEqual(combine_title_text(None, "Body"), "Body")

    def test_transformer_matches_function(self):
        cleaner = TextCleaner()
        self.assertEqual(cleaner.fit_transform(["A  B", None]), ["a b", ""])

    def test_normalized_key_ignores_punctuation_and_case(self):
        self.assertEqual(normalized_key("Hello, World!"), normalized_key("hello world"))


if __name__ == "__main__":
    unittest.main()

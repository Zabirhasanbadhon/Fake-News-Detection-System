import unittest
from pathlib import Path

from src.validation import (ValidationError, read_text_file, suggest_column_mapping, validate_article,
                            validate_column_mapping)
from tests.helpers import temp_dir


class ValidationTests(unittest.TestCase):
    def test_empty_input_rejected(self):
        with self.assertRaises(ValidationError):
            validate_article("", "", True)
        with self.assertRaises(ValidationError):
            validate_article("  ", "", False)

    def test_short_text_rejected(self):
        with self.assertRaises(ValidationError):
            validate_article("A headline here", "too short", True)
        with self.assertRaises(ValidationError):
            validate_article("Hi", "", False)

    def test_valid_inputs(self):
        self.assertEqual(validate_article("Some headline here", "", False)[0], "Some headline here")
        body = " ".join(["word"] * 30)
        self.assertEqual(validate_article("", body, True)[1], body)

    def test_text_file_rules(self):
        with temp_dir() as d:
            d = Path(d)
            good = d / "a.txt"; good.write_text("hello world", encoding="utf-8")
            self.assertEqual(read_text_file(good), "hello world")
            bad_ext = d / "a.pdf"; bad_ext.write_text("x")
            with self.assertRaises(ValidationError):
                read_text_file(bad_ext)
            empty = d / "e.txt"; empty.write_text("")
            with self.assertRaises(ValidationError):
                read_text_file(empty)
            binary = d / "b.txt"; binary.write_bytes(b"ab\x00\x01cd")
            with self.assertRaises(ValidationError):
                read_text_file(binary)
            with self.assertRaises(ValidationError):
                read_text_file(d / "missing.txt")

    def test_encoding_fallback(self):
        with temp_dir() as d:
            f = Path(d) / "c.txt"
            f.write_bytes("caf\xe9 news".encode("cp1252"))
            self.assertIn("news", read_text_file(f))

    def test_column_mapping(self):
        cols = ["Headline", "Content", "Class"]
        m = suggest_column_mapping(cols)
        self.assertEqual((m["title"], m["text"], m["label"]), ("Headline", "Content", "Class"))
        validate_column_mapping(cols, m)
        with self.assertRaises(ValidationError):
            validate_column_mapping(cols, {"title": None, "text": None, "label": None})
        with self.assertRaises(ValidationError):
            validate_column_mapping(cols, {"title": "nope", "text": None, "label": None})


if __name__ == "__main__":
    unittest.main()

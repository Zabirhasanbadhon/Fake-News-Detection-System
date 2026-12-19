import json
import unittest
from pathlib import Path

from src.explainability import explain_text, global_top_features, highlight_spans
from src.prediction import ModelNotFoundError, Predictor
from src.train_model import TrainConfig, make_split, split_overlap
from tests.helpers import temp_dir, toy_dataframe, train_toy_models


class PredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = temp_dir()
        cls.dir = Path(cls._tmp.name)
        cls.metrics = train_toy_models(cls.dir)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_all_required_models_trained_with_metrics(self):
        expected = {"Logistic Regression", "Multinomial Naive Bayes", "Bernoulli Naive Bayes", "Linear SVM",
                    "Passive Aggressive", "Random Forest", "Decision Tree", "SGD Classifier"}
        self.assertEqual(set(self.metrics["models"]), expected)
        for m in self.metrics["models"].values():
            for key in ("accuracy", "precision", "recall", "f1", "confusion_matrix", "classification_report"):
                self.assertIn(key, m)
        for name in ("fake_news_model.pkl", "tfidf_vectorizer.pkl", "model_metrics.json", "model_config.json"):
            self.assertTrue((self.dir / name).exists(), name)
        json.loads((self.dir / "model_metrics.json").read_text())

    def test_no_train_test_overlap(self):
        X_tr, X_te, y_tr, y_te = make_split(toy_dataframe(), TrainConfig())
        self.assertEqual(split_overlap(X_tr, X_te), 0)
        self.assertAlmostEqual(sum(y_te) / len(y_te), 0.5, delta=0.05)  # stratified

    def test_headline_and_article_prediction(self):
        p = Predictor(self.dir)
        r = p.predict_one("shocking secret exposed today", "", use_article=False)
        self.assertEqual(r.mode, "headline")
        self.assertIn(r.label_text, ("Potentially Fake", "Potentially Real"))
        r2 = p.predict_one("committee update today", "committee statement officials budget report " * 5)
        self.assertEqual(r2.mode, "article")
        self.assertGreater(r2.text_length, 20)

    def test_confidence_only_when_proba_supported(self):
        for name, has_proba in (("Logistic Regression", True), ("Linear SVM", False), ("Passive Aggressive", False)):
            p = Predictor(self.dir, model_name=name)
            r = p.predict_one("shocking secret exposed today", "", use_article=False)
            self.assertEqual(r.model_name, name)
            self.assertEqual(r.confidence is not None, has_proba, name)
            if has_proba:
                self.assertTrue(0.5 <= r.confidence <= 1.0)

    def test_empty_text_raises(self):
        with self.assertRaises(ValueError):
            Predictor(self.dir).predict_one("", "")

    def test_missing_model_raises_friendly_error(self):
        with temp_dir() as empty:
            with self.assertRaises(ModelNotFoundError):
                Predictor(Path(empty))

    def test_explainability(self):
        p = Predictor(self.dir, model_name="Logistic Regression")
        info = explain_text(p.pipeline, "shocking secret exposed", "", use_article=False)
        self.assertTrue(info["supported"])
        self.assertTrue(info["terms"])
        self.assertIn(info["terms"][0]["direction"], ("Fake-leaning", "Real-leaning"))
        spans = highlight_spans("A SHOCKING secret.", info["terms"])
        self.assertTrue(spans)
        self.assertTrue(global_top_features(p.pipeline)["supported"])
        tree = Predictor(self.dir, model_name="Random Forest")
        self.assertTrue(explain_text(tree.pipeline, "shocking secret", "", use_article=False)["supported"])


if __name__ == "__main__":
    unittest.main()

import tempfile
import unittest
from pathlib import Path

from persianmorph.models.baseline import MajorityBaseline
from persianmorph.models.crf import CRFTagger, sentence_features


class ModelTests(unittest.TestCase):
    def test_baseline_round_trip(self):
        model = MajorityBaseline().fit([["الف", "ب"]], [["NOUN", "VERB"]])
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "majority.json"
            model.save(path)
            restored = MajorityBaseline.load(path)
            self.assertEqual(restored.predict_one(["ج", "د"]), ["NOUN", "NOUN"])

    def test_crf_feature_context_and_tiny_round_trip(self):
        self.assertIn("+1:word", sentence_features(["الف", "می‌روم"])[0])
        model = CRFTagger(max_iterations=2).fit(
            [["من", "آمدم"], ["او", "رفت"], ["کتاب", "خوب"]],
            [["PRON", "VERB"], ["PRON", "VERB"], ["NOUN", "ADJ"]],
        )
        self.assertEqual([len(tags) for tags in model.predict([["من", "آمدم"]])], [2])
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "crf.joblib"
            model.save(path)
            restored = CRFTagger.load(path)
            self.assertEqual(len(restored.predict_one(["کتاب", "خوب"])), 2)


if __name__ == "__main__":
    unittest.main()

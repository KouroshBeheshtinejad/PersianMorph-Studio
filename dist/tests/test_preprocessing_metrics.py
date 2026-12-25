import unittest

from persianmorph.evaluation.errors import analyze_errors
from persianmorph.evaluation.metrics import evaluate_sequences
from persianmorph.models.baseline import MajorityBaseline
from persianmorph.preprocessing.persian import collapse_whitespace, tokenize


class DiacriticTokenizationTests(unittest.TestCase):
    def test_diacritics_stay_attached_to_their_word(self):
        text = "مثلاً خانهٔ ما حتّی"
        self.assertEqual([token.surface for token in tokenize(text)], text.split())


class PersianPreprocessingTests(unittest.TestCase):
    def test_normalizes_script_variants_and_digits_without_losing_alignment(self):
        text = "ي ك می‌روم، ۱۲٣!"
        tokens = tokenize(text)
        self.assertEqual([token.surface for token in tokens], ["ي", "ك", "می‌روم", "،", "۱۲٣", "!"])
        self.assertEqual([token.normalized for token in tokens], ["ی", "ک", "می‌روم", "،", "123", "!"])
        self.assertEqual(text[tokens[2].start : tokens[2].end], "می‌روم")
        self.assertEqual(tokens[2].normalized.count("\u200c"), 1)

    def test_collapses_only_whitespace(self):
        self.assertEqual(collapse_whitespace("  الف\t\nب "), "الف ب")


class EvaluationTests(unittest.TestCase):
    def test_baseline_and_metrics_keep_one_label_per_word(self):
        baseline = MajorityBaseline().fit([["الف", "ب"], ["ج"]], [["NOUN", "VERB"], ["NOUN"]])
        prediction = baseline.predict([["x", "y", "z"]])
        self.assertEqual(prediction, [["NOUN", "NOUN", "NOUN"]])
        metrics = evaluate_sequences([["NOUN", "VERB"]], [["NOUN", "NOUN"]])
        self.assertEqual(metrics["tokens"], 2)
        self.assertEqual(metrics["sentences"], 1)
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(metrics["per_class"]["VERB"]["support"], 1)
        self.assertEqual(metrics["sentence_exact_match"], 0.0)

    def test_rejects_misaligned_predictions(self):
        with self.assertRaisesRegex(ValueError, "one tag per gold word"):
            evaluate_sequences([["NOUN"]], [[]])

    def test_error_analysis_counts_confusions_and_unknown_words(self):
        report = analyze_errors(
            [["خانه", "نو"]],
            [["NOUN", "ADJ"]],
            [["VERB", "ADJ"]],
            model_id="fixture",
            known_words={"خانه"},
        )
        self.assertEqual(report["confusions"], [{"gold": "NOUN", "predicted": "VERB", "count": 1}])
        self.assertEqual(report["unknown_tokens"], [{"token": "نو", "count": 1}])


if __name__ == "__main__":
    unittest.main()

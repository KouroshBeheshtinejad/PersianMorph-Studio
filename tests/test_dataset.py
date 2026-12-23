import unittest

from persianmorph.data.conllu import iter_conllu
from persianmorph.data.dataset import DatasetBundle, dataset_statistics, validate_dataset


def sentence(sentence_id, word):
    lines = [
        f"# sent_id = {sentence_id}\n",
        f"# text = {word}\n",
        f"1\t{word}\t{word}\tNOUN\t_\t_\t0\troot\t_\t_\n",
        "\n",
    ]
    return next(iter_conllu(lines))


class DatasetIntegrityTests(unittest.TestCase):
    def test_distinct_id_duplicate_sentences_are_warnings_not_repartitioned(self):
        bundle = DatasetBundle(
            {
                "train": [sentence("train-1", "سلام")],
                "dev": [sentence("dev-1", "سلام")],
                "test": [sentence("test-1", "خداحافظ")],
            }
        )
        report = validate_dataset(bundle)
        self.assertTrue(report["valid"])
        self.assertEqual(len(report["warnings"]), 1)
        stats = dataset_statistics(bundle)
        self.assertEqual(stats["totals"], {"sentences": 3, "words": 3, "upos_labels": 1})

    def test_missing_upos_is_a_validation_error(self):
        missing = next(iter_conllu(["1\tسلام\tسلام\t_\t_\t_\t0\troot\t_\t_\n"]))
        bundle = DatasetBundle({"train": [missing], "dev": [sentence("dev", "الف")], "test": [sentence("test", "ب")]})
        report = validate_dataset(bundle)
        self.assertFalse(report["valid"])
        self.assertTrue(any("without UPOS" in error for error in report["errors"]))


if __name__ == "__main__":
    unittest.main()

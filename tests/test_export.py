import unittest
from pathlib import Path

from scripts.export_site_data import validate_payload


class ExportSchemaTests(unittest.TestCase):
    def test_requires_real_dataset_inventory_and_examples(self):
        payload = {
            "schema_version": 1,
            "dataset": {"examples": [{"tokens": [{"form": "خانه", "upos": "NOUN"}]}], "tag_inventory": ["NOUN"]},
            "models": [{"model_id": model_id, "metrics": None} for model_id in ("majority", "crf", "transformer")],
        }
        validate_payload(payload)
        payload["dataset"]["examples"] = []
        with self.assertRaisesRegex(ValueError, "real examples"):
            validate_payload(payload)

    def test_html_source_has_exactly_one_export_slot(self):
        html_path = Path(__file__).resolve().parents[1] / "web" / "index.html"
        source = html_path.read_text(encoding="utf-8")
        marker = '<script id="embedded-data" type="application/json">__PERSIANMORPH_DATA__</script>'
        self.assertEqual(source.count(marker), 1)

    def test_confusion_matrix_renders_without_error_examples(self):
        html_path = Path(__file__).resolve().parents[1] / "web" / "index.html"
        source = html_path.read_text(encoding="utf-8")
        self.assertIn('if (!matrix) { $("#confusion")', source)
        self.assertNotIn("if (!matrix || !m.errors)", source)
        self.assertIn("const errorExamples = m.errors?.examples || []", source)
        self.assertIn("ماتریس از ارزیابی ثبت‌شده نمایش داده شده", source)


if __name__ == "__main__":
    unittest.main()

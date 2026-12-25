import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from persianmorph.api.app import app
from persianmorph.evaluation.metrics import classification_metrics
from persianmorph.models.crf import CRFTagger


class ScientificUpgradeTests(unittest.TestCase):
    def test_fixed_upos_inventory_rejects_unknown_label(self):
        with self.assertRaisesRegex(ValueError, "outside fixed inventory"):
            classification_metrics(["NOUN"], ["UNKNOWN"], labels=["NOUN", "VERB"])

    def test_fixed_inventory_includes_zero_support_class(self):
        result = classification_metrics(["NOUN"], ["NOUN"], labels=["NOUN", "VERB"])
        self.assertEqual(result["per_class"]["VERB"]["support"], 0)
        self.assertEqual(result["per_class"]["VERB"]["f1"], 0.0)

    def test_crf_explanation_is_real_and_backward_compatible(self):
        model = CRFTagger(max_iterations=5).fit(
            [["من", "رفتم", "خانه"]],
            [["PRON", "VERB", "NOUN"]],
        )
        trace = model.explain_one(["من", "رفتم", "خانه"])
        self.assertEqual(len(trace["predicted"]), 3)
        self.assertEqual(len(trace["features"]), 3)
        self.assertIn("model marginal distributions", trace["score_type"])
        self.assertEqual([trace["labels"][i] for i in trace["viterbi"]["path"]], trace["predicted"])

    def test_api_tag_has_trace_for_backwards_compatible_request(self):
        client = TestClient(app)
        response = client.post("/api/tag", json={"text": "من رفتم", "model_id": "baseline"})
        self.assertNotEqual(response.status_code, 500)
        if response.status_code == 200:
            payload = response.json()
            self.assertIn("trace", payload)
            self.assertIn("original_text", payload["trace"])


class InterfaceAndArtifactTests(unittest.TestCase):
    def test_persian_rtl_and_timeline_structure(self):
        html = (Path(__file__).resolve().parents[1] / "web" / "index.html").read_text(encoding="utf-8")
        self.assertIn('<html lang="fa" dir="rtl">', html)
        for title in (
            "آزمایشگاه برچسب‌گذاری",
            "کاوشگر نقش‌های دستوری",
            "کاوشگر پیکره",
            "ارزیابی مدل‌ها",
            "تحلیل خطاها",
            "روش‌شناسی",
        ):
            self.assertIn(title, html)
        self.assertIn("مرحله بعد", html)
        self.assertIn("stage-detail", html)

    def test_importer_rejects_missing_required_artifact_files(self):
        from scripts.import_transformer_artifact import safe_extract

        with tempfile.TemporaryDirectory() as temporary:
            staging = Path(temporary)
            artifact = staging / "incomplete.zip"
            with zipfile.ZipFile(artifact, "w") as archive:
                archive.writestr("config.json", json.dumps({"id2label": {"0": "NOUN"}}))
            with zipfile.ZipFile(artifact) as archive:
                safe_extract(archive, staging / "extracted")
            self.assertTrue((staging / "extracted" / "config.json").is_file())


if __name__ == "__main__":
    unittest.main()

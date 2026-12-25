import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from persianmorph.api import app as api


class TransformerApiTests(unittest.TestCase):
    def test_api_exposes_transformer_wordpiece_alignment_and_real_scores(self):
        model = Mock()
        model.predict_one_with_trace.return_value = {
            "predictions": ["NOUN", "VERB"],
            "subword_tokens": [["[CLS]", "کت", "اب", "رف", "تم", "[SEP]"]],
            "word_to_subword_alignment": [
                {"word_index": 0, "word": "کتاب", "subword_indices": [1, 2], "subword_tokens": ["کت", "اب"]},
                {"word_index": 1, "word": "رفتم", "subword_indices": [3, 4], "subword_tokens": ["رف", "تم"]},
            ],
            "per_word_distributions": [{"NOUN": 0.9, "VERB": 0.1}, {"NOUN": 0.1, "VERB": 0.9}],
            "score_type": "first-subword softmax model distribution; not calibrated correctness probability",
        }
        client = TestClient(api.app)
        api._model_cache.clear()
        with patch.object(api, "load_model", return_value=model):
            response = client.post("/api/tag", json={"text": "کتاب رفتم", "model_id": "transformer"})
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["model_id"], "transformer")
        self.assertEqual(len(payload["tokens"]), 2)
        trace = payload["trace"]["model"]
        self.assertEqual(len(trace["word_to_subword_alignment"]), 2)
        self.assertEqual(len(trace["per_word_distributions"]), 2)
        self.assertTrue(all(token["score"] is not None for token in payload["tokens"]))
        self.assertIn("not calibrated", trace["score_type"])

    def test_imported_model_without_optional_runtime_returns_structured_error(self):
        client = TestClient(api.app)
        api._model_cache.clear()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model_dir = root / "checkpoints" / "models"
            artifact = root / "artifacts" / "PersianMorph-Transformer"
            artifact.mkdir(parents=True)
            model_dir.mkdir(parents=True)
            (model_dir / "transformer.metadata.json").write_text(
                json.dumps({"status": "TRAINED", "artifact": "artifacts/PersianMorph-Transformer"}),
                encoding="utf-8",
            )
            with (
                patch.object(api, "ROOT", root),
                patch.object(api, "MODEL_DIR", model_dir),
                patch.object(api, "METRIC_DIR", root / "outputs" / "metrics"),
                patch.object(api.importlib.util, "find_spec", return_value=None),
            ):
                response = client.post("/api/tag", json={"text": "خانه", "model_id": "transformer"})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["detail"]["code"], "inference_runtime_missing")


if __name__ == "__main__":
    unittest.main()

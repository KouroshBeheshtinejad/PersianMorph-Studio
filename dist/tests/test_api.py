import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from persianmorph.api import app as api
from persianmorph.models.baseline import MajorityBaseline


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.model_dir = Path(self.temporary.name) / "models"
        self.model_dir.mkdir()
        api.MODEL_DIR = self.model_dir
        api.METRIC_DIR = Path(self.temporary.name) / "metrics"
        api._model_cache.clear()
        self.client = TestClient(api.app)

    def tearDown(self):
        api._model_cache.clear()
        self.temporary.cleanup()

    def test_health_and_untrained_model_status(self):
        self.assertEqual(self.client.get("/health").status_code, 200)
        models = self.client.get("/api/models").json()["models"]
        self.assertEqual(len(models), 3)
        self.assertEqual(models[0]["status"], "NOT TRAINED")
        response = self.client.post("/api/tag", json={"text": "خانه", "model_id": "crf"})
        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.json()["detail"]["code"], "model_unavailable")

    def test_live_baseline_preserves_original_word_alignment(self):
        model = MajorityBaseline().fit([["خانه"]], [["NOUN"]])
        model.save(self.model_dir / "majority.json")
        metadata = {"model_id": "majority", "status": "TRAINED", "artifact": str(self.model_dir / "majority.json")}
        (self.model_dir / "majority.metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        api._model_cache.clear()
        response = self.client.post("/api/tag", json={"text": "ي خانه، ۱۴۰۳", "model_id": "majority"})
        self.assertEqual(response.status_code, 200)
        tokens = response.json()["tokens"]
        self.assertEqual([token["surface"] for token in tokens], ["ي", "خانه", "،", "۱۴۰۳"])
        self.assertEqual([token["normalized"] for token in tokens], ["ی", "خانه", "،", "1403"])
        self.assertTrue(all(token["predicted_upos"] == "NOUN" for token in tokens))
        self.assertTrue(all(token["score"] is None for token in tokens))

    def test_invalid_request_has_structured_error(self):
        response = self.client.post("/api/tag", json={"text": "", "model_id": "bad"})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["error"]["code"], "invalid_request")


if __name__ == "__main__":
    unittest.main()

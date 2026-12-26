"""How far can the CRF confidence be trusted? Reliability bins and ECE on the test split.

Uses the saved CRF as it is. The confidence of a token is the marginal probability of the
label that Viterbi chose.
"""

from __future__ import annotations

import json
from pathlib import Path

from persianmorph.data.conllu import read_conllu, word_sequences
from persianmorph.models.crf import CRFTagger, sentence_features

ROOT = Path(__file__).resolve().parents[1]
THRESHOLDS = (0.5, 0.7, 0.9, 0.95, 0.99)


def summarize(confidences: list[float], correct: list[bool], bins: int = 10) -> dict:
    total = len(correct)
    table, error = [], 0.0
    for index in range(bins):
        low, high = index / bins, (index + 1) / bins
        inside = [i for i, value in enumerate(confidences) if low < value <= high or (index == 0 and value == 0)]
        if not inside:
            continue
        confidence = sum(confidences[i] for i in inside) / len(inside)
        accuracy = sum(correct[i] for i in inside) / len(inside)
        error += len(inside) / total * abs(accuracy - confidence)
        table.append({"low": low, "high": high, "tokens": len(inside), "confidence": confidence, "accuracy": accuracy})
    selective = []
    for threshold in THRESHOLDS:
        kept = [right for value, right in zip(confidences, correct) if value >= threshold]
        selective.append(
            {"threshold": threshold, "coverage": len(kept) / total, "accuracy": sum(kept) / len(kept) if kept else None}
        )
    return {"tokens": total, "accuracy": sum(correct) / total, "ece": error, "bins": table, "selective": selective}


def main() -> int:
    model = CRFTagger.load(ROOT / "checkpoints" / "models" / "crf.joblib")
    confidences, correct = [], []
    for words, tags in word_sequences(read_conllu(ROOT / "data" / "raw" / "fa_perdt-ud-test.txt")):
        features = sentence_features(words, profile=model.feature_profile)
        predicted = model.predict_one(words)
        marginals = model._estimator.predict_marginals_single(features)
        for gold, guess, row in zip(tags, predicted, marginals):
            confidences.append(min(1.0, row[guess]))
            correct.append(gold == guess)
    report = {"model_id": "crf", "split": "test", **summarize(confidences, correct)}
    target = ROOT / "outputs" / "reports" / "crf_calibration.json"
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

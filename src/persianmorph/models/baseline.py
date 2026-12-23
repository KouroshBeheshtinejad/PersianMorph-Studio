from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path


class MajorityBaseline:
    model_id = "majority"

    def __init__(self) -> None:
        self.label: str | None = None
        self.label_counts: dict[str, int] = {}

    def fit(self, sentences: Sequence[Sequence[str]], labels: Sequence[Sequence[str]]) -> MajorityBaseline:
        if len(sentences) != len(labels):
            raise ValueError("Sentence and label sequence counts must match")
        counts = Counter(tag for sentence_labels in labels for tag in sentence_labels)
        if not counts:
            raise ValueError("Cannot fit the baseline without labeled words")
        self.label_counts = dict(counts)
        self.label = min(counts, key=lambda tag: (-counts[tag], tag))
        return self

    def predict(self, sentences: Sequence[Sequence[str]]) -> list[list[str]]:
        if self.label is None:
            raise RuntimeError("Majority baseline has not been trained")
        return [[self.label] * len(sentence) for sentence in sentences]

    def predict_one(self, tokens: Sequence[str]) -> list[str]:
        return self.predict([tokens])[0]

    def save(self, path: str | Path) -> None:
        if self.label is None:
            raise RuntimeError("Cannot save an untrained majority baseline")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(
                {"model_id": self.model_id, "label": self.label, "label_counts": self.label_counts},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> MajorityBaseline:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        model = cls()
        model.label = payload["label"]
        model.label_counts = payload.get("label_counts", {})
        return model

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from persianmorph.preprocessing.persian import normalize_token


def token_features(tokens: Sequence[str], index: int) -> dict[str, object]:
    word = normalize_token(tokens[index])
    previous = normalize_token(tokens[index - 1]) if index > 0 else None
    following = normalize_token(tokens[index + 1]) if index + 1 < len(tokens) else None
    features: dict[str, object] = {
        "bias": 1.0,
        "word.lower": word.lower(),
        "word.isdigit": word.isdigit(),
        "word.length": min(len(word), 20),
        "position.start": index == 0,
        "position.end": index == len(tokens) - 1,
    }
    for size in (1, 2, 3):
        if len(word) >= size:
            features[f"prefix.{size}"] = word[:size]
            features[f"suffix.{size}"] = word[-size:]
    if previous is not None:
        features["-1:word"] = previous
        features["-1:word.lower"] = previous.lower()
    else:
        features["BOS"] = True
    if following is not None:
        features["+1:word"] = following
        features["+1:word.lower"] = following.lower()
    else:
        features["EOS"] = True
    return features


def sentence_features(tokens: Sequence[str]) -> list[dict[str, object]]:
    return [token_features(tokens, index) for index in range(len(tokens))]


class CRFTagger:
    model_id = "crf"

    def __init__(
        self, *, c1: float = 0.1, c2: float = 0.1, max_iterations: int = 50, all_possible_transitions: bool = True
    ) -> None:
        self.c1 = c1
        self.c2 = c2
        self.max_iterations = max_iterations
        self.all_possible_transitions = all_possible_transitions
        self._estimator = None

    def fit(self, sentences: Sequence[Sequence[str]], labels: Sequence[Sequence[str]]) -> CRFTagger:
        if len(sentences) != len(labels):
            raise ValueError("Sentence and label sequence counts must match")
        if any(len(words) != len(tags) for words, tags in zip(sentences, labels)):
            raise ValueError("Each sentence must have exactly one label per word")
        try:
            import sklearn_crfsuite
        except ImportError as error:
            raise RuntimeError("CRF training requires the optional 'sklearn-crfsuite' dependency") from error
        self._estimator = sklearn_crfsuite.CRF(
            algorithm="lbfgs",
            c1=self.c1,
            c2=self.c2,
            max_iterations=self.max_iterations,
            all_possible_transitions=self.all_possible_transitions,
            verbose=False,
        )
        self._estimator.fit([sentence_features(words) for words in sentences], labels)
        return self

    def predict(self, sentences: Sequence[Sequence[str]]) -> list[list[str]]:
        if self._estimator is None:
            raise RuntimeError("CRF model has not been trained or loaded")
        predictions = self._estimator.predict([sentence_features(words) for words in sentences])
        if any(len(words) != len(tags) for words, tags in zip(sentences, predictions)):
            raise RuntimeError("CRF returned a different number of labels than input words")
        return [list(tags) for tags in predictions]

    def predict_one(self, tokens: Sequence[str]) -> list[str]:
        return self.predict([tokens])[0]

    def save(self, path: str | Path) -> None:
        if self._estimator is None:
            raise RuntimeError("Cannot save an untrained CRF model")
        import joblib

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model_id": self.model_id,
                "config": {
                    "c1": self.c1,
                    "c2": self.c2,
                    "max_iterations": self.max_iterations,
                    "all_possible_transitions": self.all_possible_transitions,
                },
                "estimator": self._estimator,
            },
            target,
            compress=3,
        )

    @classmethod
    def load(cls, path: str | Path) -> CRFTagger:
        import joblib

        payload = joblib.load(path)
        model = cls(**payload["config"])
        model._estimator = payload["estimator"]
        return model

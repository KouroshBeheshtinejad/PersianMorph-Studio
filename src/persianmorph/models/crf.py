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


def improved_token_features(tokens: Sequence[str], index: int) -> dict[str, object]:
    features = token_features(tokens, index)
    word = normalize_token(tokens[index])
    features["word.shape"] = "".join(
        "D"
        if character.isdigit()
        else "P"
        if not character.isalnum() and character != "\u200c"
        else "Z"
        if character == "\u200c"
        else "A"
        for character in word
    )
    features["word.has_zwnj"] = "\u200c" in word
    features["word.has_punctuation"] = any(not character.isalnum() and character != "\u200c" for character in word)
    for size in (4, 5):
        if len(word) >= size:
            features[f"prefix.{size}"] = word[:size]
            features[f"suffix.{size}"] = word[-size:]
    for offset in (-2, 2):
        neighbor_index = index + offset
        if 0 <= neighbor_index < len(tokens):
            neighbor = normalize_token(tokens[neighbor_index])
            features[f"{offset:+d}:word"] = neighbor
            features[f"{offset:+d}:word.lower"] = neighbor.lower()
    features["sentence.position"] = round(index / max(1, len(tokens) - 1), 4)
    return features


def sentence_features(tokens: Sequence[str], *, profile: str = "baseline") -> list[dict[str, object]]:
    if profile == "improved":
        return [improved_token_features(tokens, index) for index in range(len(tokens))]
    if profile != "baseline":
        raise ValueError(f"Unknown CRF feature profile: {profile}")
    return [token_features(tokens, index) for index in range(len(tokens))]


class CRFTagger:
    model_id = "crf"

    def __init__(
        self,
        *,
        c1: float = 0.1,
        c2: float = 0.1,
        max_iterations: int = 50,
        all_possible_transitions: bool = True,
        feature_profile: str = "baseline",
    ) -> None:
        self.c1 = c1
        self.c2 = c2
        self.max_iterations = max_iterations
        self.all_possible_transitions = all_possible_transitions
        self.feature_profile = feature_profile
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
        self._estimator.fit([sentence_features(words, profile=self.feature_profile) for words in sentences], labels)
        return self

    def predict(self, sentences: Sequence[Sequence[str]]) -> list[list[str]]:
        if self._estimator is None:
            raise RuntimeError("CRF model has not been trained or loaded")
        predictions = self._estimator.predict(
            [sentence_features(words, profile=self.feature_profile) for words in sentences]
        )
        if any(len(words) != len(tags) for words, tags in zip(sentences, predictions)):
            raise RuntimeError("CRF returned a different number of labels than input words")
        return [list(tags) for tags in predictions]

    def predict_one(self, tokens: Sequence[str]) -> list[str]:
        return self.predict([tokens])[0]

    def explain_one(self, tokens: Sequence[str]) -> dict:
        if self._estimator is None:
            raise RuntimeError("CRF model has not been trained or loaded")
        features = sentence_features(tokens, profile=self.feature_profile)
        predictions = list(self._estimator.predict_single(features))
        try:
            marginals = self._estimator.predict_marginals_single(features)
        except (AttributeError, NotImplementedError):
            marginals = None
        state_features = getattr(self._estimator, "state_features_", {})
        transition_features = getattr(self._estimator, "transition_features_", {})
        marginal_rows = []
        if marginals is not None:
            for row in marginals:
                marginal_rows.append({str(label): float(score) for label, score in row.items()})
        active_state_weights = []
        for index, feature_row in enumerate(features):
            weights = []
            for feature_name, feature_value in feature_row.items():
                if feature_value is True:
                    attribute = feature_name
                elif feature_value is False:
                    continue
                else:
                    attribute = f"{feature_name}:{feature_value}"
                for prediction in predictions:
                    weight = state_features.get((attribute, prediction))
                    if weight is not None:
                        weights.append({"label": prediction, "feature": attribute, "weight": float(weight)})
            active_state_weights.append(weights)
        return {
            "model_id": self.model_id,
            "sequence_decoding": "Viterbi-style CRF sequence prediction",
            "predicted": predictions,
            "features": features,
            "marginal_distributions": marginal_rows,
            "active_state_weights": active_state_weights,
            "transition_weights": [
                {
                    "from_label": from_label,
                    "to_label": to_label,
                    "feature": "@transition",
                    "weight": float(weight),
                }
                for (from_label, to_label), weight in transition_features.items()
            ]
            if hasattr(transition_features, "items")
            else [],
            "score_type": "model marginal distributions; not calibrated correctness probabilities",
        }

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
                    "feature_profile": self.feature_profile,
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

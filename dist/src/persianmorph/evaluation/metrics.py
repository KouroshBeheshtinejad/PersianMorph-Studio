from __future__ import annotations

from collections import Counter
from collections.abc import Sequence


def classification_metrics(gold: Sequence[str], predicted: Sequence[str], labels: Sequence[str] | None = None) -> dict:
    if len(gold) != len(predicted):
        raise ValueError("Gold and predicted labels must have equal length")
    if labels is None:
        label_set = sorted(set(gold) | set(predicted))
    else:
        label_set = sorted(set(labels))
        missing_labels = (set(gold) | set(predicted)) - set(label_set)
        if missing_labels:
            raise ValueError(f"Predictions or gold labels outside fixed inventory: {sorted(missing_labels)}")
    confusion = {actual: {guess: 0 for guess in label_set} for actual in label_set}
    support: Counter[str] = Counter(gold)
    predicted_count: Counter[str] = Counter(predicted)
    true_positive: Counter[str] = Counter()
    for actual, guess in zip(gold, predicted):
        confusion[actual][guess] += 1
        if actual == guess:
            true_positive[actual] += 1
    per_class: dict[str, dict[str, float | int]] = {}
    for label in label_set:
        precision = true_positive[label] / predicted_count[label] if predicted_count[label] else 0.0
        recall = true_positive[label] / support[label] if support[label] else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1, "support": support[label]}
    count = len(gold)
    return {
        "tokens": count,
        "accuracy": sum(a == b for a, b in zip(gold, predicted)) / count if count else None,
        "macro_precision": sum(item["precision"] for item in per_class.values()) / len(label_set)
        if label_set
        else None,
        "macro_recall": sum(item["recall"] for item in per_class.values()) / len(label_set) if label_set else None,
        "macro_f1": sum(item["f1"] for item in per_class.values()) / len(label_set) if label_set else None,
        "per_class": per_class,
        "confusion_matrix": {
            "labels": label_set,
            "values": [[confusion[actual][guess] for guess in label_set] for actual in label_set],
        },
    }


def evaluate_sequences(
    gold_sequences: Sequence[Sequence[str]],
    predicted_sequences: Sequence[Sequence[str]],
    *,
    training_seconds: float | None = None,
    inference_seconds: float | None = None,
    labels: Sequence[str] | None = None,
) -> dict:
    if len(gold_sequences) != len(predicted_sequences):
        raise ValueError("Gold and prediction sentence counts must match")
    for gold, predicted in zip(gold_sequences, predicted_sequences):
        if len(gold) != len(predicted):
            raise ValueError("Each predicted sentence must contain one tag per gold word")
    flat_gold = [tag for sequence in gold_sequences for tag in sequence]
    flat_predicted = [tag for sequence in predicted_sequences for tag in sequence]
    sentence_count = len(gold_sequences)
    result = classification_metrics(flat_gold, flat_predicted, labels=labels)
    result["sentence_exact_match"] = (
        sum(list(gold) == list(predicted) for gold, predicted in zip(gold_sequences, predicted_sequences))
        / sentence_count
        if sentence_count
        else None
    )
    result["sentences"] = sentence_count
    result["training_seconds"] = training_seconds
    result["inference_seconds"] = inference_seconds
    result["inference_ms_per_token"] = (
        inference_seconds * 1000 / len(flat_gold) if inference_seconds is not None and flat_gold else None
    )
    return result

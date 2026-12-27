"""Measure on the official test split the three textbook taggers the algorithm lab talks about.

Counts come from train only. Nothing is tuned: the trigram weights are the fixed teaching values.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from persianmorph.classic import chapter7
from persianmorph.classic.hmm import HMMTagger
from persianmorph.data.conllu import read_conllu, word_sequences
from persianmorph.preprocessing.persian import normalize_token

ROOT = Path(__file__).resolve().parents[1]


def load(split: str) -> list:
    return list(word_sequences(read_conllu(ROOT / "data" / "raw" / f"fa_perdt-ud-{split}.txt")))


def main() -> int:
    train, test = load("train"), load("test")
    model = HMMTagger.fit(*zip(*train))
    trigrams = chapter7.count_trigrams([tags for _, tags in train])
    default = max(model.tag_counts, key=model.tag_counts.get)
    most_frequent = {word: max(row, key=row.get) for word, row in model.emissions.items()}
    start = [model.transition("<s>", tag) for tag in model.tags]
    matrix = [[model.transition(a, b) for b in model.tags] for a in model.tags]
    hits: Counter[str] = Counter()
    total = 0
    cache: dict[str, list] = {}
    for words, gold in test:
        words = [normalize_token(word) for word in words]
        lexical = [cache.setdefault(word, list(model.lexical(word)[0])) for word in words]
        predictions = {
            "most_frequent_tag": [most_frequent.get(word, default) for word in words],
            "bigram_hmm": [model.tags[i] for i in chapter7.viterbi(start, matrix, lexical)["path"]],
            "trigram_hmm": chapter7.trigram(model, lexical, trigrams)["path"],
        }
        for name, predicted in predictions.items():
            hits[name] += sum(a == b for a, b in zip(predicted, gold))
        total += len(gold)
        hits["unambiguous"] += sum(len(model.emissions.get(word, {})) == 1 for word in words)
        hits["unseen"] += sum(word not in model.emissions for word in words)
    report = {
        "split": "test",
        "tokens": total,
        "accuracy": {k: hits[k] / total for k in ("most_frequent_tag", "bigram_hmm", "trigram_hmm")},
        "unambiguous_share": hits["unambiguous"] / total,
        "unseen_share": hits["unseen"] / total,
        "trigram_weights": list(chapter7.LAMBDAS),
    }
    path = ROOT / "outputs" / "reports" / "chapter7_accuracy.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

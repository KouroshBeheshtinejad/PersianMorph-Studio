"""Bigram HMM tagger: P(C_i | C_i-1) x P(w_i | C_i), decoded with Viterbi (Allen, ch. 7)."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path

from persianmorph.preprocessing.persian import normalize_token

START = "<s>"


class HMMTagger:
    def __init__(self, tags, transitions, emissions, tag_counts, suffixes) -> None:
        self.tags: list[str] = tags
        self.transitions: dict[str, dict[str, int]] = transitions
        self.emissions: dict[str, dict[str, int]] = emissions  # word -> tag -> count
        self.tag_counts: dict[str, int] = tag_counts
        self.suffixes: dict[str, dict[str, int]] = suffixes  # from words seen once
        self._context = {prev: sum(row.values()) for prev, row in transitions.items()}
        self._total = sum(tag_counts.values())
        self._hapax = sum(suffixes.get("", {}).values())

    @classmethod
    def fit(cls, sentences: Sequence[Sequence[str]], labels: Sequence[Sequence[str]]) -> HMMTagger:
        transitions: defaultdict[str, Counter] = defaultdict(Counter)
        emissions: defaultdict[str, Counter] = defaultdict(Counter)
        tag_counts: Counter = Counter()
        for words, tags in zip(sentences, labels):
            previous = START
            for word, tag in zip(words, tags):
                transitions[previous][tag] += 1
                emissions[normalize_token(word)][tag] += 1
                tag_counts[tag] += 1
                previous = tag
        suffixes: defaultdict[str, Counter] = defaultdict(Counter)
        for word, row in emissions.items():
            if sum(row.values()) == 1:
                for size in range(4):
                    if size < len(word):
                        suffixes[word[len(word) - size :]].update(row)
        plain = lambda table: {key: dict(row) for key, row in table.items()}  # noqa: E731
        return cls(sorted(tag_counts), plain(transitions), plain(emissions), dict(tag_counts), plain(suffixes))

    def transition(self, previous: str, tag: str) -> float:
        row = self.transitions.get(previous, {})
        return (row.get(tag, 0) + 0.01) / (self._context.get(previous, 0) + 0.01 * len(self.tags))

    def lexical(self, word: str) -> tuple[list[float], str]:
        """P(word | tag) for every tag, plus how the estimate was obtained."""
        row = self.emissions.get(word)
        if row:
            return [(row.get(t, 0) + 1e-6) / self.tag_counts[t] for t in self.tags], "known"
        if word.isdigit():
            return [1e-3 if t == "NUM" else 1e-12 for t in self.tags], "digit"
        if not any(c.isalnum() for c in word):
            return [1e-3 if t == "PUNCT" else 1e-12 for t in self.tags], "punctuation"
        for size in (3, 2, 1, 0):  # unknown word: guess from its ending
            ending = self.suffixes.get(word[len(word) - size :] if size else "")
            if ending and size < len(word) and sum(ending.values()) >= 5:
                break
        else:
            ending, size = self.suffixes.get("", {}), 0
        total = sum(ending.values()) or 1
        # Bayes: P(w|t) is proportional to P(t|ending) x P(unknown) / P(t)
        unknown = max(self._hapax, 1) / self._total / 1000
        values = [(ending.get(t, 0) + 0.01) / total * unknown * self._total / self.tag_counts[t] for t in self.tags]
        return values, f"suffix:{word[len(word) - size :] if size else ''}"

    def analyze(self, words: Sequence[str]) -> dict:
        words = [normalize_token(word) for word in words]
        lexical, sources = zip(*(self.lexical(word) for word in words)) if words else ((), ())
        matrix = [[self.transition(a, b) for b in self.tags] for a in self.tags]
        start = [self.transition(START, t) for t in self.tags]
        size = range(len(self.tags))
        scores: list[list[float]] = []
        pointers: list[list[int]] = []
        forward: list[list[float]] = []
        for index, row in enumerate(lexical):
            if index == 0:
                scores.append([math.log(start[j] * row[j]) for j in size])
                pointers.append([-1] * len(self.tags))
                alpha = [start[j] * row[j] for j in size]
            else:
                last = scores[-1]
                best = [max(size, key=lambda i: last[i] + math.log(matrix[i][j])) for j in size]
                scores.append([last[best[j]] + math.log(matrix[best[j]][j] * row[j]) for j in size])
                pointers.append(best)
                alpha = [sum(forward[-1][i] * matrix[i][j] for i in size) * row[j] for j in size]
            total = sum(alpha) or 1.0
            forward.append([value / total for value in alpha])
        path: list[int] = []
        if scores:
            path = [max(size, key=lambda j: scores[-1][j])]
            for row in reversed(pointers[1:]):
                path.append(row[path[-1]])
            path.reverse()
        backward = [[1.0] * len(self.tags) for _ in lexical]
        for t in range(len(lexical) - 2, -1, -1):
            row = [sum(matrix[i][j] * lexical[t + 1][j] * backward[t + 1][j] for j in size) for i in size]
            total = sum(row) or 1.0
            backward[t] = [value / total for value in row]
        posterior = []
        for alpha_row, beta_row in zip(forward, backward):
            joint = [a * b for a, b in zip(alpha_row, beta_row)]
            total = sum(joint) or 1.0
            posterior.append([value / total for value in joint])
        return {
            "backward": backward,
            "posterior": posterior,
            "tags": self.tags,
            "words": list(words),
            "start": start,
            "transitions": matrix,
            "lexical": [list(row) for row in lexical],
            "sources": list(sources),
            "counts": [self.emissions.get(word, {}) for word in words],
            "tag_counts": [self.tag_counts[t] for t in self.tags],
            "log_scores": scores,
            "backpointers": pointers,
            "forward": forward,
            "path": path,
            "predicted": [self.tags[j] for j in path],
        }

    def predict(self, sentences):
        return [self.analyze(words)["predicted"] for words in sentences]

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        payload = [self.tags, self.transitions, self.emissions, self.tag_counts, self.suffixes]
        Path(path).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> HMMTagger:
        return cls(*json.loads(Path(path).read_text(encoding="utf-8")))

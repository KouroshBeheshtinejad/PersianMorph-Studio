"""Optional splitting of attached pronouns and copulas (PerDT multiword tokens).

The plain tokenizer keeps «خودم» as one token while the treebank annotates «خود» + «م».
This splitter is learned from the multiword token rows of the train split only; there are no
hand-written word lists. The weights ship as JSON, so using it needs no extra dependency.
It is off by default, which keeps the published tagger behaviour unchanged.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

from persianmorph.preprocessing.persian import InputToken, tokenize

ROOT_DIR = Path(__file__).resolve().parents[3]
RESOURCE = Path(__file__).resolve().parents[1] / "resources" / "clitics.json"
ZWNJ = "\u200c"


def candidate_cuts(word: str, suffixes: frozenset[str] | set[str]) -> list[int]:
    """Positions where the word could be cut so that the rest is a known clitic form."""
    if len(word) < 3 or not word.replace(ZWNJ, "").isalpha():
        return []
    return [cut for cut in range(1, len(word)) if word[cut:] in suffixes]


def _bucket(count: int) -> int:
    return 0 if count <= 0 else min(6, 1 + int(math.log10(count) * 2))


def cut_features(word: str, cut: int, whole_count: int, stem_count: int) -> list[str]:
    stem, suffix = word[:cut], word[cut:]
    stem_bare = stem.rstrip(ZWNJ)
    return [
        f"suffix={suffix}",
        f"whole={word}",
        f"stem={stem_bare}",
        f"stem_end={stem[-1]}|{suffix}",
        f"stem_end2={stem[-2:]}|{suffix}",
        f"whole_freq={_bucket(whole_count)}",
        f"stem_freq={_bucket(stem_count)}",
        f"freq={_bucket(whole_count)},{_bucket(stem_count)}|{suffix}",
        f"zwnj={stem.endswith(ZWNJ)}",
    ]


class CliticSplitter:
    def __init__(self, data: dict) -> None:
        self.suffixes = frozenset(data["suffixes"])
        self.whole = data["whole_counts"]
        self.words = data["word_counts"]
        self.weights = data["weights"]
        self.bias = data["bias"]
        self.threshold = data["threshold"]
        self.info = data.get("evaluation", {})

    def probability(self, word: str, cut: int) -> float:
        stem = word[:cut].rstrip(ZWNJ)
        features = cut_features(word, cut, self.whole.get(word, 0), self.words.get(stem, 0))
        score = self.bias + sum(self.weights.get(feature, 0.0) for feature in features)
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, score))))

    def cut(self, word: str) -> int | None:
        scored = [(self.probability(word, cut), cut) for cut in candidate_cuts(word, self.suffixes)]
        best = max(scored, default=(0.0, 0))
        return best[1] if best[0] > self.threshold else None

    def split(self, tokens: Sequence[InputToken]) -> list[InputToken]:
        """Split tokens in place of the text: surfaces and character offsets stay exact."""
        result: list[InputToken] = []
        for token in tokens:
            # Offsets are only safe to cut when normalization kept the length.
            cut = self.cut(token.normalized) if token.surface == token.surface.rstrip(ZWNJ) else None
            if cut is None or len(token.surface) != len(token.normalized):
                pieces = [(token.surface, token.normalized, token.start, token.end)]
            else:
                middle = token.start + cut
                pieces = [
                    (token.surface[:cut], token.normalized[:cut].rstrip(ZWNJ), token.start, middle),
                    (token.surface[cut:], token.normalized[cut:], middle, token.end),
                ]
            for surface, normalized, start, end in pieces:
                result.append(InputToken(len(result), surface, normalized, start, end))
        return result


@lru_cache(maxsize=1)
def load_splitter(path: str | Path = RESOURCE) -> CliticSplitter:
    return CliticSplitter(json.loads(Path(path).read_text(encoding="utf-8")))


def tokenize_with_clitics(text: str) -> list[InputToken]:
    return load_splitter().split(tokenize(text))

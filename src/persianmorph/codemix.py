"""Persian-English code-mixed text: mark foreign-looking tokens and score taggers on labelled words.

Nothing here changes a model's output. The flags only describe the input token.
"""

from __future__ import annotations

import re
from collections.abc import Container, Sequence

from persianmorph.preprocessing.persian import tokenize

_LATIN = re.compile("[A-Za-z]")


def is_latin(token: str) -> bool:
    return bool(_LATIN.search(token))


def describe(words: Sequence[str], vocabulary: Container[str] | None) -> list[dict]:
    """Per token: is it written in Latin script, and was it absent from the train split?"""
    return [
        {"latin": is_latin(word), "unseen": None if vocabulary is None else word not in vocabulary}
        for word in words
    ]


def align(tokens: Sequence[str], labelled: Sequence[str]) -> list[int | None]:
    """Position of each labelled word among the tokens, in text order.

    A word that the tokenizer splits into several tokens, or that cannot be found, gets None:
    it has no single predicted tag to compare with.
    """
    positions: list[int | None] = []
    cursor = 0
    for word in labelled:
        parts = [token.normalized for token in tokenize(word)]
        found = None
        if len(parts) == 1:
            found = next((i for i in range(cursor, len(tokens)) if tokens[i] == parts[0]), None)
        if found is not None:
            cursor = found + 1
        positions.append(found)
    return positions


def chunks(words: Sequence[str], limit: int = 100) -> list[list[str]]:
    """Split a long text after sentence punctuation so that no piece exceeds the limit."""
    pieces: list[list[str]] = []
    rest = list(words)
    while len(rest) > limit:
        cut = next((i + 1 for i in range(limit - 1, 0, -1) if rest[i] in {".", "!", "?", "؟", "؛"}), limit)
        pieces.append(rest[:cut])
        rest = rest[cut:]
    if rest:
        pieces.append(rest)
    return pieces

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from persianmorph.preprocessing.persian import normalize_token


def analyze_errors(
    sentences: Sequence[Sequence[str]],
    gold: Sequence[Sequence[str]],
    predicted: Sequence[Sequence[str]],
    *,
    model_id: str,
    known_words: set[str] | None = None,
    limit: int = 500,
) -> dict:
    if not (len(sentences) == len(gold) == len(predicted)):
        raise ValueError("Sentence, gold, and predicted collections must have equal length")
    confusions: Counter[tuple[str, str]] = Counter()
    examples: list[dict] = []
    unknown_tokens: Counter[str] = Counter()
    for sentence_index, (words, actual_tags, predicted_tags) in enumerate(zip(sentences, gold, predicted)):
        if not (len(words) == len(actual_tags) == len(predicted_tags)):
            raise ValueError(f"Word/tag alignment mismatch in sentence {sentence_index}")
        sentence_text = " ".join(words)
        for token_index, (word, actual, predicted_tag) in enumerate(zip(words, actual_tags, predicted_tags)):
            if actual == predicted_tag:
                if known_words is not None and normalize_token(word) not in known_words:
                    unknown_tokens[word] += 1
                continue
            confusions[(actual, predicted_tag)] += 1
            if known_words is not None and normalize_token(word) not in known_words:
                unknown_tokens[word] += 1
            if len(examples) < limit:
                examples.append(
                    {
                        "model_id": model_id,
                        "sentence_index": sentence_index,
                        "sentence": sentence_text,
                        "token_index": token_index,
                        "token": word,
                        "gold": actual,
                        "predicted": predicted_tag,
                    }
                )
    ranked = [
        {"gold": actual, "predicted": guess, "count": count} for (actual, guess), count in confusions.most_common()
    ]
    return {
        "model_id": model_id,
        "confusions": ranked,
        "examples": examples,
        "unknown_tokens": [{"token": token, "count": count} for token, count in unknown_tokens.most_common()],
    }

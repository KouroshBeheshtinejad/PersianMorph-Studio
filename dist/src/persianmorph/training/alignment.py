from __future__ import annotations

from collections.abc import Sequence


def aligned_chunks(
    tokenizer, words: Sequence[str], labels: Sequence[str] | None = None, *, max_length: int = 256
) -> list[dict[str, list[int]]]:
    """Split only between original words and supervise each word's first subword."""
    if labels is not None and len(words) != len(labels):
        raise ValueError("Word and label counts must match")
    capacity = max_length - tokenizer.num_special_tokens_to_add(pair=False)
    if capacity < 1:
        raise ValueError("max_length is too small for tokenizer special tokens")
    chunks: list[dict[str, list[int]]] = []
    start = 0
    while start < len(words):
        end = start
        pieces = 0
        while end < len(words):
            count = len(tokenizer.tokenize(words[end]))
            if count > capacity:
                raise ValueError(f"A single word exceeds the configured subword limit: {words[end]!r}")
            if end > start and pieces + count > capacity:
                break
            pieces += count
            end += 1
        current_words = list(words[start:end])
        encoding = tokenizer(current_words, is_split_into_words=True, add_special_tokens=True, truncation=False)
        word_ids = encoding.word_ids()
        aligned_labels = [-100] * len(encoding["input_ids"])
        if labels is not None:
            seen: set[int] = set()
            for subword_index, word_id in enumerate(word_ids):
                if word_id is not None and word_id not in seen:
                    aligned_labels[subword_index] = int(labels[start + word_id])
                    seen.add(word_id)
            if len(seen) != len(current_words):
                raise ValueError("Tokenizer alignment omitted one or more original words")
        chunk = {
            key: list(value)
            for key, value in encoding.items()
            if key in ("input_ids", "attention_mask", "token_type_ids")
        }
        chunk["labels"] = aligned_labels
        chunk["word_start"] = [start]
        chunk["word_end"] = [end]
        chunks.append(chunk)
        start = end
    return chunks

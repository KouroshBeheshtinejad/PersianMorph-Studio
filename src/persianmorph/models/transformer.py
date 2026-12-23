from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from persianmorph.training.alignment import aligned_chunks


class TransformerTagger:
    model_id = "transformer"

    def __init__(self, tokenizer, model, *, max_length: int = 256) -> None:
        self.tokenizer = tokenizer
        self.model = model
        self.max_length = max_length

    @classmethod
    def load(cls, path: str | Path, *, max_length: int = 256) -> TransformerTagger:
        try:
            import torch
            from transformers import AutoModelForTokenClassification, AutoTokenizer
        except ImportError as error:
            raise RuntimeError("Transformer inference requires the optional 'transformer' dependencies") from error
        model_path = Path(path)
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, use_fast=True)
        if not tokenizer.is_fast:
            raise RuntimeError("Transformer inference requires a fast tokenizer for exact word alignment")
        model = AutoModelForTokenClassification.from_pretrained(model_path, local_files_only=True)
        model.to(torch.device("cpu"))
        model.eval()
        return cls(tokenizer, model, max_length=max_length)

    def predict(self, sentences: Sequence[Sequence[str]]) -> list[list[str]]:
        return [result["predictions"] for result in self.predict_with_trace(sentences)]

    def predict_one_with_trace(self, words: Sequence[str]) -> dict:
        return self.predict_with_trace([words])[0]

    def predict_with_trace(self, sentences: Sequence[Sequence[str]]) -> list[dict]:
        try:
            import torch
        except ImportError as error:
            raise RuntimeError("Transformer inference requires PyTorch") from error
        results: list[dict] = []
        label_names = {int(key): value for key, value in self.model.config.id2label.items()}
        for words in sentences:
            predicted: list[str] = []
            alignments: list[dict] = []
            distributions: list[dict[str, float]] = []
            chunk_tokens: list[list[str]] = []
            chunks = aligned_chunks(self.tokenizer, words, max_length=self.max_length)
            for chunk in chunks:
                start = chunk.pop("word_start")[0]
                end = chunk.pop("word_end")[0]
                encoding = self.tokenizer(
                    words[start:end],
                    is_split_into_words=True,
                    add_special_tokens=True,
                    truncation=False,
                    return_tensors="pt",
                )
                word_ids = encoding.word_ids()
                input_ids = encoding["input_ids"][0].tolist()
                tokens = self.tokenizer.convert_ids_to_tokens(input_ids)
                inputs = {
                    key: value
                    for key, value in encoding.items()
                    if key in ("input_ids", "attention_mask", "token_type_ids")
                }
                with torch.inference_mode():
                    logits = self.model(**inputs).logits[0]
                probabilities = torch.softmax(logits, dim=-1)
                word_positions: dict[int, list[int]] = {}
                for token_index, word_id in enumerate(word_ids):
                    if word_id is not None:
                        word_positions.setdefault(word_id, []).append(token_index)
                if set(word_positions) != set(range(end - start)):
                    raise RuntimeError("Transformer output did not align to every original word")
                for local_word_index in range(end - start):
                    positions = word_positions[local_word_index]
                    first_position = positions[0]
                    label_distribution = {
                        label_names[label_id]: float(score)
                        for label_id, score in enumerate(probabilities[first_position].tolist())
                    }
                    predicted_id = max(label_distribution, key=label_distribution.get)
                    predicted.append(predicted_id)
                    distributions.append(label_distribution)
                    alignments.append(
                        {
                            "word_index": start + local_word_index,
                            "word": words[start + local_word_index],
                            "subword_indices": positions,
                            "subword_tokens": [tokens[position] for position in positions],
                            "first_subword_index": first_position,
                        }
                    )
                chunk_tokens.append(tokens)
            if len(predicted) != len(words) or len(alignments) != len(words) or len(distributions) != len(words):
                raise RuntimeError("Transformer returned a different number of rows than input words")
            if [alignment["word_index"] for alignment in alignments] != list(range(len(words))):
                raise RuntimeError("Transformer word-to-subword reconstruction is not one-to-one")
            results.append(
                {
                    "predictions": predicted,
                    "subword_tokens": chunk_tokens,
                    "word_to_subword_alignment": alignments,
                    "per_word_distributions": distributions,
                    "score_type": "first-subword softmax model distribution; not calibrated correctness probability",
                }
            )
        return results

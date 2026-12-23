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
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        model = AutoModelForTokenClassification.from_pretrained(model_path, local_files_only=True)
        model.to(torch.device("cpu"))
        model.eval()
        return cls(tokenizer, model, max_length=max_length)

    def predict(self, sentences: Sequence[Sequence[str]]) -> list[list[str]]:
        try:
            import torch
        except ImportError as error:
            raise RuntimeError("Transformer inference requires PyTorch") from error
        result: list[list[str]] = []
        label_names = self.model.config.id2label
        for words in sentences:
            predicted: list[str] = []
            chunks = aligned_chunks(self.tokenizer, words, max_length=self.max_length)
            for chunk in chunks:
                start = chunk.pop("word_start")[0]
                end = chunk.pop("word_end")[0]
                word_ids = self.tokenizer(
                    words[start:end], is_split_into_words=True, add_special_tokens=True, truncation=False
                ).word_ids()
                inputs = {
                    key: torch.tensor([value], dtype=torch.long) for key, value in chunk.items() if key != "labels"
                }
                with torch.inference_mode():
                    logits = self.model(**inputs).logits[0]
                seen: set[int] = set()
                for token_index, word_id in enumerate(word_ids):
                    if word_id is None or word_id in seen:
                        continue
                    seen.add(word_id)
                    label_id = int(logits[token_index].argmax().item())
                    predicted.append(label_names.get(label_id, label_names.get(str(label_id), "X")))
                if len(seen) != end - start:
                    raise RuntimeError("Transformer output did not align to all original words")
            if len(predicted) != len(words):
                raise RuntimeError("Transformer returned a different number of labels than input words")
            result.append(predicted)
        return result

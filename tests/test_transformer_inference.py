import sys
import unittest
from contextlib import nullcontext
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from persianmorph.models.transformer import TransformerTagger


class FakeTensor:
    def __init__(self, value):
        self.value = value

    def __getitem__(self, index):
        return FakeTensor(self.value[index])

    def tolist(self):
        return self.value


class FakeEncoding(dict):
    def __init__(self, input_ids, word_ids, *, tensor=False):
        if tensor:
            input_ids = FakeTensor([input_ids])
            attention_mask = FakeTensor([[1] * len(input_ids.value[0])])
        else:
            attention_mask = [1] * len(input_ids)
        super().__init__(input_ids=input_ids, attention_mask=attention_mask)
        self._word_ids = word_ids

    def word_ids(self):
        return self._word_ids


class FakeTokenizer:
    is_fast = True

    def num_special_tokens_to_add(self, pair=False):
        return 2

    def tokenize(self, word):
        return [word[:2], word[2:]] if len(word) > 2 else [word]

    def __call__(self, words, *, is_split_into_words, add_special_tokens, truncation, return_tensors=None):
        ids = [101]
        mapping = [None]
        self._token_values = {101: "[CLS]", 102: "[SEP]"}
        next_id = 200
        for word_index, word in enumerate(words):
            for piece in self.tokenize(word):
                ids.append(next_id)
                self._token_values[next_id] = piece
                next_id += 1
                mapping.append(word_index)
        ids.append(102)
        mapping.append(None)
        return FakeEncoding(ids, mapping, tensor=return_tensors == "pt")

    def convert_ids_to_tokens(self, ids):
        return [self._token_values[token_id] for token_id in ids]


class FakeModel:
    config = SimpleNamespace(id2label={0: "NOUN", 1: "VERB"})

    def __call__(self, **inputs):
        input_ids = inputs["input_ids"].tolist()[0]
        rows = [[0.1, 0.9] if token_id != 101 else [0.8, 0.2] for token_id in input_ids]
        return SimpleNamespace(logits=FakeTensor([rows]))


class FakeTorch:
    long = int

    @staticmethod
    def inference_mode():
        return nullcontext()

    @staticmethod
    def softmax(logits, dim=-1):
        import math

        rows = logits.tolist()
        probabilities = []
        for row in rows:
            exponents = [math.exp(value) for value in row]
            total = sum(exponents)
            probabilities.append([value / total for value in exponents])
        return FakeTensor(probabilities)


class TransformerInferenceTests(unittest.TestCase):
    def test_subwords_and_multiple_chunks_reconstruct_one_prediction_per_word(self):
        tokenizer = FakeTokenizer()
        model = TransformerTagger(tokenizer, FakeModel(), max_length=4)
        with patch.dict(sys.modules, {"torch": FakeTorch}):
            result = model.predict_one_with_trace(["کتاب", "رفتم"])
        self.assertEqual(result["predictions"], ["VERB", "VERB"])
        self.assertEqual(len(result["word_to_subword_alignment"]), 2)
        self.assertEqual(len(result["subword_tokens"]), 2)
        self.assertEqual(result["word_to_subword_alignment"][0]["subword_tokens"], ["کت", "اب"])
        self.assertEqual(result["word_to_subword_alignment"][1]["word_index"], 1)
        self.assertTrue(
            all(abs(sum(distribution.values()) - 1) < 1e-6 for distribution in result["per_word_distributions"])
        )

    def test_predict_preserves_sentence_and_word_counts(self):
        model = TransformerTagger(FakeTokenizer(), FakeModel(), max_length=8)
        with patch.dict(sys.modules, {"torch": FakeTorch}):
            predictions = model.predict([["کتاب"], ["رفتم", "خانه"]])
        self.assertEqual([len(sentence) for sentence in predictions], [1, 2])


@unittest.skipUnless(
    all(find_spec(name) for name in ("torch", "transformers", "safetensors"))
    and (Path(__file__).resolve().parents[1] / "artifacts" / "PersianMorph-Transformer").is_dir(),
    "Requires the locally imported Transformer artifact and optional CPU runtime.",
)
class ImportedArtifactSmokeTests(unittest.TestCase):
    def test_imported_model_loads_locally_and_returns_one_tag_per_word(self):
        artifact = Path(__file__).resolve().parents[1] / "artifacts" / "PersianMorph-Transformer"
        tagger = TransformerTagger.load(artifact, max_length=32)
        result = tagger.predict_one_with_trace(["من", "به", "خانه", "رفتم"])
        self.assertEqual(len(result["predictions"]), 4)
        self.assertEqual(len(result["word_to_subword_alignment"]), 4)
        self.assertEqual(len(result["per_word_distributions"]), 4)
        self.assertIn("NOUN", tagger.model.config.id2label.values())


if __name__ == "__main__":
    unittest.main()

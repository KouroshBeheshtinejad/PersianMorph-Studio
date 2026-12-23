import unittest

from persianmorph.training.alignment import aligned_chunks


class FakeEncoding(dict):
    def __init__(self, input_ids, attention_mask, word_ids):
        super().__init__(input_ids=input_ids, attention_mask=attention_mask)
        self._word_ids = word_ids

    def word_ids(self):
        return self._word_ids


class FakeTokenizer:
    def num_special_tokens_to_add(self, pair=False):
        return 2

    def tokenize(self, word):
        return list(word)

    def __call__(self, words, *, is_split_into_words, add_special_tokens, truncation):
        ids = [101]
        mapping = [None]
        for word_index, word in enumerate(words):
            for char in word:
                ids.append(ord(char))
                mapping.append(word_index)
        ids.append(102)
        mapping.append(None)
        return FakeEncoding(ids, [1] * len(ids), mapping)


class TransformerAlignmentTests(unittest.TestCase):
    def test_supervises_only_first_subword_and_keeps_each_original_word(self):
        chunks = aligned_chunks(FakeTokenizer(), ["abc", "de"], [2, 3], max_length=5)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0]["labels"], [-100, 2, -100, -100, -100])
        self.assertEqual(chunks[1]["labels"], [-100, 3, -100, -100])
        self.assertEqual((chunks[0]["word_start"][0], chunks[0]["word_end"][0]), (0, 1))
        self.assertEqual((chunks[1]["word_start"][0], chunks[1]["word_end"][0]), (1, 2))

    def test_rejects_misaligned_labels(self):
        with self.assertRaisesRegex(ValueError, "counts must match"):
            aligned_chunks(FakeTokenizer(), ["word"], [1, 2])


if __name__ == "__main__":
    unittest.main()

import unittest

from persianmorph.data.conllu import iter_conllu


class ConlluParsingTests(unittest.TestCase):
    def test_multiword_tokens_and_empty_nodes_are_not_words(self):
        source = [
            "# sent_id = sample-1\n",
            "1-2\tمی‌روم	_	_	_	_	_	_	_	_\n",
            "1\tمی	می	AUX	_	_	2	aux\t_	_\n",
            "2\tروم\tرفت\tVERB\t_	Tense=Pres\t0\troot\t_	_\n",
            "2.1\tکه\tکه\tSCONJ\t_	_	_\t_\t_\t_\n",
            "\n",
        ]
        sentence = next(iter_conllu(source))
        self.assertEqual([token.form for token in sentence.words], ["می", "روم"])
        self.assertEqual(sentence.rows[0].token_id, "1-2")
        self.assertTrue(sentence.rows[0].is_multiword_token)
        self.assertTrue(sentence.rows[3].is_empty_node)

    def test_rejects_malformed_column_count(self):
        with self.assertRaisesRegex(ValueError, "expected 10"):
            list(iter_conllu(["1\tword\t_\tNOUN\n"], source="fixture.conllu"))


if __name__ == "__main__":
    unittest.main()

"""Challenge-set integrity and the tokenization/classification separation."""

from pathlib import Path

import pytest

from persianmorph.data.conllu import iter_conllu, read_conllu
from persianmorph.evaluation.detailed import (
    evaluate_classification,
    evaluate_end_to_end,
    evaluate_tokenization,
    from_conllu,
    load_challenge,
)
from persianmorph.preprocessing.persian import normalize_text, tokenize

ROOT = Path(__file__).resolve().parents[1]
CHALLENGE = ROOT / "data" / "challenge" / "persian_upos_challenge.jsonl"


class AllNoun:
    def predict(self, sentences):
        return [["NOUN"] * len(words) for words in sentences]


def test_challenge_set_is_large_unique_and_aligned():
    gold = load_challenge(CHALLENGE)
    assert len(gold) >= 100
    assert len({sentence.id for sentence in gold}) == len(gold)
    assert len({sentence.text for sentence in gold}) == len(gold)
    assert len({sentence.category for sentence in gold}) == 10
    report = evaluate_tokenization(gold)
    assert report["unmatched_gold_tokens"] == 0 and report["live_tokens"] == report["gold_tokens"]


def test_challenge_sentences_do_not_occur_in_the_corpus():
    splits = sorted((ROOT / "data" / "raw").glob("fa_perdt-ud-*.txt"))
    if not splits:
        pytest.skip("official corpus is not downloaded")

    def key(text):
        return "".join(ch for ch in normalize_text(text) if ch.isalnum())

    seen = {key(sentence.text or "") for path in splits for sentence in read_conllu(path)}
    assert not [sentence.id for sentence in load_challenge(CHALLENGE) if key(sentence.text) in seen]


def test_unaligned_tokens_stay_in_the_denominator():
    lines = [
        "# text = خودم رفتم",
        "1-2\tخودم\t_\t_\t_\t_\t_\t_\t_\t_",
        "1\tخود\t_\tPRON\t_\t_\t_\t_\t_\t_",
        "2\tم\t_\tPRON\t_\t_\t_\t_\t_\t_",
        "3\tرفتم\t_\tVERB\t_\t_\t_\t_\t_\t_",
        "",
    ]
    gold = from_conllu(list(iter_conllu(lines)))
    tokens = evaluate_tokenization(gold)
    assert tokens["unmatched_by_reason"] == {"multiword_token_split_in_treebank": 2}
    result = evaluate_end_to_end(AllNoun(), gold)
    assert result["gold_tokens"] == 3 and result["unaligned_gold_tokens"] == 2 and result["accuracy"] == 0
    scores, _ = evaluate_classification(AllNoun(), gold, ["NOUN", "PRON", "VERB"])
    assert scores["tokens"] == 3 and scores["class_errors"]["PRON"]["errors"] == 2
    assert scores["focus_confusions"]["PRON->NOUN"]["count"] == 2


def test_model_input_matches_live_normalization():
    gold = load_challenge(CHALLENGE)
    for sentence in gold:
        assert sentence.words == [token.normalized for token in tokenize(sentence.text)]

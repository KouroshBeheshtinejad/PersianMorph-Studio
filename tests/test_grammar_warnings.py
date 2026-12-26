import pytest

from persianmorph.classic.book import agreement, grammar_check


@pytest.mark.parametrize(
    ("words", "tags", "kinds"),
    [
        ("ما به خانه رفت .", "PRON ADP NOUN VERB PUNCT", ["agreement"]),
        ("من رفتی .", "PRON VERB PUNCT", ["agreement"]),
        ("من به", "PRON ADP", ["incomplete", "noverb"]),
        ("من کتاب خریدم .", "PRON NOUN VERB PUNCT", []),
        ("کتاب خریدم .", "NOUN VERB PUNCT", []),
        ("من خواهم رفت .", "PRON AUX VERB PUNCT", []),
        ("ما رفتیم .", "PRON VERB PUNCT", []),
    ],
)
def test_grammar_warnings(words, tags, kinds):
    assert [issue["kind"] for issue in grammar_check(words.split(), tags.split())] == kinds


def test_future_person_comes_from_the_auxiliary():
    result = agreement("من خواهم رفت".split(), "PRON AUX VERB".split())
    assert result["clashes"] == []

"""Number tokenization and regression coverage for the live tokenizer."""

import pytest

from persianmorph.preprocessing.persian import tokenize

ZWNJ = "\u200c"


def pairs(text):
    return [(token.surface, token.normalized) for token in tokenize(text)]


@pytest.mark.parametrize(
    ("text", "normalized"),
    [
        ("۱٬۲۵۰", "1250"),
        ("۱,۲۵۰", "1250"),
        ("1,250", "1250"),
        ("١٬٢٥٠", "1250"),
        ("۱٬۲۵۰٬۰۰۰", "1250000"),
        ("۳۵٫۷", "35.7"),
        ("35.7", "35.7"),
        ("۱۲۵۰", "1250"),
        ("۱٬۲۵۰٫۵", "1250.5"),
        ("1.2.15", "1.2.15"),
    ],
)
def test_number_is_one_token_with_exact_surface(text, normalized):
    assert pairs(text) == [(text, normalized)]


@pytest.mark.parametrize(
    ("text", "surfaces"),
    [
        ("۱, ۲, ۳", ["۱", ",", "۲", ",", "۳"]),
        ("۱۲۵۰.", ["۱۲۵۰", "."]),
        ("(۱٬۲۵۰)،", ["(", "۱٬۲۵۰", ")", "،"]),
        ("۱،۲۵۰", ["۱", "،", "۲۵۰"]),  # the Persian comma is punctuation, not a digit separator
        ("1,25", ["1", ",", "25"]),
        ("1,2500", ["1", ",", "2500"]),
        ("۳۵٫۷٪", ["۳۵٫۷", "٪"]),
        ("1,250تومان", ["1,250", "تومان"]),
        ("CoRoT-7b", ["CoRoT", "-", "7b"]),
    ],
)
def test_neighbouring_punctuation_is_not_merged(text, surfaces):
    assert [token.surface for token in tokenize(text)] == surfaces


def test_offsets_point_at_the_original_text():
    text = "قیمت آن ۱٬۲۵۰ تومان و دمای آن ۳۵٫۷ درجه است."
    tokens = tokenize(text)
    assert all(text[token.start : token.end] == token.surface for token in tokens)
    assert [token.index for token in tokens] == list(range(len(tokens)))


@pytest.mark.parametrize(
    "word",
    [
        "احتمالاً",
        "نسبتاً",
        "دادهٔ",
        "دانشجویِ",
        f"پیچیده{ZWNJ}تر",
        f"می{ZWNJ}دانم",
        f"نمی{ZWNJ}داند",
    ],
)
def test_words_stay_whole(word):
    assert [token.surface for token in tokenize(f"او {word} گفت.")] == ["او", word, "گفت", "."]


def test_stray_zwnj_never_becomes_a_token():
    assert pairs(f"خانه{ZWNJ} {ZWNJ} گفت{ZWNJ}{ZWNJ}وگو") == [
        (f"خانه{ZWNJ}", "خانه"),
        (f"گفت{ZWNJ}{ZWNJ}وگو", f"گفت{ZWNJ}وگو"),
    ]

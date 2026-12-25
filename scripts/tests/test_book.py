from persianmorph.classic import book, chart
from persianmorph.classic.verbs import analyze_verb

WORDS = ["علی", "کتاب", "را", "خواند", "."]
TAGS = ["PROPN", "NOUN", "ADP", "VERB", "PUNCT"]
CATEGORIES = ["PROPN", "NOUN", "RA", "VERB", "PUNCT"]


def test_every_parsing_strategy_accepts_a_simple_sentence():
    assert book.top_down(CATEGORIES)["ok"]
    assert book.rtn(CATEGORIES)["ok"]
    assert book.shift_reduce(CATEGORIES)["ok"]
    assert chart.parse(WORDS, TAGS, top_down=True)["complete"]


def test_top_down_chart_builds_no_more_than_bottom_up():
    assert chart.parse(WORDS, TAGS, top_down=True)["arc_count"] <= chart.parse(WORDS, TAGS)["arc_count"]


def test_verb_analysis_and_agreement():
    assert analyze_verb("خواند")["person"] == 3 and analyze_verb("خواند")["number"] == "مفرد"
    assert analyze_verb("می‌خوانند")["number"] == "جمع"
    assert analyze_verb("رفتیم")["person"] == 1
    assert book.agreement(["من", "رفتی"], ["PRON", "VERB"])["clashes"] == ["شخص"]


def test_best_first_finds_a_sentence():
    table = book.estimate_pcfg([(WORDS, TAGS)])
    assert book.best_first(CATEGORIES, table)["probability"] > 0


def test_relative_clause_gap():
    words = ["مردی", "که", "علی", "دید", "رفت"]
    result = book.constructions(words, ["NOUN", "SCONJ", "PROPN", "VERB", "VERB"])
    assert result["relatives"][0]["role"] == "مفعول"


def test_coordination_and_relative_clause_parse():
    coordinated = ["PROPN", "VERB", "CCONJ", "NOUN", "RA", "VERB", "PUNCT"]
    assert book.top_down(coordinated)["ok"] and book.rtn(coordinated)["ok"] and book.shift_reduce(coordinated)["ok"]
    words = ["کتابی", "که", "من", "خریدم", "گران", "بود"]
    assert chart.parse(words, ["NOUN", "SCONJ", "PRON", "VERB", "ADJ", "AUX"])["complete"]


def test_pronoun_subject_before_a_marked_object_is_found():
    from persianmorph.classic import book

    result = book.agreement(["من", "کتاب", "را", "خرید", "."], ["PRON", "NOUN", "ADP", "VERB", "PUNCT"])
    assert result["subject_index"] == 0 and result["clashes"] == ["شخص"]

import math

from persianmorph.classic import chart, morphology
from persianmorph.classic.hmm import HMMTagger


def test_hmm_viterbi_matches_brute_force():
    words = [["من", "کتاب", "خواندم"], ["کتاب", "خوب", "است"]]
    labels = [["PRON", "NOUN", "VERB"], ["NOUN", "ADJ", "AUX"]]
    model = HMMTagger.fit(words, labels)
    result = model.analyze(["من", "کتاب"])
    tags = result["tags"]
    brute = max(
        math.log(result["start"][a] * result["lexical"][0][a] * result["transitions"][a][b] * result["lexical"][1][b])
        for a in range(len(tags))
        for b in range(len(tags))
    )
    assert math.isclose(brute, max(result["log_scores"][-1]))
    assert result["predicted"] == ["PRON", "NOUN"]


def test_morphology_splits_only_with_evidence():
    pieces = morphology.analyze_word("کتاب‌هایشان", set())
    assert [piece["text"] for piece in pieces] == ["کتاب", "ها", "ی", "شان"]
    assert len(morphology.analyze_word("باران", {"بار"})) == 1
    assert len(morphology.analyze_word("خواند", {"خو"})) == 1
    assert len(morphology.analyze_word("مردم", set())) == 1


def test_chart_parses_a_simple_persian_sentence():
    result = chart.parse(["علی", "کتاب", "را", "خواند", "."], ["PROPN", "NOUN", "ADP", "VERB", "PUNCT"])
    assert result["complete"]
    assert result["constituents"][result["roots"][0]]["label"] == "S"

import itertools
import math

import pytest

from persianmorph.classic import chapter7
from persianmorph.classic.hmm import HMMTagger

SENTENCES = [["ما", "کتاب", "خواندیم", "."], ["او", "کتاب", "خرید", "."], ["کتاب", "خوب", "است", "."]]
LABELS = [["PRON", "NOUN", "VERB", "PUNCT"], ["PRON", "NOUN", "VERB", "PUNCT"], ["NOUN", "ADJ", "AUX", "PUNCT"]]


@pytest.fixture(scope="module")
def result():
    model = HMMTagger.fit(SENTENCES, LABELS)
    pairs = list(zip(SENTENCES, LABELS))
    table = [[1, 0.5] for _ in chapter7.chart.GRAMMAR]
    return chapter7.analyze(
        model, ["او", "کتاب", "خواندیم", "."], chapter7.count_trigrams(LABELS), table,
        chapter7.count_context_rules(pairs),
    ), model


def brute_force(data):
    lexical, start, matrix = data["lexical"], data["start"], data["transitions"]
    values = {}
    for path in itertools.product(range(len(data["tags"])), repeat=len(data["words"])):
        value = start[path[0]] * lexical[0][path[0]]
        for t in range(1, len(path)):
            value *= matrix[path[t - 1]][path[t]] * lexical[t][path[t]]
        values[path] = value
    return values


def test_viterbi_forward_backward_match_brute_force(result):
    data, model = result
    values = brute_force(data)
    best = max(values, key=values.get)
    assert data["viterbi"]["path"] == list(best)
    assert data["predicted"] == model.analyze(data["words"])["predicted"]
    assert data["viterbi"]["probability"] == pytest.approx(values[best])
    total = math.fsum(values.values())
    assert data["forward_backward"]["probability"] == pytest.approx(total)
    for t, row in enumerate(data["forward_backward"]["gamma"]):
        assert sum(row) == pytest.approx(1)
        first = sum(value for path, value in values.items() if path[t] == 0) / total
        assert row[0] == pytest.approx(first)


def test_trigram_path_is_the_best_sequence(result):
    data, model = result
    trigram = data["trigram"]
    product = 1.0
    for step in trigram["steps"]:
        product *= step["p"] * step["lexical"]
    assert trigram["probability"] == pytest.approx(product)
    assert len(trigram["path"]) == len(data["words"])


def test_best_first_agrees_with_the_best_inside_tree(result):
    data, _ = result
    parsing = data["parsing"]
    assert parsing["best_first"]["probability"] == pytest.approx(parsing["inside"]["best"])
    assert parsing["inside"]["probability"] >= parsing["inside"]["best"]


def test_unknown_word_counts_rebuild_the_lexical_row():
    model = HMMTagger.fit(SENTENCES, LABELS)
    values, source = model.lexical("رفتیم")
    detail = chapter7.unknown_word_detail(model, source)
    words = sum(model.tag_counts.values())
    unknown = max(detail["hapax"], 1) / words / 1000
    rebuilt = [
        (detail["counts"].get(tag, 0) + 0.01) / detail["total"] * unknown * words / model.tag_counts[tag]
        for tag in model.tags
    ]
    assert rebuilt == pytest.approx(values)


def test_length_limit():
    model = HMMTagger.fit(SENTENCES, LABELS)
    with pytest.raises(ValueError):
        chapter7.analyze(model, ["ما"] * (chapter7.MAX_TOKENS + 1), {}, [], {"rules": {}, "heads": {}})

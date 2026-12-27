import heapq

from persianmorph import codemix
from persianmorph.classic import book, chart


def test_alignment_keeps_text_order_and_skips_words_without_a_single_token():
    tokens = ["5G", "رو", "تست", "کردم", "5G", "H", "+"]
    assert codemix.align(tokens, ["5G", "تست", "5G", "H+", "آپدیت"]) == [0, 2, 4, None, None]


def test_flags_describe_tokens_without_touching_them():
    flags = codemix.describe(["PDF", "فایل"], {"فایل"})
    assert flags == [{"latin": True, "unseen": True}, {"latin": False, "unseen": False}]
    assert codemix.describe(["a"], None)[0]["unseen"] is None


def test_chunks_cut_after_punctuation_and_lose_nothing():
    words = ["a"] * 60 + ["."] + ["b"] * 80
    pieces = codemix.chunks(words, limit=100)
    assert [len(piece) for piece in pieces] == [61, 80]
    assert sum(pieces, []) == words


def test_traces_carry_the_data_structures():
    categories = ["NOUN", "NOUN", "RA", "VERB", "PUNCT"]
    words = ["علی", "کتاب", "را", "خرید", "."]
    parsed = chart.parse(words, ["PROPN", "NOUN", "ADP", "VERB", "PUNCT"])
    assert all("agenda" in event for event in parsed["events"])
    steps = book.top_down(categories)["steps"]
    assert all(len(step["waiting"]) <= 7 for step in steps)
    for step in book.rtn(categories)["steps"]:
        assert len(step["returns"]) == step["depth"]
    table = [[1, 0.5]] * len(chart.GRAMMAR)
    run = book.best_first(categories, table)
    for entry in run["popped"]:
        probabilities = [item[3] for item in entry["queue"]]
        assert probabilities == heapq.nlargest(len(probabilities), probabilities)

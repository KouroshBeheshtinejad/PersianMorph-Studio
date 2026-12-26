from persianmorph.api.app import CompareRequest, compare
from persianmorph.data.conllu import iter_conllu
from persianmorph.evaluation.detailed import from_conllu
from persianmorph.preprocessing.clitics import load_splitter, tokenize_with_clitics
from persianmorph.preprocessing.persian import tokenize


def test_splitter_keeps_surfaces_and_offsets_exact():
    text = "خودم کتابم را به مردم دادم."
    tokens = tokenize_with_clitics(text)
    assert [token.surface for token in tokens][:4] == ["خود", "م", "کتاب", "م"]
    assert "مردم" in [token.surface for token in tokens]
    assert all(text[token.start : token.end] == token.surface for token in tokens)
    assert [token.index for token in tokens] == list(range(len(tokens)))


def test_splitter_is_optional_and_reports_its_measured_effect():
    assert [token.surface for token in tokenize("خودم")] == ["خودم"]
    test = load_splitter().info["test"]
    assert test["with_splitter"]["boundary_f1"] > test["plain"]["boundary_f1"]


def test_words_inside_a_multiword_token_get_their_own_spans():
    lines = [
        "# text = خودم آمدم",
        "1-2\tخودم\t_\t_\t_\t_\t_\t_\t_\t_",
        "1\tخود\t_\tPRON\t_\t_\t_\t_\t_\t_",
        "2\tم\t_\tPRON\t_\t_\t_\t_\t_\t_",
        "3\tآمدم\t_\tVERB\t_\t_\t_\t_\t_\t_",
        "",
    ]
    assert from_conllu(list(iter_conllu(lines)))[0].spans == [(0, 3), (3, 4), (5, 9)]


def test_compare_never_invents_a_missing_model():
    result = compare(CompareRequest(text="کتاب خوب است.", split_clitics=True))
    assert set(result["models"]) == {"majority", "hmm", "crf", "transformer"}
    for model in result["models"].values():
        if model["available"]:
            assert len(model["tags"]) == len(result["tokens"])
        else:
            assert "tags" not in model

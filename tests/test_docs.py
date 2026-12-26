from pathlib import Path

from persianmorph.classic.book import TD_GRAMMAR
from persianmorph.classic.chart import GRAMMAR
from scripts.export_site_data import build_docs

ROOT = Path(__file__).resolve().parents[1]


def test_grammar_document_lists_every_rule_in_the_code():
    text = (ROOT / "docs" / "GRAMMAR_FA.md").read_text(encoding="utf-8")
    missing = [f"{left} → {' '.join(right)}" for left, right in GRAMMAR if f"`{left} → {' '.join(right)}`" not in text]
    missing += [" ".join(option) for options in TD_GRAMMAR.values() for option in options
                if option and f"`{' '.join(option)}`" not in text]
    assert not missing


def test_export_embeds_both_documents_and_the_rules():
    docs = build_docs()
    assert [page["id"] for page in docs["pages"]] == ["project", "grammar"]
    assert all(page["markdown"].startswith("# ") for page in docs["pages"])
    assert len(docs["rules"]) == len(GRAMMAR)

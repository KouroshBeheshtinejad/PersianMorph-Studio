"""Compare the project's taggers with the word labels of the PERCEPT code-mixed corpus.

Get the corpus yourself (it states no license, so it is not copied into this project):
    git clone https://github.com/kalhorghazal/PERCEPT
    pip install openpyxl
    python scripts/evaluate_codemix.py --data PERCEPT/Data/PERCEPT.xlsx

PERCEPT labels only the code-mixed words, and the labels were produced by Gemini (the paper checks a
sample by hand). The figures are therefore agreement with those labels, not gold accuracy.
Only aggregate counts are written; no text from the corpus is stored.
"""

from __future__ import annotations

import argparse
import ast
import json
from collections import Counter
from pathlib import Path

from persianmorph import codemix
from persianmorph.api.app import _compare_one, load_hmm, model_status
from persianmorph.preprocessing.persian import tokenize

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("majority", "hmm", "crf", "transformer")
GROUPS = ("all", "latin", "persian_script", "seen", "unseen")


def read_rows(path: Path):
    try:
        import openpyxl
    except ImportError as error:
        raise SystemExit("Install openpyxl to read the corpus: pip install openpyxl") from error
    rows = openpyxl.load_workbook(path, read_only=True).active.iter_rows(values_only=True)
    header = list(next(rows))
    text, labels = header.index("Text"), header.index("Result")
    for row in rows:
        yield str(row[text]).replace("\\n", " "), ast.literal_eval(row[labels])


def available(model_id: str) -> bool:
    return model_id == "hmm" or model_status(model_id)["inference_available"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "reports" / "codemix_percept.json")
    args = parser.parse_args()
    vocabulary = load_hmm().emissions
    models = [model_id for model_id in MODELS if available(model_id)]
    hits = {model_id: Counter() for model_id in models}
    confusions = {model_id: Counter() for model_id in models}
    support: Counter[str] = Counter()
    gold_tags: Counter[str] = Counter()
    texts = labelled = skipped = 0
    for text, labels in read_rows(args.data):
        texts += 1
        words = [token.normalized for token in tokenize(text)]
        positions = codemix.align(words, [str(item["word"]) for item in labels])
        labelled += len(labels)
        skipped += positions.count(None)
        pairs = [(at, item["upos"]) for at, item in zip(positions, labels) if at is not None]
        if not pairs:
            continue
        groups = {
            at: ("all", "latin" if codemix.is_latin(words[at]) else "persian_script",
                 "seen" if words[at] in vocabulary else "unseen")
            for at, _ in pairs
        }
        for at, gold in pairs:
            support.update(groups[at])
            gold_tags[gold] += 1
        for model_id in models:
            tags = [tag for piece in codemix.chunks(words) for tag in _compare_one(model_id, piece)["tags"]]
            for at, gold in pairs:
                if tags[at] == gold:
                    hits[model_id].update(groups[at])
                else:
                    confusions[model_id][f"{gold} {tags[at]}"] += 1
        if texts % 1000 == 0:
            print(f"{texts} texts")
    report = {
        "corpus": "PERCEPT (Kalhor et al., AACL-SRW 2026)",
        "label_source": "Gemini annotation; agreement, not gold accuracy",
        "texts": texts,
        "labelled_words": labelled,
        "scored_words": support["all"],
        "skipped_words": skipped,
        "support": {group: support[group] for group in GROUPS},
        "gold_tags": dict(gold_tags.most_common()),
        "agreement": {
            model_id: {group: hits[model_id][group] / support[group] for group in GROUPS if support[group]}
            for model_id in models
        },
        "confusions": {
            model_id: [[*pair.split(), count] for pair, count in confusions[model_id].most_common(6)]
            for model_id in models
        },
        "missing_models": [model_id for model_id in MODELS if model_id not in models],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

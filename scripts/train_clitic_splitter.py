"""Learn the clitic splitter from PerDT train, choose its settings on dev, report once on test.

Only the small splitter is fitted here. The taggers are loaded as they are and are not retrained.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

from persianmorph.data.conllu import read_conllu
from persianmorph.evaluation.detailed import evaluate_end_to_end, evaluate_tokenization, from_conllu
from persianmorph.models.crf import CRFTagger
from persianmorph.preprocessing.clitics import RESOURCE, ROOT_DIR, CliticSplitter, candidate_cuts, cut_features
from persianmorph.preprocessing.persian import normalize_token, tokenize

ZWNJ = "\u200c"
MIN_COUNT = 2  # rarer words are treated as unseen, both while fitting and while splitting


def surface_tokens(path):
    """(normalized surface, gold cut or None) for every surface token of a split."""
    for sentence in read_conllu(path):
        forms = {row.token_id: row.form for row in sentence.rows if row.is_word}
        covered: set[str] = set()
        for row in sentence.rows:
            if row.is_multiword_token:
                first, last = (int(part) for part in row.token_id.split("-"))
                numbers = [str(number) for number in range(first, last + 1)]
                covered.update(numbers)
                cut = len(normalize_token(forms[numbers[0]])) if len(numbers) == 2 else None
                yield normalize_token(row.form), cut
            elif row.is_word and row.token_id not in covered:
                yield normalize_token(row.form), None


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression

    raw = ROOT_DIR / "data" / "raw"
    tokens = list(surface_tokens(raw / "fa_perdt-ud-train.txt"))
    clitics = Counter(word[cut:] for word, cut in tokens if cut and word[cut:].replace(ZWNJ, "").isalpha())
    suffixes = sorted(suffix for suffix, count in clitics.items() if count >= 5)
    whole = Counter(word for word, cut in tokens if cut is None)
    words = Counter()
    for word, cut in tokens:
        words.update([word] if cut is None else [word[:cut].rstrip(ZWNJ)])

    rows, targets = [], []
    for word, gold in tokens:
        for cut in candidate_cuts(word, set(suffixes)):
            stem = word[:cut].rstrip(ZWNJ)
            # leave this occurrence out of its own counts, otherwise the counts reveal the answer
            whole_count = whole[word] - (gold is None)
            stem_count = words[stem] - (gold == cut)
            features = cut_features(word, cut, whole_count if whole_count >= MIN_COUNT else 0,
                                    stem_count if stem_count >= MIN_COUNT else 0)
            rows.append(dict.fromkeys(features, 1))
            targets.append(int(gold == cut))
    vectorizer = DictVectorizer()
    matrix = vectorizer.fit_transform(rows)
    print(f"{len(rows)} candidate cuts, {sum(targets)} positive, {len(suffixes)} clitic forms")

    dev = from_conllu(read_conllu(raw / "fa_perdt-ud-dev.txt"))
    best = None
    for strength in (0.5, 2.0, 8.0):
        model = LogisticRegression(C=strength, max_iter=3000).fit(matrix, targets)
        weights = {
            name: round(float(value), 4)
            for name, value in zip(vectorizer.feature_names_, model.coef_[0])
            if abs(value) >= 0.05
        }
        data = {
            "suffixes": suffixes,
            "whole_counts": {word: count for word, count in whole.items() if count >= MIN_COUNT},
            "word_counts": {word: count for word, count in words.items() if count >= MIN_COUNT},
            "weights": weights,
            "bias": round(float(model.intercept_[0]), 4),
        }
        for threshold in (0.3, 0.5, 0.7):
            splitter = CliticSplitter({**data, "threshold": threshold})
            score = evaluate_tokenization(dev, lambda text, s=splitter: s.split(tokenize(text)))["boundary_f1"]
            print(f"C={strength} threshold={threshold}: dev boundary F1 {score:.5f}")
            if best is None or score > best[0]:
                best = (score, strength, {**data, "threshold": threshold})

    _, strength, data = best
    splitter = CliticSplitter(data)

    def with_splitter(text):
        return splitter.split(tokenize(text))

    crf = CRFTagger.load(ROOT_DIR / "checkpoints" / "models" / "crf.joblib")
    report = {"selected": {"C": strength, "threshold": data["threshold"], "chosen_on": "dev boundary F1"}}
    for split in ("dev", "test"):
        gold = from_conllu(read_conllu(raw / f"fa_perdt-ud-{split}.txt"))
        report[split] = {}
        for name, tokenizer in (("plain", tokenize), ("with_splitter", with_splitter)):
            boundary = evaluate_tokenization(gold, tokenizer)
            tagging = evaluate_end_to_end(crf, gold, tokenizer)
            report[split][name] = {
                "boundary_precision": boundary["boundary_precision"],
                "boundary_recall": boundary["boundary_recall"],
                "boundary_f1": boundary["boundary_f1"],
                "crf_end_to_end_accuracy": tagging["accuracy"],
                "crf_end_to_end_macro_f1": tagging["macro_f1"],
            }
    data["evaluation"] = report
    RESOURCE.parent.mkdir(parents=True, exist_ok=True)
    RESOURCE.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    target = ROOT_DIR / "outputs" / "reports" / "clitic_splitter.json"
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

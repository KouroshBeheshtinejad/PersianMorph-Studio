from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from persianmorph.data.conllu import ConlluSentence, read_conllu

SPLITS = ("train", "dev", "test")
SPLIT_FILENAMES = {name: f"fa_perdt-ud-{name}.txt" for name in SPLITS}


@dataclass(slots=True)
class DatasetBundle:
    splits: dict[str, list[ConlluSentence]]
    source: str = "local corpus files; upstream revision not recorded"


def load_dataset(data_dir: str | Path) -> DatasetBundle:
    root = Path(data_dir)
    missing = [name for name, filename in SPLIT_FILENAMES.items() if not (root / filename).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing official dataset split(s): {', '.join(missing)} in {root}")
    return DatasetBundle({name: read_conllu(root / filename) for name, filename in SPLIT_FILENAMES.items()})


def validate_dataset(bundle: DatasetBundle) -> dict[str, Any]:
    report: dict[str, Any] = {"valid": True, "splits": {}, "errors": [], "warnings": []}
    seen_signatures: dict[tuple[str, ...], tuple[str, str | None]] = {}
    for split in SPLITS:
        sentences = bundle.splits.get(split, [])
        if not sentences:
            report["errors"].append(f"{split} split is empty or missing")
            continue
        ids = [sentence.sentence_id for sentence in sentences if sentence.sentence_id]
        if len(ids) != len(set(ids)):
            report["errors"].append(f"{split} contains duplicate sent_id values")
        missing_tags = sum(token.upos is None for sentence in sentences for token in sentence.words)
        words = sum(len(sentence.words) for sentence in sentences)
        report["splits"][split] = {"sentences": len(sentences), "words": words, "missing_upos": missing_tags}
        if missing_tags:
            report["errors"].append(f"{split} contains {missing_tags} word(s) without UPOS")
        for sentence in sentences:
            signature = tuple(token.form for token in sentence.words)
            if signature:
                previous = seen_signatures.get(signature)
                if previous is not None and previous[0] != split:
                    previous_split, previous_id = previous
                    left_id = previous_id or "unknown id"
                    right_id = sentence.sentence_id or "unknown id"
                    report["warnings"].append(
                        f"Identical word sequence in {previous_split}/{split}: {left_id} and {right_id}"
                    )
                else:
                    seen_signatures[signature] = (split, sentence.sentence_id)
    report["valid"] = not report["errors"]
    return report


def sentence_record(sentence: ConlluSentence, split: str) -> dict[str, Any]:
    return {
        "split": split,
        "id": sentence.sentence_id,
        "text": sentence.text or " ".join(token.form for token in sentence.words),
        "tokens": [
            {"form": token.form, "lemma": token.lemma, "upos": token.upos, "xpos": token.xpos, "feats": token.feats}
            for token in sentence.words
        ],
    }


def dataset_statistics(bundle: DatasetBundle, *, examples_per_split: int = 30) -> dict[str, Any]:
    tag_counts: Counter[str] = Counter()
    splits: dict[str, Any] = {}
    examples: list[dict[str, Any]] = []
    lengths: Counter[int] = Counter()
    for split in SPLITS:
        sentences = bundle.splits[split]
        counts: Counter[str] = Counter()
        word_count = 0
        for sentence in sentences:
            words = sentence.words
            word_count += len(words)
            lengths[len(words)] += 1
            for token in words:
                if token.upos:
                    counts[token.upos] += 1
        tag_counts.update(counts)
        splits[split] = {"sentences": len(sentences), "words": word_count, "tags": dict(sorted(counts.items()))}
        candidates = sorted(sentences, key=lambda sentence: len(sentence.words), reverse=True)
        examples.extend(sentence_record(sentence, split) for sentence in candidates[:examples_per_split])
    tag_inventory = sorted(tag_counts)
    return {
        "dataset": {
            "name": "UD Persian-PerDT",
            "source": "https://github.com/UniversalDependencies/UD_Persian-PerDT",
            "documentation": "https://universaldependencies.org/treebanks/fa_perdt/",
            "license": "CC BY-SA 4.0",
            "revision": bundle.source,
        },
        "splits": splits,
        "totals": {
            "sentences": sum(item["sentences"] for item in splits.values()),
            "words": sum(item["words"] for item in splits.values()),
            "upos_labels": len(tag_inventory),
        },
        "tag_inventory": tag_inventory,
        "tag_counts": dict(sorted(tag_counts.items())),
        "sentence_lengths": [{"length": length, "sentences": count} for length, count in sorted(lengths.items())],
        "examples": examples,
    }

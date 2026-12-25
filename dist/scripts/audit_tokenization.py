from __future__ import annotations

import json
from pathlib import Path

from persianmorph.data.dataset import load_dataset
from persianmorph.models.crf import CRFTagger
from persianmorph.preprocessing.persian import normalize_text, tokenize

ROOT = Path(__file__).resolve().parents[1]


def char_boundaries(text: str, forms: list[str]) -> set[tuple[int, int, str]]:
    cursor = 0
    boundaries: set[tuple[int, int, str]] = set()
    for form in forms:
        found = text.find(form, cursor)
        if found < 0:
            continue
        end = found + len(form)
        boundaries.add((found, end, form))
        cursor = end
    return boundaries


def main() -> int:
    bundle = load_dataset(ROOT / "data" / "raw")
    sentences = bundle.splits["dev"]
    gold_sentence_matches = 0
    boundary_gold_count = 0
    boundary_predicted_count = 0
    boundary_true_positives = 0
    token_count_difference = 0
    mismatches: list[dict] = []

    for sentence_index, sentence in enumerate(sentences):
        gold_forms = [token.form for token in sentence.words]
        text = sentence.text or " ".join(gold_forms)
        normalized_text = normalize_text(text)
        live = tokenize(text)
        live_forms = [token.normalized for token in live]
        sentence_match = live_forms == [normalize_text(form) for form in gold_forms]
        if sentence_match:
            gold_sentence_matches += 1
        gold_spans = char_boundaries(normalized_text, [normalize_text(form) for form in gold_forms])
        live_spans = {(token.start, token.end, token.normalized) for token in live}
        boundary_true_positives += len(gold_spans & live_spans)
        boundary_gold_count += len(gold_spans)
        boundary_predicted_count += len(live_spans)
        token_count_difference += len(live_forms) - len(gold_forms)
        if not sentence_match:
            mismatches.append(
                {
                    "sentence_index": sentence_index,
                    "sentence_id": sentence.sentence_id,
                    "text": text,
                    "gold_tokens": gold_forms,
                    "live_tokens": live_forms,
                    "gold_character_spans": [list(item) for item in sorted(gold_spans)],
                    "live_character_spans": [list(item) for item in sorted(live_spans)],
                }
            )

    gold_count = boundary_gold_count
    predicted_count = boundary_predicted_count
    precision = boundary_true_positives / predicted_count if predicted_count else 0.0
    recall = boundary_true_positives / gold_count if gold_count else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    aligned_words = 0
    aligned_correct = 0
    aligned_sentences = 0
    crf_metadata = ROOT / "checkpoints" / "models" / "crf.metadata.json"
    crf_path = ROOT / "checkpoints" / "models" / "crf.joblib"
    if crf_metadata.is_file() and crf_path.is_file():
        crf = CRFTagger.load(crf_path)
        for sentence in sentences:
            gold_forms = [token.form for token in sentence.words]
            gold_labels = [token.upos for token in sentence.words if token.upos is not None]
            text = sentence.text or " ".join(gold_forms)
            live = tokenize(text)
            live_forms = [token.normalized for token in live]
            if live_forms == [normalize_text(form) for form in gold_forms]:
                aligned_sentences += 1
                predicted = crf.predict_one(live_forms)
                if len(predicted) == len(gold_labels):
                    aligned_words += len(gold_labels)
                    aligned_correct += sum(actual == guess for actual, guess in zip(gold_labels, predicted))

    report = {
        "split": "dev",
        "sentences": len(sentences),
        "matching_sentences": gold_sentence_matches,
        "mismatching_sentences": len(sentences) - gold_sentence_matches,
        "exact_sentence_segmentation_match_rate": gold_sentence_matches / len(sentences) if sentences else None,
        "boundary_precision": precision,
        "boundary_recall": recall,
        "boundary_f1": f1,
        "token_count_difference_live_minus_gold": token_count_difference,
        "gold_unique_character_boundaries": gold_count,
        "live_unique_character_boundaries": predicted_count,
        "examples_limit": 100,
        "examples": mismatches[:100],
        "aligned_subset_pos_accuracy": aligned_correct / aligned_words if aligned_words else None,
        "aligned_subset_coverage": aligned_sentences / len(sentences) if sentences else None,
        "notes": [
            "Live regex boundaries are compared with official gold forms on DEV only.",
            "Character-boundary metrics use spans over sentences and must not be interpreted as ordinary POS accuracy.",
            "POS accuracy on mismatched boundaries is intentionally not calculated.",
        ],
    }

    target = ROOT / "outputs" / "reports" / "tokenizer_parity_dev.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "sentences",
                    "matching_sentences",
                    "mismatching_sentences",
                    "exact_sentence_segmentation_match_rate",
                    "boundary_precision",
                    "boundary_recall",
                    "boundary_f1",
                    "token_count_difference_live_minus_gold",
                )
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"Saved {target.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Evaluate Majority, CRF and ParsBERT side by side on the challenge set or a PerDT split.

Results go to outputs/detailed/, so the baseline files in outputs/metrics are never touched.
Nothing is trained.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from persianmorph.data.conllu import read_conllu
from persianmorph.evaluation.detailed import (
    compare_models,
    evaluate_classification,
    evaluate_end_to_end,
    evaluate_tokenization,
    from_conllu,
    load_challenge,
)
from persianmorph.models.baseline import MajorityBaseline
from persianmorph.models.crf import CRFTagger
from persianmorph.models.transformer import TransformerTagger

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "checkpoints" / "models"
CHALLENGE = ROOT / "data" / "challenge" / "persian_upos_challenge.jsonl"
UPOS = "ADJ ADP ADV AUX CCONJ DET INTJ NOUN NUM PART PRON PROPN PUNCT SCONJ SYM VERB X".split()


def load_model(model_id: str, transformer_path: str | None):
    if model_id == "majority":
        return MajorityBaseline.load(MODEL_DIR / "majority.json")
    if model_id == "crf":
        return CRFTagger.load(MODEL_DIR / "crf.joblib")
    if transformer_path:
        return TransformerTagger.load(transformer_path)
    metadata = json.loads((MODEL_DIR / "transformer.metadata.json").read_text(encoding="utf-8"))
    return TransformerTagger.load(ROOT / metadata["artifact"], max_length=int(metadata.get("max_length", 256)))


def percent(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.2f}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", choices=("challenge", "dev", "test"), default="challenge")
    parser.add_argument("--transformer-path", help="Local ParsBERT folder (offline).")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "detailed")
    args = parser.parse_args()
    if args.data == "challenge":
        gold = load_challenge(CHALLENGE)
    else:
        gold = from_conllu(read_conllu(ROOT / "data" / "raw" / f"fa_perdt-ud-{args.data}.txt"))
    report = {"data": args.data, "tokenization": evaluate_tokenization(gold), "models": {}}
    predictions = {}
    for model_id in ("majority", "crf", "transformer"):
        try:
            model = load_model(model_id, args.transformer_path)
        except (OSError, RuntimeError, ValueError, KeyError) as error:
            report["models"][model_id] = {"status": "NOT_EVALUATED", "reason": f"{type(error).__name__}: {error}"}
            continue
        classification, predictions[model_id] = evaluate_classification(model, gold, UPOS)
        report["models"][model_id] = {
            "status": "EVALUATED",
            "classification_on_gold_tokens": classification,
            "end_to_end": evaluate_end_to_end(model, gold),
        }
    report["comparison"] = compare_models(gold, predictions)
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / f"{args.data}.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    tokens = report["tokenization"]
    lines = [
        f"# Detailed evaluation: {args.data}",
        "",
        f"Tokenization: {tokens['matched_tokens']}/{tokens['gold_tokens']} gold tokens matched "
        f"(boundary F1 {percent(tokens['boundary_f1'])}%). Unmatched: {tokens['unmatched_by_reason'] or 'none'}.",
        "",
        "| Model | Accuracy (gold tokens) | Macro F1 | End-to-end accuracy |",
        "|---|---|---|---|",
    ]
    for model_id, entry in report["models"].items():
        if entry["status"] != "EVALUATED":
            lines.append(f"| {model_id} | NOT EVALUATED | - | - |")
            continue
        scores = entry["classification_on_gold_tokens"]
        lines.append(
            f"| {model_id} | {percent(scores['accuracy'])} | {percent(scores['macro_f1'])} "
            f"| {percent(entry['end_to_end']['accuracy'])} |"
        )
    for model_id, entry in report["models"].items():
        if entry["status"] != "EVALUATED":
            lines += ["", f"{model_id}: {entry['reason']}"]
            continue
        scores = entry["classification_on_gold_tokens"]
        lines += ["", f"## {model_id}", "", "| Class | Precision | Recall | F1 | Support | Errors | Error % |"]
        lines.append("|---|---|---|---|---|---|---|")
        for label, errors in scores["class_errors"].items():
            row = scores["per_class"][label]
            lines.append(
                f"| {label} | {percent(row['precision'])} | {percent(row['recall'])} | {percent(row['f1'])} "
                f"| {errors['support']} | {errors['errors']} | {percent(errors['error_rate'])} |"
            )
        lines += ["", "| Confusion (gold->predicted) | Count | % of gold class |", "|---|---|---|"]
        for name, item in scores["focus_confusions"].items():
            lines.append(f"| {name} | {item['count']} | {percent(item['rate_of_gold_class'])} |")
        matrix = scores["confusion_matrix"]
        used = [i for i, row in enumerate(matrix["values"]) if sum(row) or sum(r[i] for r in matrix["values"])]
        names = [matrix["labels"][i] for i in used]
        lines += ["", "Confusion matrix (rows = gold):", "", "| | " + " | ".join(names) + " |"]
        lines.append("|---" * (len(names) + 1) + "|")
        for i in used:
            lines.append(f"| {matrix['labels'][i]} | " + " | ".join(str(matrix["values"][i][j]) for j in used) + " |")
    if report["comparison"]:
        lines += ["", "## Direct comparison", ""]
        lines += [f"- {name}: {item['counts']}" for name, item in report["comparison"].items()]
    (args.out / f"{args.data}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {target} and {args.data}.md")
    for model_id, entry in report["models"].items():
        if entry["status"] == "EVALUATED":
            scores = entry["classification_on_gold_tokens"]
            print(f"{model_id}: accuracy={scores['accuracy']:.4f} macro-F1={scores['macro_f1']:.4f}")
        else:
            print(f"{model_id}: NOT EVALUATED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

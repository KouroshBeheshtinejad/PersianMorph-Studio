from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from persianmorph.data.dataset import load_dataset
from persianmorph.evaluation.errors import analyze_errors
from persianmorph.evaluation.metrics import evaluate_sequences
from persianmorph.models.baseline import MajorityBaseline
from persianmorph.models.crf import CRFTagger
from persianmorph.models.transformer import TransformerTagger
from persianmorph.preprocessing.persian import normalize_token

ROOT = Path(__file__).resolve().parents[1]


def labeled_sequences(sentences):
    words, labels = [], []
    for sentence in sentences:
        tokens = [token for token in sentence.words if token.upos]
        if tokens:
            words.append([token.form for token in tokens])
            labels.append([token.upos for token in tokens if token.upos is not None])
    return words, labels


def load_model(model_id: str):
    model_dir = ROOT / "checkpoints" / "models"
    metadata_path = model_dir / f"{model_id}.metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"No trained metadata for model {model_id!r}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    artifact = ROOT / metadata.get("artifact", "")
    if not artifact.exists():
        raise FileNotFoundError(f"Checkpoint artifact is missing: {artifact}")
    if model_id == "majority":
        return MajorityBaseline.load(model_dir / "majority.json"), metadata
    if model_id == "crf":
        return CRFTagger.load(model_dir / "crf.joblib"), metadata
    if model_id == "transformer":
        return (
            TransformerTagger.load(artifact, max_length=int(metadata.get("max_length", 256))),
            metadata,
        )
    raise ValueError(f"Unsupported model: {model_id}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate real prediction error examples without writing or replacing evaluation metrics."
    )
    parser.add_argument("--model", choices=("majority", "crf", "transformer"), default="transformer")
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--limit", type=int, default=500)
    args = parser.parse_args()

    bundle = load_dataset(ROOT / "data" / "raw")
    words, gold = labeled_sequences(bundle.splits[args.split])
    _, train_labels = labeled_sequences(bundle.splits["train"])
    inventory = sorted({label for sentence in train_labels for label in sentence})
    known_words = {normalize_token(token.form) for sentence in bundle.splits["train"] for token in sentence.words}
    model, metadata = load_model(args.model)

    started = time.perf_counter()
    predicted = model.predict(words)
    inference_seconds = time.perf_counter() - started
    report = analyze_errors(words, gold, predicted, model_id=args.model, known_words=known_words, limit=args.limit)
    recomputed = evaluate_sequences(
        gold,
        predicted,
        training_seconds=metadata.get("training_seconds"),
        inference_seconds=inference_seconds,
        labels=inventory,
    )
    recorded_path = ROOT / "outputs" / "metrics" / f"{args.model}_{args.split}.json"
    recorded = json.loads(recorded_path.read_text(encoding="utf-8")) if recorded_path.is_file() else None
    comparison = {
        "recorded_metrics_path": recorded_path.relative_to(ROOT).as_posix() if recorded else None,
        "recorded_metrics_unchanged": True,
        "recorded_tokens": recorded.get("tokens") if recorded else None,
        "recomputed_tokens": recomputed["tokens"],
        "recorded_accuracy": recorded.get("accuracy") if recorded else None,
        "recomputed_accuracy": recomputed["accuracy"],
        "recorded_macro_f1": recorded.get("macro_f1") if recorded else None,
        "recomputed_macro_f1": recomputed["macro_f1"],
        "accuracy_matches_recorded": (
            abs(recomputed["accuracy"] - recorded["accuracy"]) < 1e-12 if recorded else None
        ),
        "macro_f1_matches_recorded": (
            abs(recomputed["macro_f1"] - recorded["macro_f1"]) < 1e-12 if recorded else None
        ),
        "report_generation_inference_seconds": inference_seconds,
    }
    report.update(
        {
            "split": f"official {args.split}",
            "target": "UPOS",
            "evaluation_check": comparison,
            "confusion_matrix": recomputed["confusion_matrix"],
            "error_count": sum(item["count"] for item in report["confusions"]),
            "correct_token_count": recomputed["tokens"] - sum(item["count"] for item in report["confusions"]),
        }
    )

    target = ROOT / "outputs" / "reports" / f"{args.model}_{args.split}_errors.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "report": target.relative_to(ROOT).as_posix(),
                "tokens": recomputed["tokens"],
                "errors": report["error_count"],
                "confusion_pairs": len(report["confusions"]),
                "examples_saved": len(report["examples"]),
                "recorded_accuracy_matches": comparison["accuracy_matches_recorded"],
                "recorded_macro_f1_matches": comparison["macro_f1_matches_recorded"],
                "metrics_file_written": False,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

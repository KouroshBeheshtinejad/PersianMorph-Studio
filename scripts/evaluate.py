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
    words, tags = [], []
    for sentence in sentences:
        tokens = [token for token in sentence.words if token.upos]
        if tokens:
            words.append([token.form for token in tokens])
            tags.append([token.upos for token in tokens if token.upos is not None])
    return words, tags


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate trained models on an official PerDT split.")
    parser.add_argument("--model", choices=("baseline", "majority", "crf", "transformer", "all"), default="all")
    parser.add_argument("--split", choices=("train", "dev", "test"), default="test")
    args = parser.parse_args()
    bundle = load_dataset(ROOT / "data" / "raw")
    words, gold = labeled_sequences(bundle.splits[args.split])
    train_words, train_gold = labeled_sequences(bundle.splits["train"])
    del train_words
    upos_inventory = sorted({label for sentence in train_gold for label in sentence})
    known_words = {normalize_token(token.form) for sentence in bundle.splits["train"] for token in sentence.words}
    model_dir = ROOT / "checkpoints" / "models"
    metric_dir = ROOT / "outputs" / "metrics"
    report_dir = ROOT / "outputs" / "reports"
    metric_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    selected = (
        ("majority", "crf", "transformer")
        if args.model == "all"
        else ("majority" if args.model == "baseline" else args.model,)
    )
    missing: list[str] = []
    for model_id in selected:
        metadata_path = model_dir / f"{model_id}.metadata.json"
        if not metadata_path.is_file():
            missing.append(model_id)
            print(f"{model_id}: NOT TRAINED; skipping test metrics")
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if model_id == "majority":
            model = MajorityBaseline.load(model_dir / "majority.json")
        elif model_id == "crf":
            model = CRFTagger.load(model_dir / "crf.joblib")
        else:
            model = TransformerTagger.load(ROOT / metadata["artifact"], max_length=int(metadata.get("max_length", 256)))
        started = time.perf_counter()
        predicted = model.predict(words)
        inference_seconds = time.perf_counter() - started
        metrics = evaluate_sequences(
            gold,
            predicted,
            training_seconds=metadata.get("training_seconds"),
            inference_seconds=inference_seconds,
            labels=upos_inventory,
        )
        metrics.update(
            {"model_id": model_id, "status": "EVALUATED", "split": f"official {args.split}", "target": "UPOS"}
        )
        errors = analyze_errors(words, gold, predicted, model_id=model_id, known_words=known_words)
        (metric_dir / f"{model_id}_{args.split}.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (report_dir / f"{model_id}_{args.split}_errors.json").write_text(
            json.dumps(errors, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            f"{model_id}: accuracy={metrics['accuracy']:.4f}, "
            f"macro-F1={metrics['macro_f1']:.4f}, "
            f"test words={metrics['tokens']:,}, inference={inference_seconds:.2f}s"
        )
    return 1 if missing and len(missing) == len(selected) else 0


if __name__ == "__main__":
    raise SystemExit(main())

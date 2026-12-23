from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from persianmorph.data.dataset import load_dataset
from persianmorph.evaluation.metrics import evaluate_sequences
from persianmorph.models.crf import CRFTagger

ROOT = Path(__file__).resolve().parents[1]


def labeled_sequences(sentences):
    words, labels = [], []
    for sentence in sentences:
        tokens = [token for token in sentence.words if token.upos]
        if tokens:
            words.append([token.form for token in tokens])
            labels.append([token.upos for token in tokens])
    return words, labels


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare CRF configurations using DEV only.")
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    bundle = load_dataset(ROOT / "data" / "raw")
    train_words, train_labels = labeled_sequences(bundle.splits["train"])
    dev_words, dev_labels = labeled_sequences(bundle.splits["dev"])
    inventory = sorted({label for sentence in train_labels for label in sentence})
    configurations = (
        [("baseline", 0.1, 0.1, 30, True)]
        if args.baseline_only
        else [
            ("baseline", 0.1, 0.1, 30, True),
            ("baseline", 0.05, 0.05, 30, True),
            ("improved", 0.1, 0.1, 30, True),
            ("improved", 0.05, 0.1, 30, True),
            ("improved", 0.1, 0.05, 30, True),
            ("improved", 0.1, 0.1, 30, False),
        ]
    )
    experiment_dir = ROOT / "outputs" / "reports" / "crf_experiments"
    checkpoint_dir = ROOT / "checkpoints" / "experiments"
    experiment_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for index, (profile, c1, c2, max_iterations, transitions) in enumerate(configurations, start=1):
        print(
            f"[{index}/{len(configurations)}] profile={profile} c1={c1} "
            f"c2={c2} iterations={max_iterations} transitions={transitions}"
        )
        started = time.perf_counter()
        model = CRFTagger(
            c1=c1,
            c2=c2,
            max_iterations=max_iterations,
            all_possible_transitions=transitions,
            feature_profile=profile,
        ).fit(train_words, train_labels)
        training_seconds = time.perf_counter() - started
        started = time.perf_counter()
        predictions = model.predict(dev_words)
        inference_seconds = time.perf_counter() - started
        metrics = evaluate_sequences(
            dev_labels,
            predictions,
            training_seconds=training_seconds,
            inference_seconds=inference_seconds,
            labels=inventory,
        )
        record = {
            "experiment_id": f"crf-{profile}-c1{c1}-c2{c2}-i{max_iterations}-transitions{str(transitions).lower()}",
            "model": "crf",
            "feature_profile": profile,
            "configuration": {
                "c1": c1,
                "c2": c2,
                "max_iterations": max_iterations,
                "all_possible_transitions": transitions,
            },
            "dataset_revision": json.loads((ROOT / "data" / "raw" / "SOURCE.json").read_text(encoding="utf-8")).get(
                "revision"
            )
            if (ROOT / "data" / "raw" / "SOURCE.json").exists()
            else None,
            "train_split": "official train",
            "selection_split": "official dev",
            "test_used": False,
            "metrics": metrics,
        }
        results.append(record)
        checkpoint = checkpoint_dir / f"{record['experiment_id']}.joblib"
        model.save(checkpoint)
        (experiment_dir / f"{record['experiment_id']}.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"DEV accuracy={metrics['accuracy']:.4f} macro-F1={metrics['macro_f1']:.4f}")

    results.sort(
        key=lambda item: (item["metrics"]["macro_f1"] or 0.0, item["metrics"]["accuracy"] or 0.0),
        reverse=True,
    )
    summary = {
        "selection_metric": "macro_f1",
        "selection_split": "official dev",
        "test_used": False,
        "inventory": inventory,
        "results": results,
        "winner": results[0] if results else None,
    }
    target = experiment_dir / "summary.json"
    target.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"winner": summary["winner"] if summary["winner"] else None}, ensure_ascii=False, indent=2))
    print(f"DEV-only experiments saved under {experiment_dir.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

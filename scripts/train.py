from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from persianmorph.data.dataset import load_dataset
from persianmorph.models.baseline import MajorityBaseline
from persianmorph.models.crf import CRFTagger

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
    parser = argparse.ArgumentParser(description="Train Persian POS models on the official PerDT training split.")
    parser.add_argument("--model", choices=("baseline", "majority", "crf", "all"), default="majority")
    parser.add_argument("--max-iterations", type=int, default=50, help="CRF L-BFGS iterations (default: 50)")
    parser.add_argument("--feature-profile", choices=("baseline", "improved"), default="baseline")
    args = parser.parse_args()
    bundle = load_dataset(ROOT / "data" / "raw")
    train_words, train_tags = labeled_sequences(bundle.splits["train"])
    target_dir = ROOT / "checkpoints" / "models"
    target_dir.mkdir(parents=True, exist_ok=True)
    registry_path = ROOT / "outputs" / "reports" / "model_registry.json"
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry = json.loads(registry_path.read_text(encoding="utf-8")) if registry_path.exists() else {}
    selected = ("majority", "crf") if args.model == "all" else ("majority" if args.model == "baseline" else args.model,)
    for model_id in selected:
        started = time.perf_counter()
        if model_id == "majority":
            model = MajorityBaseline().fit(train_words, train_tags)
            artifact = target_dir / "majority.json"
        else:
            model = CRFTagger(
                max_iterations=args.max_iterations,
                feature_profile=args.feature_profile,
            ).fit(train_words, train_tags)
            artifact = target_dir / "crf.joblib"
        model.save(artifact)
        duration = time.perf_counter() - started
        metadata = {
            "model_id": model_id,
            "status": "TRAINED",
            "target": "UPOS",
            "training_split": "official train",
            "training_sentences": len(train_words),
            "training_words": sum(map(len, train_words)),
            "training_seconds": duration,
            "artifact": str(artifact.relative_to(ROOT)).replace("\\", "/"),
            "parameters": (
                {"max_iterations": args.max_iterations, "feature_profile": args.feature_profile}
                if model_id == "crf"
                else {}
            ),
        }
        (target_dir / f"{model_id}.metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        registry[model_id] = metadata
        print(
            f"{model_id}: trained on {metadata['training_words']:,} words "
            f"in {duration:.1f}s; saved {metadata['artifact']}"
        )
    registry.setdefault(
        "transformer",
        {
            "model_id": "transformer",
            "status": "NOT TRAINED",
            "reason": "Optional Transformer component is not configured or trained.",
        },
    )
    registry_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

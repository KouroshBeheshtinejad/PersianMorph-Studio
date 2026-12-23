from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_SOURCE = "HooshvareLab/bert-fa-base-uncased"


def load_sequences(sentences):
    words, tags = [], []
    for sentence in sentences:
        tokens = [token for token in sentence.words if token.upos]
        if tokens:
            words.append([token.form for token in tokens])
            tags.append([token.upos for token in tokens if token.upos is not None])
    return words, tags


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Explicitly fine-tune ParsBERT on the PerDT train split; downloads weights when invoked."
    )
    parser.add_argument("--model-source", default=MODEL_SOURCE)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--output", default="checkpoints/models/transformer")
    args = parser.parse_args()
    try:
        import torch
        import yaml
        from torch.utils.data import DataLoader
        from transformers import AutoModelForTokenClassification, AutoTokenizer, DataCollatorForTokenClassification
    except ImportError as error:
        raise SystemExit("Install optional dependencies with: python -m pip install -e '.[transformer]'") from error

    from persianmorph.data.dataset import load_dataset
    from persianmorph.training.alignment import aligned_chunks

    config_path = ROOT / "configs" / "transformer.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seed = int(config["training"].get("seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    bundle = load_dataset(ROOT / "data" / "raw")
    train_words, train_tags = load_sequences(bundle.splits["train"])
    dev_words, dev_tags = load_sequences(bundle.splits["dev"])
    inventory = sorted({tag for sentence in train_tags for tag in sentence})
    label_to_id = {label: index for index, label in enumerate(inventory)}
    id_to_label = {index: label for label, index in label_to_id.items()}
    tokenizer = AutoTokenizer.from_pretrained(args.model_source)
    model = AutoModelForTokenClassification.from_pretrained(
        args.model_source,
        num_labels=len(inventory),
        id2label=id_to_label,
        label2id=label_to_id,
    )
    model.to(torch.device("cpu"))

    def make_features(words, tags=None):
        features = []
        label_ids = [label_to_id[tag] for tag in tags] if tags is not None else None
        for index, sentence in enumerate(words):
            sentence_labels = label_ids[index] if label_ids is not None else None
            for chunk in aligned_chunks(tokenizer, sentence, sentence_labels, max_length=args.max_length):
                chunk.pop("word_start")
                chunk.pop("word_end")
                features.append(chunk)
        return features

    train_features = make_features(train_words, train_tags)
    dev_features = make_features(dev_words, dev_tags)
    collator = DataCollatorForTokenClassification(tokenizer, label_pad_token_id=-100, return_tensors="pt")
    train_loader = DataLoader(train_features, batch_size=args.batch_size, shuffle=True, collate_fn=collator)
    dev_loader = DataLoader(dev_features, batch_size=args.batch_size, shuffle=False, collate_fn=collator)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    accumulation = max(1, int(config["training"].get("gradient_accumulation_steps", 4)))
    best_dev_loss = float("inf")
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(train_loader, start=1):
            batch = {key: value.to("cpu") for key, value in batch.items()}
            loss = model(**batch).loss / accumulation
            loss.backward()
            if step % accumulation == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        model.eval()
        loss_total = 0.0
        batches = 0
        with torch.inference_mode():
            for batch in dev_loader:
                batch = {key: value.to("cpu") for key, value in batch.items()}
                loss_total += float(model(**batch).loss)
                batches += 1
        dev_loss = loss_total / max(1, batches)
        print(f"epoch {epoch + 1}/{args.epochs}: dev loss={dev_loss:.4f}")
        if dev_loss < best_dev_loss:
            best_dev_loss = dev_loss
            model.save_pretrained(output, safe_serialization=True)
            tokenizer.save_pretrained(output)

    metadata = {
        "model_id": "transformer",
        "status": "TRAINED",
        "target": "UPOS",
        "training_split": "official train",
        "validation_split": "official dev",
        "training_sentences": len(train_words),
        "training_words": sum(map(len, train_words)),
        "training_seconds": time.perf_counter() - started,
        "artifact": str(output.relative_to(ROOT)).replace("\\", "/"),
        "source": args.model_source,
        "source_license": "Apache-2.0 (published model card)",
        "best_dev_loss": best_dev_loss,
        "label_inventory": inventory,
        "max_length": args.max_length,
    }
    metadata_path = ROOT / "checkpoints" / "models" / "transformer.metadata.json"
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    registry_path = ROOT / "outputs" / "reports" / "model_registry.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8")) if registry_path.is_file() else {}
    registry["transformer"] = metadata
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved best dev-loss checkpoint to {output}; test split was not used.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

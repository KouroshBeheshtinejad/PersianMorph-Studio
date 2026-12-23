from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
import tempfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_FILES = {
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.txt",
    "training_metadata.json",
    "training_history.json",
    "test_metrics.json",
}
REQUIRED_METADATA = {
    "model_id",
    "dataset_revision",
    "label_inventory",
    "training_parameters",
    "best_dev_metrics",
    "test_metrics",
    "training_seconds",
}
REQUIRED_TENSORS = {
    "bert.embeddings.word_embeddings.weight",
    "bert.encoder.layer.11.output.LayerNorm.weight",
    "classifier.weight",
    "classifier.bias",
}


def safe_extract(archive: zipfile.ZipFile, destination: Path) -> None:
    destination_resolved = destination.resolve()
    for member in archive.infolist():
        target = (destination / member.filename).resolve()
        if destination_resolved not in target.parents and target != destination_resolved:
            raise ValueError(f"Unsafe archive member: {member.filename}")
    archive.extractall(destination)


def read_safetensors_header(archive: zipfile.ZipFile, member: str) -> tuple[dict, int]:
    with archive.open(member) as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError("Safetensors file has a truncated header prefix")
        header_size = struct.unpack("<Q", prefix)[0]
        member_size = archive.getinfo(member).file_size
        if header_size <= 1 or header_size > min(member_size - 8, 100_000_000):
            raise ValueError("Safetensors header size is invalid")
        try:
            header = json.loads(stream.read(header_size))
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise ValueError("Safetensors header is not valid JSON") from error
    if not isinstance(header, dict):
        raise ValueError("Safetensors header must be a JSON object")
    return header, member_size - 8 - header_size


def validate_artifact(archive: zipfile.ZipFile, root: Path) -> tuple[dict, dict, dict]:
    names = archive.namelist()
    if len(names) != len(set(names)):
        raise ValueError("Artifact ZIP contains duplicate file names")
    missing = sorted(EXPECTED_FILES - set(names))
    if missing:
        raise ValueError(f"Artifact missing required files: {', '.join(missing)}")
    corrupted = archive.testzip()
    if corrupted:
        raise ValueError(f"ZIP CRC validation failed for {corrupted}")

    metadata = json.loads(archive.read("training_metadata.json"))
    config = json.loads(archive.read("config.json"))
    tokenizer_config = json.loads(archive.read("tokenizer_config.json"))
    metrics = json.loads(archive.read("test_metrics.json"))
    history = json.loads(archive.read("training_history.json"))
    missing_metadata = sorted(REQUIRED_METADATA - set(metadata))
    if missing_metadata:
        raise ValueError(f"Training metadata missing fields: {', '.join(missing_metadata)}")
    if metadata["model_id"] != "transformer" or metadata["status"] != "TRAINED":
        raise ValueError("Artifact metadata must identify a trained transformer model")
    if not isinstance(metadata["training_history"], list) or not isinstance(history, list):
        raise ValueError("Training history must be preserved as a list")
    if metrics != metadata["test_metrics"]:
        raise ValueError("test_metrics.json does not match the recorded metadata test metrics")

    summary_path = root / "outputs" / "reports" / "dataset_summary.json"
    if not summary_path.is_file():
        raise ValueError("Cannot validate labels without outputs/reports/dataset_summary.json")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    inventory = summary["tag_inventory"]
    if metadata["label_inventory"] != inventory:
        raise ValueError("Artifact UPOS inventory does not match the official training inventory")
    if metadata["dataset_revision"] != summary["dataset"].get("revision"):
        raise ValueError("Artifact dataset revision does not match the local official corpus revision")

    id2label = {int(key): value for key, value in config.get("id2label", {}).items()}
    label2id = {key: int(value) for key, value in config.get("label2id", {}).items()}
    expected_id2label = dict(enumerate(inventory))
    expected_label2id = {label: index for index, label in expected_id2label.items()}
    if id2label != expected_id2label or label2id != expected_label2id:
        raise ValueError("config.json id2label/label2id mappings do not match the dataset UPOS inventory")
    metadata_label2id = {key: int(value) for key, value in metadata["label_to_id"].items()}
    metadata_id2label = {int(key): value for key, value in metadata["id_to_label"].items()}
    if metadata_label2id != expected_label2id or metadata_id2label != expected_id2label:
        raise ValueError("Training metadata label mappings do not match the dataset inventory")
    if config.get("model_type") != "bert" or config.get("vocab_size") is None:
        raise ValueError("Model config is not a valid BERT token-classification config")
    if tokenizer_config.get("tokenizer_class") not in {"BertTokenizer", "BertTokenizerFast"}:
        raise ValueError("Unexpected tokenizer class")

    tensors, data_size = read_safetensors_header(archive, "model.safetensors")
    if not REQUIRED_TENSORS.issubset(tensors):
        raise ValueError("Safetensors weights do not contain the required BERT classification tensors")
    embedding = tensors["bert.embeddings.word_embeddings.weight"]
    classifier = tensors["classifier.weight"]
    classifier_bias = tensors["classifier.bias"]
    if embedding["shape"] != [config["vocab_size"], config["hidden_size"]]:
        raise ValueError("Embedding weight dimensions do not match config.json")
    if classifier["shape"] != [len(inventory), config["hidden_size"]]:
        raise ValueError("Classifier weight dimensions do not match UPOS inventory/config")
    if classifier_bias["shape"] != [len(inventory)]:
        raise ValueError("Classifier bias dimensions do not match UPOS inventory")
    offsets = sorted(
        (value["data_offsets"][0], value["data_offsets"][1]) for key, value in tensors.items() if key != "__metadata__"
    )
    previous_end = 0
    for start, end in offsets:
        if start != previous_end or end < start:
            raise ValueError("Safetensors data offsets contain a gap, overlap, or invalid range")
        previous_end = end
    if previous_end != data_size:
        raise ValueError("Safetensors tensor offsets do not account for the full weight payload")
    return metadata, config, metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate and import a PersianMorph Transformer artifact ZIP.")
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    artifact = args.artifact.resolve()
    if not artifact.is_file():
        raise FileNotFoundError(artifact)
    with zipfile.ZipFile(artifact) as archive:
        metadata, _config, metrics = validate_artifact(archive, ROOT)
        packaged_history = json.loads(archive.read("training_history.json"))
    destination = ROOT / "artifacts" / "PersianMorph-Transformer"
    if destination.exists():
        if not args.overwrite:
            raise FileExistsError("Transformer artifact exists; pass --overwrite to create a backup before replacing")
        backup = ROOT / "artifacts" / f"PersianMorph-Transformer.backup-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
        shutil.move(destination, backup)
        print(f"Backed up existing checkpoint to {backup.relative_to(ROOT)}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_root = ROOT / ".tmp"
    temporary_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="transformer-import-", dir=temporary_root) as temporary:
        staging = Path(temporary) / "model"
        staging.mkdir()
        with zipfile.ZipFile(artifact) as archive:
            safe_extract(archive, staging)
        shutil.move(str(staging), destination)

    metadata["source_artifact"] = metadata.get("artifact")
    metadata["artifact"] = destination.relative_to(ROOT).as_posix()
    metadata["imported_from"] = artifact.relative_to(ROOT).as_posix() if ROOT in artifact.parents else artifact.name
    metadata["artifact_sha256"] = _sha256_file(artifact)
    if packaged_history != metadata["training_history"]:
        metadata["packaged_training_history"] = packaged_history
        metadata["training_history_import_note"] = (
            "The archive training_history.json differs from training_metadata.json. "
            "Both original histories are preserved without reconciliation."
        )
    metadata_path = ROOT / "checkpoints" / "models" / "transformer.metadata.json"
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    metrics.update({"model_id": "transformer", "status": "EVALUATED", "split": "official test", "target": "UPOS"})
    metrics.setdefault("training_seconds", metadata.get("training_seconds"))
    metrics_path = ROOT / "outputs" / "metrics" / "transformer_test.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    registry_path = ROOT / "outputs" / "reports" / "model_registry.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8")) if registry_path.is_file() else {}
    registry["transformer"] = metadata
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Imported validated CPU-loadable Transformer to {destination.relative_to(ROOT)}")
    print(f"Recorded official Test accuracy={metrics['accuracy']:.6f}, macro-F1={metrics['macro_f1']:.6f}")
    return 0


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())

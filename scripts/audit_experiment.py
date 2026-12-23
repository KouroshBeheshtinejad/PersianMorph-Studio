from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> int:
    source_path = ROOT / "data" / "raw" / "SOURCE.json"
    source = json.loads(source_path.read_text(encoding="utf-8")) if source_path.exists() else {}
    packages = (
        "numpy",
        "pandas",
        "scikit-learn",
        "sklearn-crfsuite",
        "conllu",
        "fastapi",
        "uvicorn",
        "pydantic",
        "joblib",
    )
    record = {
        "git_commit": _git_commit(),
        "dataset": {
            "revision": source.get("revision"),
            "sha256": source.get("sha256", {}),
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "packages": {name: importlib.metadata.version(name) for name in packages if _installed(name)},
        },
        "experiments": {},
        "status": "partial-audit",
    }
    for model_id in ("majority", "crf"):
        metadata_path = ROOT / "checkpoints" / "models" / f"{model_id}.metadata.json"
        checkpoint = ROOT / "checkpoints" / "models" / ("majority.json" if model_id == "majority" else "crf.joblib")
        metric_path = ROOT / "outputs" / "metrics" / f"{model_id}_test.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else None
        metric = json.loads(metric_path.read_text(encoding="utf-8")) if metric_path.exists() else None
        record["experiments"][model_id] = {
            "metadata": metadata,
            "checkpoint_sha256": sha256(checkpoint) if checkpoint.exists() else None,
            "test_metric": metric,
            "provenance": "verified" if metadata and metric and metric_path.exists() else "unverified",
        }
    record["notes"] = [
        "The repository documents 15-iteration CRF results that are not supported by "
        "the checkpoint metadata available in this audit.",
        "The available crf.joblib metadata specifies 50 iterations and 141.4319891 seconds training time.",
        "Any 15-iteration metric must remain marked unverified until its exact "
        "checkpoint and evaluation artifact are recovered.",
        "Transformer is NOT TRAINED; no Transformer result is included.",
    ]
    target = ROOT / "outputs" / "reports" / "experiment_provenance.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote experiment audit to {target.relative_to(ROOT)}")
    return 0


def _installed(name: str) -> bool:
    try:
        importlib.metadata.version(name)
        return True
    except importlib.metadata.PackageNotFoundError:
        return False


if __name__ == "__main__":
    raise SystemExit(main())

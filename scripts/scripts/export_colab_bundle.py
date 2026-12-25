from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INCLUDE_FILES = (
    "pyproject.toml",
    "configs/transformer.yaml",
    "scripts/train_transformer.py",
    "scripts/evaluate.py",
    "scripts/prepare_data.py",
)
INCLUDE_DIRS = ("src/persianmorph",)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    data_dir = ROOT / "data" / "raw"
    source_path = data_dir / "SOURCE.json"
    if not source_path.is_file():
        raise FileNotFoundError("data/raw/SOURCE.json is required before creating the Colab bundle")
    source = json.loads(source_path.read_text(encoding="utf-8"))
    if not source.get("revision"):
        raise ValueError("SOURCE.json has no dataset revision")
    for split in ("train", "dev", "test"):
        path = data_dir / f"fa_perdt-ud-{split}.txt"
        if not path.is_file():
            raise FileNotFoundError(path)
        recorded = source.get("sha256", {}).get(split)
        if recorded and sha256(path) != recorded:
            raise ValueError(f"SHA-256 mismatch for official {split} split")

    target = ROOT / "outputs" / "PersianMorph-Colab-Bundle.zip"
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for relative in INCLUDE_FILES:
            path = ROOT / relative
            if not path.is_file():
                raise FileNotFoundError(path)
            archive.write(path, relative)
        for relative_dir in INCLUDE_DIRS:
            for path in (ROOT / relative_dir).rglob("*"):
                if path.is_file() and "__pycache__" not in path.parts:
                    archive.write(path, path.relative_to(ROOT).as_posix())
        for split in ("train", "dev", "test"):
            path = data_dir / f"fa_perdt-ud-{split}.txt"
            archive.write(path, f"data/raw/{path.name}")
        archive.write(source_path, "data/raw/SOURCE.json")
    print(f"Created Colab bundle: {target.relative_to(ROOT)} ({target.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

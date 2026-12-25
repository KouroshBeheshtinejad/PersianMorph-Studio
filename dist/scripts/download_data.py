from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "UniversalDependencies/UD_Persian-PerDT"
API_HEADERS = {"User-Agent": "PersianMorph-Studio/1.0", "Accept": "application/vnd.github+json"}


def request_json(url: str) -> dict:
    request = urllib.request.Request(url, headers=API_HEADERS)
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download official UD Persian-PerDT train/dev/test files.")
    parser.add_argument("--force", action="store_true", help="Replace existing raw split files")
    parser.add_argument(
        "--verify-existing", action="store_true", help="Verify existing files against upstream without replacing them"
    )
    args = parser.parse_args()
    raw_dir = ROOT / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    destinations = {split: raw_dir / f"fa_perdt-ud-{split}.txt" for split in ("train", "dev", "test")}
    all_exist = all(path.is_file() for path in destinations.values())
    if all_exist and not args.force and not args.verify_existing:
        print(
            "All three raw split files already exist; keeping them unchanged. "
            "Use --verify-existing to record provenance or --force to refresh."
        )
        return 0
    repository = request_json(f"https://api.github.com/repos/{REPOSITORY}")
    branch = repository["default_branch"]
    revision = request_json(f"https://api.github.com/repos/{REPOSITORY}/commits/{branch}")["sha"]
    archive_url = f"https://github.com/{REPOSITORY}/archive/{revision}.zip"
    request = urllib.request.Request(archive_url, headers={"User-Agent": API_HEADERS["User-Agent"]})
    with TemporaryDirectory(prefix="persianmorph-download-", dir=ROOT / "data") as temporary:
        archive_path = Path(temporary) / "upstream.zip"
        with urllib.request.urlopen(request, timeout=120) as response, archive_path.open("wb") as archive:
            shutil.copyfileobj(response, archive)
        with zipfile.ZipFile(archive_path) as archive:
            members = archive.namelist()
            upstream_files: dict[str, bytes] = {}
            for split, destination in destinations.items():
                suffix = f"/fa_perdt-ud-{split}.conllu"
                match = next((name for name in members if name.endswith(suffix)), None)
                if match is None:
                    raise FileNotFoundError(f"Official archive did not contain {suffix}")
                upstream_files[split] = archive.read(match)
            if args.verify_existing:
                differences = [
                    split
                    for split, destination in destinations.items()
                    if not destination.is_file() or destination.read_bytes() != upstream_files[split]
                ]
                if differences:
                    print(
                        f"Existing split file(s) differ from upstream revision {revision}: "
                        f"{', '.join(differences)}. No local files were changed."
                    )
                    return 2
            else:
                for split, destination in destinations.items():
                    if destination.exists() and not args.force:
                        continue
                    destination.write_bytes(upstream_files[split])
    source = {
        "repository": f"https://github.com/{REPOSITORY}",
        "documentation": "https://universaldependencies.org/treebanks/fa_perdt/",
        "license": "CC BY-SA 4.0",
        "revision": revision,
        "branch": branch,
        "sha256": {split: hashlib.sha256(path.read_bytes()).hexdigest() for split, path in destinations.items()},
    }
    (raw_dir / "SOURCE.json").write_text(json.dumps(source, ensure_ascii=False, indent=2), encoding="utf-8")
    action = "Verified local PerDT files against" if args.verify_existing else "Downloaded official PerDT files from"
    print(f"{action} revision {revision}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

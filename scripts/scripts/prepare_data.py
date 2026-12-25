from __future__ import annotations

import json
from pathlib import Path

from persianmorph.data.dataset import dataset_statistics, load_dataset, validate_dataset

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    raw_dir = ROOT / "data" / "raw"
    bundle = load_dataset(raw_dir)
    source_path = raw_dir / "SOURCE.json"
    if source_path.is_file():
        source = json.loads(source_path.read_text(encoding="utf-8"))
        bundle.source = source.get("revision", "recorded source revision unavailable")
    report = validate_dataset(bundle)
    (ROOT / "outputs" / "reports").mkdir(parents=True, exist_ok=True)
    (ROOT / "outputs" / "metrics").mkdir(parents=True, exist_ok=True)
    report_path = ROOT / "outputs" / "reports" / "dataset_validation.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if not report["valid"]:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 2
    if report["warnings"]:
        print(f"Integrity warnings: {len(report['warnings'])} repeated sentence sequence(s) across official splits.")
        for warning in report["warnings"]:
            print(f"  - {warning}")
    summary = dataset_statistics(bundle)
    summary_path = ROOT / "outputs" / "reports" / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"Validated {summary['totals']['sentences']:,} sentences and "
        f"{summary['totals']['words']:,} words across official splits."
    )
    print(f"UPOS inventory: {', '.join(summary['tag_inventory'])}")
    print(f"Saved summary: {summary_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

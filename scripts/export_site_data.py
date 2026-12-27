from __future__ import annotations

import base64
import json
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_json(path: Path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def build_payload() -> dict:
    summary_path = ROOT / "outputs" / "reports" / "dataset_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError("Dataset summary is missing; run scripts/prepare_data.py first.")
    summary = read_json(summary_path, {})
    if not summary.get("totals", {}).get("words") or not summary.get("tag_inventory"):
        raise ValueError("Dataset summary is incomplete or contains no UPOS observations")
    registry = read_json(ROOT / "outputs" / "reports" / "model_registry.json", {})
    models = []
    for model_id in ("majority", "crf", "transformer"):
        metadata_path = ROOT / "checkpoints" / "models" / f"{model_id}.metadata.json"
        metadata = read_json(metadata_path, registry.get(model_id, {}))
        metrics_path = ROOT / "outputs" / "metrics" / f"{model_id}_test.json"
        errors_path = ROOT / "outputs" / "reports" / f"{model_id}_test_errors.json"
        metrics = read_json(metrics_path, None)
        errors = read_json(errors_path, None)
        if metrics is not None:
            metrics.setdefault("training_seconds", metadata.get("training_seconds"))
        models.append(
            {
                "model_id": model_id,
                "status": "EVALUATED" if metrics else metadata.get("status", "NOT TRAINED"),
                "metadata": metadata,
                "metrics": metrics,
                "errors": errors,
            }
        )
    validation = read_json(ROOT / "outputs" / "reports" / "dataset_validation.json", None)
    payload = {
        "schema_version": 1,
        "exported_at": datetime.now(UTC).isoformat(),
        "dataset": summary,
        "dataset_validation": validation,
        "models": models,
        "offline_mode": True,
    }
    validate_payload(payload)
    return payload


DEMO_SENTENCES = (
    "دانشجوی کوشا کتاب‌های تازه را با دقت خواند.",
    "مرد دانا هرگز از یادگیری نمی‌ترسد.",
    "علی دیروز به تهران رفت و دوستش را دید.",
)


def build_demos() -> list:
    """Record real CRF runs so the offline page can replay them. Empty when no checkpoint exists."""
    if not (ROOT / "checkpoints" / "models" / "crf.joblib").is_file():
        return []
    try:
        from persianmorph.api.app import ClassicRequest, TagRequest, classic, tag

        demos = []
        for text in DEMO_SENTENCES:
            result = {**tag(TagRequest(text=text, model_id="crf")), "source": "recorded_run"}
            try:
                tokens = result["tokens"]
                result["classic"] = classic(
                    ClassicRequest(
                        words=[t["normalized"] for t in tokens], tags=[t["predicted_upos"] for t in tokens]
                    )
                )
            except Exception as error:
                print(f"Textbook analysis skipped in the offline demo: {error}")
            demos.append(result)
        return demos
    except Exception as error:  # the export must still work without a usable model
        print(f"Offline demos skipped: {error}")
        return []


DOC_PAGES = (("project", "مستند علمی پروژه", "PROJECT_FA.md"), ("grammar", "دستور زبان و نمادها", "GRAMMAR_FA.md"))


def build_docs() -> dict:
    """Embed the written documentation and the chart grammar so the offline page can show them."""
    pages = [
        {"id": page_id, "title": title, "file": name, "markdown": (ROOT / "docs" / name).read_text(encoding="utf-8")}
        for page_id, title, name in DOC_PAGES
        if (ROOT / "docs" / name).is_file()
    ]
    try:
        from persianmorph.classic.chart import GRAMMAR
    except ImportError as error:  # the pages are still useful without the symbol explorer
        print(f"Grammar explorer skipped: {error}")
        GRAMMAR = []
    return {"pages": pages, "rules": [[left, list(right)] for left, right in GRAMMAR]}


ARENA_SENTENCES = (
    "دانشجوی کوشا کتاب‌های تازه را با دقت خواند.",
    "خودم کتابم را به دوستش دادم.",
    "آن مرد خوب می‌داند که آن کتاب خوب است.",
)


def build_arena() -> list:
    """Record real comparisons so the arena works for its sample sentences without a server."""
    if not (ROOT / "checkpoints" / "models" / "crf.joblib").is_file():
        return []
    try:
        from persianmorph.api.app import CompareRequest, compare

        return [
            compare(CompareRequest(text=text, split_clitics=split))
            for text in ARENA_SENTENCES
            for split in (False, True)
        ]
    except Exception as error:  # the page still works with a running server
        print(f"Offline arena skipped: {error}")
        return []


CODEMIX_SENTENCES = (
    "این فیچر رو آپدیت کردم.",
    "لطفاً فایل PDF رو برام email کن.",
    "دیروز تو meeting درباره‌ی پروژه‌ی جدید صحبت کردیم.",
)


def build_codemix() -> dict:
    """The measured report plus recorded comparisons of our own example sentences."""
    report = ROOT / "outputs" / "reports" / "codemix_percept.json"
    payload = {"report": json.loads(report.read_text(encoding="utf-8")) if report.is_file() else None, "runs": []}
    try:
        from persianmorph.api.app import CompareRequest, code_mixed

        payload["runs"] = [code_mixed(CompareRequest(text=text)) for text in CODEMIX_SENTENCES]
    except Exception as error:  # the page still works with a running server
        print(f"Offline code-mixed examples skipped: {error}")
    return payload


CHAPTER7_SENTENCES = ("ما کتاب‌های خوب را در کتابخانه خواندیم.", "علی کتاب خرید.")


def build_chapter7() -> list:
    """Record full chapter 7 traces so the algorithm lab works for its samples without a server."""
    try:
        from persianmorph.api.app import Chapter7Request, chapter7_lab

        return [chapter7_lab(Chapter7Request(text=text)) for text in CHAPTER7_SENTENCES]
    except Exception as error:  # the page still works with a running server
        print(f"Offline chapter 7 lab skipped: {error}")
        return []


def validate_payload(payload: dict) -> None:
    if payload.get("schema_version") != 1:
        raise ValueError("Unsupported site-data schema")
    dataset = payload.get("dataset")
    if not isinstance(dataset, dict) or not dataset.get("examples") or not dataset.get("tag_inventory"):
        raise ValueError("Site payload requires real examples and a derived UPOS inventory")
    if len(payload.get("models", [])) != 3:
        raise ValueError("Site payload must describe majority, CRF, and Transformer status")
    for model in payload["models"]:
        metrics = model.get("metrics")
        if metrics is not None and (
            metrics.get("status") != "EVALUATED" or not isinstance(metrics.get("accuracy"), (float, int))
        ):
            raise ValueError(f"Invalid or non-evaluated metrics for {model['model_id']}")


def main() -> int:
    source = ROOT / "web" / "index.html"
    target = ROOT / "dist" / "PersianMorph-Studio.html"
    html = source.read_text(encoding="utf-8")
    marker = '<script id="embedded-data" type="application/json">__PERSIANMORPH_DATA__</script>'
    if html.count(marker) != 1:
        raise ValueError("Expected exactly one embedded-data marker in web/index.html")
    payload = build_payload()
    payload["demos"] = build_demos()
    payload["docs"] = build_docs()
    payload["arena"] = build_arena()
    payload["chapter7"] = build_chapter7()
    payload["codemix"] = build_codemix()
    payload["chapter7_accuracy"] = read_json(ROOT / "outputs" / "reports" / "chapter7_accuracy.json", None)
    payload["calibration"] = read_json(ROOT / "outputs" / "reports" / "crf_calibration.json", None)
    payload["clitics"] = read_json(ROOT / "outputs" / "reports" / "clitic_splitter.json", None)
    font = ROOT / "web" / "vazirmatn.woff2"
    if font.is_file():
        data = base64.b64encode(font.read_bytes()).decode("ascii")
        face = (
            "@font-face{font-family:Vazirmatn;font-weight:100 900;"
            f"src:url(data:font/woff2;base64,{data}) format('woff2')}}"
        )
        html = html.replace("/*__FONT__*/", face)
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        html.replace(marker, f'<script id="embedded-data" type="application/json">{encoded}</script>'), encoding="utf-8"
    )
    evaluated = sum(model["metrics"] is not None for model in payload["models"])
    print(
        f"Exported offline application with {payload['dataset']['totals']['words']:,} corpus words "
        f"and {evaluated} evaluated model(s): {target.relative_to(ROOT)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

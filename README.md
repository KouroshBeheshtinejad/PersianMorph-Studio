# PersianMorph Studio

PersianMorph Studio is a local-first research application for Persian Universal Dependencies Part-of-Speech tagging. It combines a Python NLP engine, official UD Persian-PerDT splits, a majority baseline, a CPU-compatible CRF, an optional Transformer implementation, and a standalone offline HTML laboratory.

## Research objective

Assign one UPOS label per Persian word using sentence context. Preserve exact source-word alignment, distinguish gold corpus annotations from model predictions, and report only measured model results.

## Data and provenance

- Dataset: `UD Persian-PerDT`
- Repository: https://github.com/UniversalDependencies/UD_Persian-PerDT
- Documentation: https://universaldependencies.org/treebanks/fa_perdt/
- License: `CC BY-SA 4.0`
- Verified revision: `c64afd049f719f017892b1885fcec93633e2dbe7`

Official raw files are under `data/raw/`. Provenance and SHA-256 values are recorded in `data/raw/SOURCE.json`.

Current corpus totals: 29,107 sentences and 501,776 words across train/dev/test, with 16 dynamic UPOS labels.

## Installation

```powershell
py -3.13 -m venv .venv
& .\.venv\Scripts\Activate.ps1
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -e '.[dev]'
```

Initial dependencies include NumPy, pandas, scikit-learn, sklearn-crfsuite, conllu, FastAPI, Uvicorn, Pydantic, PyYAML, pytest, Ruff, and joblib.

## Prepare, train, evaluate, and export

```powershell
& .\.venv\Scripts\python.exe scripts\download_data.py
& .\.venv\Scripts\python.exe scripts\prepare_data.py
& .\.venv\Scripts\python.exe scripts\train.py --model all --max-iterations 15
& .\.venv\Scripts\python.exe scripts\evaluate.py --model all
& .\.venv\Scripts\python.exe scripts\export_site_data.py
```

Training uses official train. Dev is reserved for model selection. Test is used only for final evaluation. The optional Transformer is not downloaded or trained automatically.

## Current measured results

Official test split: 24,133 words and 1,455 sentences.

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| Majority baseline | 0.340571 | 0.031756 |
| CRF (15 iterations) | 0.828243 | 0.613757 |
| Transformer | NOT TRAINED | NOT TRAINED |

## Run locally

```powershell
.\run_local.ps1
```

Open `http://127.0.0.1:8000`. Stop with `Ctrl+C`. The API binds only to `127.0.0.1`:

- `GET /health`
- `GET /api/models`
- `POST /api/tag`

For offline use, open `dist/PersianMorph-Studio.html` directly. Live tagging requires the local server; offline mode does not fabricate predictions.

## Optional Transformer

```powershell
& .\.venv\Scripts\python.exe -m pip install -e '.[transformer]'
& .\.venv\Scripts\python.exe scripts\train_transformer.py --epochs 3 --batch-size 2 --max-length 256
& .\.venv\Scripts\python.exe scripts\evaluate.py --model transformer
& .\.venv\Scripts\python.exe scripts\export_site_data.py
```

Verify the current ParsBERT model card, Apache-2.0 license, and local resource budget before explicitly downloading or training weights.

## Tests

```powershell
& .\.venv\Scripts\python.exe -m pytest -q
& .\.venv\Scripts\python.exe -m ruff check .
& .\.venv\Scripts\python.exe -m pip check
```

## Documentation

- `docs/DATASET_CARD.md`
- `docs/METHODOLOGY.md`
- `docs/MODEL_CARD.md`
- `docs/USER_GUIDE.md`

## Limitations

- The interactive tokenizer is lightweight and may differ from expert corpus segmentation.
- Normalization is conservative and does not perform morphological segmentation.
- No Transformer weights or illustrative test metrics are bundled.
- CRF inference currently has no calibrated per-token probability score.

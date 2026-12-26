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
& .\.venv\Scripts\python.exe scripts\train.py --model all --max-iterations 50
& .\.venv\Scripts\python.exe scripts\evaluate.py --model all
& .\.venv\Scripts\python.exe scripts\export_site_data.py
```

Training uses official train. Dev is reserved for model selection. Test is used only for final evaluation. The optional Transformer is not downloaded or trained automatically.

## Current measured results

Official test split: 24,133 words and 1,455 sentences.

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| Majority baseline | 0.340571 | 0.031756 |
| CRF (50 iterations; trusted checkpoint) | 0.960220 | 0.890081 |
| ParsBERT (Colab artifact; official test) | 0.977458 | 0.906450 |

The Transformer row is taken from the imported artifact's recorded test evaluation. Its weights are local and Git-ignored; install `.[transformer]` for local CPU inference. The current `.venv` may not have those optional dependencies installed.

## Run locally

```powershell
.\run_local.ps1
```

Open `http://127.0.0.1:8000`. Stop with `Ctrl+C`. The API binds only to `127.0.0.1`:

- `GET /health`
- `GET /api/models`
- `POST /api/tag`
- `POST /api/classic` (textbook analyses and sentence warnings)

For offline use, open `dist/PersianMorph-Studio.html` directly. Live tagging requires the local server; offline mode does not fabricate predictions.

## ParsBERT Runtime

The trained ParsBERT artifact is imported locally and is not retrained by this project workflow. Install the optional CPU inference dependencies with `python -m pip install -e '.[transformer]'`, then follow the import steps below. The separate `scripts/train_transformer.py` is for explicitly configured experiments only; it is not part of local integration.

### Import a Colab-trained checkpoint

Copy the exported ZIP into `artifacts/`, then validate and import it locally:

```powershell
& .\.venv\Scripts\python.exe scripts\import_transformer_artifact.py artifacts\PersianMorph-Transformer-Colab-20261223T121548Z.zip
& .\.venv\Scripts\python.exe scripts\export_site_data.py
.\run_local.ps1
```

The importer validates ZIP CRC, the official dataset revision and label mappings, tokenizer files, Safetensors tensor names/shapes/offsets, and saved Test metrics. It installs the model under `artifacts/PersianMorph-Transformer/`; weights and transfer ZIPs are Git-ignored. Local inference uses CPU and local files only. The optional `.[transformer]` runtime dependencies must be installed first. If the server is already open during import, stop it with `Ctrl+C` and restart it so the newly imported model is loaded.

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
- The imported Transformer weights are local artifacts, ignored by Git, and are not embedded into the standalone HTML.
- CRF inference currently has no calibrated per-token probability score.

## Textbook lab and cinema mode

The web app also illustrates chapters 1-7 of J. Allen, *Natural Language Understanding* (2nd ed.) on the input sentence:
bigram HMM with forward/backward, finite-state affix analysis, top-down, chart and transition-network parsing,
feature unification, verb frames and relative clauses, shift-reduce parsing, PCFG and best-first parsing.
The grammars and verb lexicon are small and hand written, and the PCFG is counted on trees produced by the project's
own parser. These views are teaching aids and do not change the tagger output. The HMM and PCFG are built from
`data/raw` on first use and cached in `checkpoints/models/`.

## Detailed evaluation and challenge set

`data/challenge/persian_upos_challenge.jsonl` holds 117 hand-written sentences with reference UPOS tags that follow
UD Persian-PerDT conventions. Debatable tokens are listed under `ambiguous`. The labels were not reviewed by a
second annotator, and the set must never be used for training.

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe scripts\evaluate_detailed.py --data challenge
.\.venv\Scripts\python.exe scripts\evaluate_detailed.py --data test
```

Majority, CRF and the local ParsBERT artifact are evaluated on the same tokens. Reports are written to
`outputs/detailed/`; a model that cannot be loaded is reported as `NOT_EVALUATED`. Tokenization errors are reported
separately, and unmatched gold tokens count as errors in the end-to-end score. The full analysis (in Persian) is in
`docs/REPORT_FA.md`.

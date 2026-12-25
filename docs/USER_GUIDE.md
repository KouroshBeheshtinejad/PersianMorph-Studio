# User Guide

## Prepare the Workspace

Use Python 3.13 and the project `.venv`. Install with `& .\.venv\Scripts\python.exe -m pip install -e '.[dev]'`. The existing raw corpus files are verified against the official PerDT repository revision recorded in `data/raw/SOURCE.json`. Run `scripts/prepare_data.py` after downloading or changing source data.

## Train and Evaluate

Run `scripts/train.py --model all --max-iterations 50` to fit the baseline and CRF on official train. Run `scripts/evaluate.py --model crf --split dev` for DEV and `scripts/evaluate.py --model crf --split test` for official Test. These files remain separate and DEV cannot overwrite Test. The Transformer is skipped and reported as `NOT TRAINED` unless a Colab artifact is explicitly imported. Training does not run automatically when opening the UI.

## Open the Interactive Studio

Run `scripts/export_site_data.py`. Open `dist/PersianMorph-Studio.html` in a browser for offline use. The standalone file embeds only prepared corpus statistics/examples and saved model results, never full data or model weights.

The Tagging Studio begins with a real corpus sentence and its gold UPOS labels. Select another example, click a token to inspect lemma/XPOS/FEATS when available, or export the current annotation as JSON/CSV. A gold annotation is not a model prediction.

For live predictions, run `run_local.ps1` and open `http://127.0.0.1:8000`. Select an available trained model and analyze text. If the backend is offline or the checkpoint is unavailable, the UI reports that state and does not fabricate a result. The API binds only to loopback.

## Explore Results

- **UPOS explorer:** search official label names, definitions, examples, and token counts.
- **Dataset explorer:** inspect official split sizes, frequency charts, and real sentence examples.
- **Model evaluation:** compare only models with saved test evaluations; missing results are not shown as zero.
- **Error analysis:** select confusion cells to filter actual gold/predicted examples. ParsBERT's recorded test confusion matrix is shown from its saved evaluation; generate its contextual error examples without rewriting metrics with `python scripts/generate_error_analysis.py --model transformer --split test`.
- **Methodology:** review data alignment, models, evaluation, and limitations.

## Imported ParsBERT Model

Install the optional inference runtime and import the provided local artifact:

```powershell
& .\.venv\Scripts\python.exe -m pip install -e '.[transformer]'
& .\.venv\Scripts\python.exe scripts\import_transformer_artifact.py artifacts\PersianMorph-Transformer-Colab-20261223T121548Z.zip
& .\.venv\Scripts\python.exe scripts\export_site_data.py
```

The model files are stored under the Git-ignored `artifacts/PersianMorph-Transformer/` directory. The FastAPI model selector will then list `transformer` as evaluated; requests can use `{"text":"...","model_id":"transformer"}`. Inference is CPU-only, local-files-only, and does not download weights. Its trace includes WordPiece tokens, original-word alignment, first-subword distributions, and per-token output scores.

If the server was already running during import, stop it with `Ctrl+C` and restart `run_local.ps1` so the model cache is empty and the new artifact is loaded.

The imported artifact records official Test accuracy `0.977458`, macro-F1 `0.906450`, and 24,133 test tokens. See `docs/MODEL_CARD.md`. The artifact's top-level metadata contains three DEV epoch records while the separately packaged history file contains one; the importer preserves both sources and reports the discrepancy.

The app has responsive navigation and works without network access after export. Dataset download, artifact transfer, and optional runtime installation are separate operations.

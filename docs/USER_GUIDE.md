# User Guide

## Prepare the Workspace

Use Python 3.13 and the project `.venv`. Install with `& .\.venv\Scripts\python.exe -m pip install -e '.[dev]'`. The existing raw corpus files are verified against the official PerDT repository revision recorded in `data/raw/SOURCE.json`. Run `scripts/prepare_data.py` after downloading or changing source data.

## Train and Evaluate

Run `scripts/train.py --model all --max-iterations 15` to fit the baseline and CRF on official train. Run `scripts/evaluate.py --model all` to evaluate available checkpoints on official test. The Transformer is skipped and reported as `NOT TRAINED` unless separately fine-tuned. Training does not run automatically when opening the UI.

## Open the Interactive Studio

Run `scripts/export_site_data.py`. Open `dist/PersianMorph-Studio.html` in a browser for offline use. The standalone file embeds only prepared corpus statistics/examples and saved model results, never full data or model weights.

The Tagging Studio begins with a real corpus sentence and its gold UPOS labels. Select another example, click a token to inspect lemma/XPOS/FEATS when available, or export the current annotation as JSON/CSV. A gold annotation is not a model prediction.

For live predictions, run `run_local.ps1` and open `http://127.0.0.1:8000`. Select an available trained model and analyze text. If the backend is offline or the checkpoint is unavailable, the UI reports that state and does not fabricate a result. The API binds only to loopback.

## Explore Results

- **UPOS explorer:** search official label names, definitions, examples, and token counts.
- **Dataset explorer:** inspect official split sizes, frequency charts, and real sentence examples.
- **Model evaluation:** compare only models with saved test evaluations; missing results are not shown as zero.
- **Error analysis:** select confusion cells to filter actual gold/predicted examples.
- **Methodology:** review data alignment, models, evaluation, and limitations.

The app has responsive navigation and works without network access after export. Dataset download and optional Transformer weights are separate, explicit network operations.

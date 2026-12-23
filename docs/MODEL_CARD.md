# Model Card

## Models

PersianMorph Studio exposes a Majority Baseline, a CRF sequence tagger, and an optional Transformer token classifier. All target the UD UPOS inventory derived from the official training corpus. The application marks a model `NOT TRAINED` if its local checkpoint is absent; the Transformer currently has no checkpoint or test metrics.

## Current Test Results

Measured on the official `test` split (24,133 word tokens, 1,455 sentences):

| Model | Token accuracy | Macro precision | Macro recall | Macro F1 | Sentence exact match |
|---|---:|---:|---:|---:|---:|
| Majority | 0.340571 | 0.021286 | 0.062500 | 0.031756 | 0.000000 |
| CRF (15 iterations) | 0.828243 | 0.670847 | 0.589805 | 0.613757 | 0.130584 |
| Transformer | NOT TRAINED | NOT TRAINED | NOT TRAINED | NOT TRAINED | NOT TRAINED |

The baseline predicts the training majority label, NOUN. The CRF was trained on 452,496 words from 26,196 train sentences; recorded training time was 109.66 seconds. Test inference took 0.89 seconds (0.03687 ms/token) in the recorded local run. These figures are environment-specific and stored exactly in `outputs/metrics/`.

The CRF's weakest supported classes in this run include INTJ (27 test tokens, F1 0), PART (28, F1 0), and PROPN (1,111, F1 0.1565). Rare labels and domain/orthography shifts warrant caution; the macro-F1 is more informative than accuracy alone.

## Intended Use

Interactive inspection, local demonstration, and reproducible baseline research for Persian UPOS tagging. Do not treat scores as universal or infer confidence from a predicted label. The current Baseline and CRF API expose no calibrated per-token confidence, so score fields are null.

## Data and Training

Training uses only official PerDT train. The dev split is reserved for selection. Metrics are computed on the official test split. The CRF used current/neighbor lexical features, prefixes/suffixes, word shape and sentence position, and `sklearn-crfsuite` L-BFGS. The committed run used 15 iterations to keep CPU time manageable; rerunning with a different value creates a different checkpoint and should be reevaluated.

The optional Transformer source is `HooshvareLab/bert-fa-base-uncased`; the published card reports Apache-2.0 and base BERT architecture. Its weights are not bundled. Verify the current upstream card/license and local resource budget before download and training.

## Known Limitations

- Regex inference tokenization may not match gold treebank segmentation for every input.
- Normalization is conservative and does not segment morphology.
- No probability calibration or prediction scores are currently emitted.
- The treebank contains two distinct-ID repeated sentence sequences across train/dev; they remain intact and visible in validation warnings.
- Results apply to this PerDT revision and split only; no other Persian treebank is mixed into experiments.

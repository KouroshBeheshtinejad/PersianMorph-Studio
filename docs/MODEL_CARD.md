# Model Card

## Models

PersianMorph Studio exposes a Majority Baseline, a CRF sequence tagger, and a ParsBERT Transformer token classifier imported from the Colab artifact. All target the 16-label UPOS inventory derived from the official training corpus. The Transformer is available only when its ignored local artifact directory exists; it is loaded locally on CPU.

## Current Test Results

Measured on the official `test` split (24,133 word tokens, 1,455 sentences):

| Model | Token accuracy | Macro precision | Macro recall | Macro F1 | Sentence exact match |
|---|---:|---:|---:|---:|---:|
| Majority | 0.340571 | 0.021286 | 0.062500 | 0.031756 | 0.000000 |
| CRF (50 iterations; trusted checkpoint) | 0.960220 | 0.895973 | 0.884738 | 0.890081 | 0.587629 |
| ParsBERT (Colab artifact) | 0.977458 | 0.904479 | 0.908879 | 0.906450 | 0.738144 |

The baseline predicts the training majority label, NOUN. The trusted CRF checkpoint was trained on 452,496 words from 26,196 train sentences with 50 iterations; checkpoint metadata records 141.4319891 seconds training time. Test inference took 0.81 seconds in the latest recorded run. The repository's historical 15-iteration metrics (0.828243 accuracy / 0.613757 macro-F1) remain unverified because no matching 15-iteration checkpoint or provenance was recovered.

The Transformer metrics are copied from the supplied Colab artifact `PersianMorph-Transformer-Colab-20261223T121548Z.zip`. It records 2,057.707 seconds of training on a Tesla T4 with PyTorch 2.14.1+cu130 and Transformers 4.57.6, best DEV macro-F1 0.897653, and official Test accuracy 0.977458 / macro-F1 0.906450. The recorded test inference duration is 14.419 seconds. The artifact metadata says three epochs completed and contains three DEV history records; its separate `training_history.json` contains only the first epoch. Both source files are preserved as imported, and the discrepancy is recorded in local model metadata without synthesizing history.

The test metrics, per-class scores, confusion matrix, and sentence exact match are recorded in `outputs/metrics/transformer_test.json`. Training duration is recorded in `checkpoints/models/transformer.metadata.json`. A later local CPU run of `scripts/generate_error_analysis.py` recomputed the official Test accuracy and macro-F1 and matched the recorded values (`evaluation_check` in `outputs/reports/transformer_test_errors.json`). The local artifact was run on CPU on the separate challenge set (678 tokens): accuracy 0.9720, macro-F1 0.9533 (CRF: 0.9617 / 0.9357). That set has a single annotator and six gold labels were revised after seeing CRF output.

The CRF's weakest supported classes in this run include PROPN (1,111 test tokens, F1 0.827), ADJ (1,652, F1 0.877), and INTJ (27, F1 0.889). Rare labels and domain/orthography shifts warrant caution; the macro-F1 is more informative than accuracy alone.

## Intended Use

Interactive inspection, local demonstration, and reproducible baseline research for Persian UPOS tagging. Do not treat scores as universal or infer confidence from a predicted label. Transformer output scores are first-subword softmax model distributions, not calibrated correctness probabilities. Baseline and CRF token score fields remain unavailable.

## Data and Training

Training uses only official PerDT train. DEV is reserved for selection and metrics are computed separately on official Test. The trusted CRF uses 50 iterations and the baseline feature profile. At an equal 30 iterations the improved profile scored higher on DEV than the baseline profile (accuracy/macro-F1 0.9494/0.8719 vs 0.9340/0.8535). The improved profile was never trained for 50 iterations, so it cannot be compared with the current 50-iteration baseline (0.9594/0.8814). No Test result is reported for the improved profile.

The Transformer source is `HooshvareLab/bert-fa-base-uncased`; the published card reports Apache-2.0 and base BERT architecture. It was trained remotely in Colab and imported from a user-supplied artifact; no local training or upstream model download was performed during integration. The extracted 649 MB Safetensors file is outside Git tracking.

## Known Limitations

- Regex inference tokenization may not match gold treebank segmentation for every input.
- Normalization is conservative and does not segment morphology.
- Scores are not calibrated correctness probabilities (CRF marginals, Transformer softmax); the baseline has none.
- The treebank contains two distinct-ID repeated sentence sequences across train/dev; they remain intact and visible in validation warnings.
- Results apply to this PerDT revision and split only; no other Persian treebank is mixed into experiments.

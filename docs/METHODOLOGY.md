# Methodology

## Task

Given a Persian sentence segmented into word tokens, assign one Universal Dependencies UPOS label to each token. Token sequence length and output alignment must match exactly. Gold annotations remain distinct from model predictions throughout the UI and export.

## Data and Splits

The primary data is the official UD Persian-PerDT treebank. CoNLL-U is parsed as ten tab-separated columns, preserving comment metadata and all row types. Integer IDs are syntactic words; range IDs denote multiword-token rows and decimal IDs denote empty nodes. Only integer-ID words with UPOS labels enter sequence training/evaluation. Official train is used for fitting, dev is reserved for model selection, and test is used for final evaluation. The verified source revision and hashes are stored under `data/raw/`.

## Normalization and Input Tokenization

NFC normalization and common Arabic-to-Persian Yeh/Kaf substitutions reduce orthographic variants. Both Persian and Arabic digit sets map to ASCII digits. ZWNJ, punctuation, and other characters are preserved. The interactive regex tokenizer emits original surface text, normalized text, and original character offsets. Numbers with thousands or decimal separators stay one token (normalized to ASCII, surface unchanged), and a stray ZWNJ does not become a token. It is a lightweight inference tokenizer, not a replacement for the treebank's expert segmentation.

## Models

### Majority Baseline

The majority class is estimated from all training UPOS labels. Every input token receives that label. It is a reference point, not a contextual tagger.

### CRF

The primary trainable model uses `sklearn-crfsuite` with L-BFGS. Features include normalized current/neighbor words, character prefixes/suffixes, word length, digit status, and sentence boundary indicators. Parameters and training time are recorded with each checkpoint. The audited local CRF checkpoint uses 50 iterations. Historical 15-iteration claims are not trusted. A separate DEV-only feature grid was tested. At an equal 30 iterations the improved profile scored higher on DEV than the baseline profile (accuracy/macro-F1 0.9494/0.8719 vs 0.9340/0.8535). The improved profile was never trained for 50 iterations, so it cannot be compared with the current 50-iteration baseline (0.9594/0.8814).

### Optional Transformer

The optional token-classification experiment uses `HooshvareLab/bert-fa-base-uncased` ParsBERT. Its Hugging Face model card lists Apache-2.0, BERT base dimensions (12 layers, hidden size 768, 12 attention heads), and a 100,000-entry vocabulary. The tokenizer is WordPiece. Each original word is supervised only at its first subword; continuation pieces and special tokens receive label `-100`. Chunks split only between words, and inference reconstructs one label per original word. No pretrained weights are included or fetched during normal setup. Memory needs exceed the CRF core and depend on optimizer/batch/sequence settings; this workstation has about 8 GB RAM, so this path remains explicitly opt-in.

## Metrics

Token accuracy and macro/per-class precision, recall, and F1 use the gold UPOS inventory. The confusion matrix rows are gold labels and columns are predicted labels. Sentence exact match requires every token label in a sentence to match. Training duration and test inference duration are measured with `perf_counter`; latency per token is derived from actual evaluated tokens. Error analysis includes confusion pairs, contextual error examples, and normalized OOV token counts relative to train vocabulary.

## Results and Reproducibility

Saved results and model metadata in `outputs/metrics/` and `outputs/reports/` are the source for the HTML. The audited CRF checkpoint was fit on official train with 50 iterations and evaluated separately on DEV and Test. DEV only was used for configuration comparison; official Test was not used for feature or hyperparameter selection.

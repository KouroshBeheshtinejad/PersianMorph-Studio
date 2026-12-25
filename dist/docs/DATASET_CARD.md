# Dataset Card: UD Persian-PerDT

## Identity and Attribution

- **Dataset:** Universal Dependencies Persian-PerDT (fa_perdt)
- **Repository:** https://github.com/UniversalDependencies/UD_Persian-PerDT
- **Treebank documentation:** https://universaldependencies.org/treebanks/fa_perdt/
- **License:** CC BY-SA 4.0; retain attribution and share-alike terms for redistributed corpus material.
- **Verified revision:** `c64afd049f719f017892b1885fcec93633e2dbe7` (upstream `master` at verification time)
- **Integrity:** local train/dev/test files compared byte-for-byte with files from that official repository revision. Per-file SHA-256 values are recorded in `data/raw/SOURCE.json`.

## Composition

Counts below are computed from integer-ID word rows in the verified CoNLL-U splits. Multiword-token range rows and decimal empty-node rows are excluded from word counts and POS frequency totals.

| Split | Sentences | Words |
|---|---:|---:|
| Train | 26,196 | 452,496 |
| Dev | 1,456 | 25,147 |
| Test | 1,455 | 24,133 |
| Total | 29,107 | 501,776 |

The dynamic union contains 16 UPOS labels: ADJ, ADP, ADV, AUX, CCONJ, DET, INTJ, NOUN, NUM, PART, PRON, PROPN, PUNCT, SCONJ, VERB, and X. Counts by split and sentence-length distribution are generated in `outputs/reports/dataset_summary.json`; no hand-authored replacement statistics are used.

## Integrity Notes

The parser verifies the ten CoNLL-U columns, sentence IDs, non-empty splits, and UPOS availability. It retains all source rows, while word-level model sequences include integer-ID rows only. Two identical surface-word sequences with distinct IDs occur across train and dev: `train-s2112`/`dev-s264` and `train-s2100`/`dev-s265`. They are preserved as supplied by upstream and reported as warnings; no random repartitioning or deletion is performed.

## Intended Use and Limits

The treebank supports supervised Persian UPOS tagging and corpus exploration. It is not a general-purpose Persian language model or a guarantee of performance on other domains, orthographies, tokenization conventions, or treebanks. Final reported scores use the official test split; it must not be used for tuning.

## Processing

Original forms, lemmas, XPOS, FEATS, and miscellaneous CoNLL-U values are retained in the parser. Model input normalizes Unicode NFC, Arabic Yeh/Kaf variants, and Arabic/Persian digits while preserving punctuation and ZWNJ. Source corpus files are not normalized or rewritten by preparation.

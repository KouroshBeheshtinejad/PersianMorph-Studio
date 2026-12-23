# PersianMorph Studio Project Instructions

- Keep the scope centered on Persian UPOS tagging and Universal Dependencies Persian-PerDT.
- Treat the official train/dev/test files as immutable inputs; never create replacement random partitions or tune on test.
- Preserve CoNLL-U word, multiword-token, and empty-node semantics. Word-level predictions must match integer-ID input words exactly.
- Preserve original Persian surfaces and offsets through normalization; do not strip ZWNJ or punctuation.
- Never invent metrics, examples, scores, or model availability. Missing checkpoints are `NOT TRAINED`.
- Keep PyTorch/Transformers optional and never download/train a Transformer in setup or ordinary tests.
- Maintain local-only service binding to `127.0.0.1`; do not add cloud/deployment dependencies.
- The standalone HTML must remain dependency-free, self-contained, and functional offline.
- Use Python 3.13 and the existing `.venv`; keep temporary/pip-cache files on the workspace drive where possible.
- Run focused tests after code changes and the full pytest suite before finishing.

# Copilot Instructions

- Work locally in the `.venv` Python 3.13 environment.
- Preserve official UD Persian-PerDT train/dev/test files and repository attribution.
- Preserve source-word alignment and normalized/original token distinctions.
- Do not run Transformer training or download PyTorch/Transformers weights automatically.
- Do not invent metrics, examples, confidence scores, or model availability.
- Bind FastAPI to `127.0.0.1:8000` only.
- Keep `web/index.html` and `dist/PersianMorph-Studio.html` free of remote assets and mandatory network dependencies.
- Run focused tests after implementation changes.

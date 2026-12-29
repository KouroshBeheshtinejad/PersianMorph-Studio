<p align="center">
  <img src="docs/assets/hero.svg" alt="PersianMorph Studio: Viterbi decoding of a Persian sentence, drawn from the real CRF scores" width="100%">
</p>

<p align="center">
  <img alt="Python 3.13" src="https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/API-FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white">
  <img alt="CRF accuracy 96.02%" src="https://img.shields.io/badge/CRF-96.02%25-35d0c0?style=for-the-badge">
  <img alt="ParsBERT accuracy 97.75%" src="https://img.shields.io/badge/ParsBERT-97.75%25-b79cff?style=for-the-badge">
  <img alt="Dataset UD Persian-PerDT" src="https://img.shields.io/badge/data-PerDT-ffbe3d?style=for-the-badge">
</p>

<h3 align="center">A local-first Persian Part-of-Speech tagger that shows its work</h3>
<p align="center">characters → tokens → features → scores → Viterbi → tags → parse tree</p>

<p align="center">
  <a href="#a-look-inside"><b>Look inside</b></a> &nbsp;
  <a href="#algorithm-lab-allen-chapter-7"><b>Algorithm lab</b></a> &nbsp;
  <a href="#results"><b>Results</b></a> &nbsp;
  <a href="#quick-start"><b>Quick start</b></a> &nbsp;
  <a href="#documentation"><b>Docs</b></a>
</p>

<div dir="rtl" align="right">

**به فارسی:** یک پروژه‌ی پردازش زبان طبیعی برای برچسب‌گذاری اجزای کلام فارسی. جمله را می‌نویسید و مراحل تحلیل را قدم‌به‌قدم و متحرک می‌بینید: سه مدل (خط پایه، CRF و ParsBERT) و آزمایشگاه مباحث فصل‌های ۱ تا ۷ کتاب James Allen. گزارش کامل فارسی در [docs/REPORT_FA.md](docs/REPORT_FA.md) است.

</div>

## A look inside

<p align="center"><img src="docs/assets/demo.webp" alt="Cinema mode walking through tokenization, features, Viterbi, probabilities and the parse tree" width="100%"></p>
<p align="center"><sub><b>Cinema mode</b> animates every stage with the numbers computed for your sentence.</sub></p>

<table>
  <tr>
    <td width="50%"><img src="docs/assets/home.webp" alt="Home page with a live Viterbi lattice and feature tiles"><br><b>Home.</b> A live lattice built from recorded model scores.</td>
    <td width="50%"><img src="docs/assets/algorithms.webp" alt="Step-by-step Viterbi with its data structures beside it"><br><b>Algorithm lab.</b> One operation per step, memory shown beside it.</td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/assets/arena.webp" alt="Model arena comparing the tags of each model"><br><b>Model arena.</b> Where the models disagree.</td>
    <td width="50%"><img src="docs/assets/codemix.webp" alt="Code-mixed Persian and English page"><br><b>Code-mixed.</b> Persian and English in one sentence.</td>
  </tr>
</table>

| Feature | What you get |
|---|---|
| 🎬 **Cinema mode** | Animated, stage-by-stage walkthrough of one sentence |
| 🧪 **Tagging lab** | Step player for features, emissions, transitions, Viterbi and marginals |
| 📖 **Textbook lab** | Allen's *Natural Language Understanding*, ch. 1–7, on your own sentence |
| ⌨️ **Command palette** | <kbd>Ctrl</kbd>/<kbd>⌘</kbd> + <kbd>K</kbd> jumps to any page, algorithm or chapter |
| ⚠️ **Sentence warnings** | Flags incomplete sentences and subject–verb disagreement without touching the tags |
| 📊 **Evaluation** | Per-label F1, clickable confusion matrix and real error examples |
| 📴 **Offline page** | `dist/PersianMorph-Studio.html` opens with no server |

<p align="center"><img src="docs/assets/warning.png" alt="Warning shown for a sentence whose subject and verb disagree" width="640"></p>

## Model arena, clitic splitting and calibration

- **Model arena:** Majority, textbook HMM, CRF and ParsBERT on one sentence, with disagreements highlighted and a "what if this word changes" probe.
- **Optional clitic splitting:** learned from PerDT train. On raw test text CRF accuracy goes from 93.64% to 95.84%.
- **Calibration:** CRF expected calibration error on test is 0.0026.

## Algorithm lab (Allen, chapter 7)

Type a sentence of up to 20 tokens and follow every product and sum.

- **Step-by-step player:** one multiplication, addition or comparison per screen, with the current pseudocode line, the SEQSCORE/BACKPTR tables filling up, autoplay and a full-screen mode. Covers Viterbi, forward, backward, sequence probability, brute force and the most-frequent-tag baseline.
- **Textbook example:** *Flies like a flower* with the counts and probabilities of the chapter's figures, computed in the browser.

| Book section | What runs |
|---|---|
| 7.1, 7.2 | Conditional probability, Bayes' rule, MLE and ELE estimates |
| 7.3 | Bigram model, Markov chain with editable tags, HMM, Viterbi with back-pointers, interpolated trigram Viterbi |
| 7.4 | Context-independent lexical probabilities, forward and backward algorithms |
| 7.5 to 7.7 | PCFG inside probabilities, best-first parsing, a simplified context-dependent variant |

For Persian, all counts come from the train split. The trigram weights are fixed for teaching, not tuned. Measured on PerDT test (24,133 tokens): most frequent tag 93.67%, bigram HMM 95.28%, trigram HMM 95.48% (`scripts/chapter7_accuracy.py`). Rule probabilities are estimated from the project's own parses, not a gold treebank. The trace of the algorithm on screen can be saved as a step-by-step PDF through the browser's print dialog.

## CRF and ParsBERT explained

The **CRF و ParsBERT** page shows both models: idea, architecture, formulas and worked examples. The CRF example uses the trained weights of the current sentence; the two small ParsBERT examples use made-up numbers and are labelled as such. The formulas are generated from LaTeX by `scripts/build_model_page.py`.

## Persian-English code-mixed text

The models are trained on edited Persian. The *code-mixed* page tags sentences such as «این فیچر رو آپدیت کردم», marks Latin-script and unseen tokens (without changing any tag), and reports agreement with the word labels of [PERCEPT](https://aclanthology.org/2026.aacl-srw.39/) (Kalhor et al., AACL-SRW 2026). Of 9,126 scored code-mixed words from 6,800 posts:

| Model | All | Latin script | Persian script |
|---|---|---|---|
| Most frequent tag | 54.0% | 37.2% | 59.9% |
| Bigram HMM | 41.3% | 39.3% | 42.0% |
| CRF | 47.5% | 45.3% | 48.3% |

These are **not accuracy figures**: PERCEPT's labels were produced by Gemini with a small human check, and its conventions differ from PerDT (for example light verbs). The most-frequent-tag row is simply "always NOUN". 1,659 labelled words that the tokenizer does not keep as one token are excluded, and ParsBERT was not measured. The corpus states no license, so it is not redistributed here; to reproduce: `python scripts/evaluate_codemix.py --data PERCEPT/Data/PERCEPT.xlsx` (needs `openpyxl`).

## Data structures, live

While an algorithm is stepped through, a side panel (a bottom sheet on phones) shows what it keeps in memory and animates each push and pop: symbol and backup stacks of top-down parsing, the RTN return stack, the chart parser's agenda, the shift-reduce stack, the best-first priority queue, and the registers of Viterbi, forward and backward.

<p align="center"><img src="docs/assets/structures.webp" alt="Shift-reduce parsing with its stack and input queue animating" width="100%"></p>

<details>
<summary><b>Front end</b></summary>

One HTML file with no framework, no build step and no runtime dependency, so the offline copy behaves like the served one: View Transitions between pages, CSS scroll-driven animation where the browser supports it, SVG path drawing, a command palette on the native `<dialog>`, and reduced-motion support.

</details>

## How it works

<p align="center"><img src="docs/assets/pipeline.svg" alt="Raw text is normalized, tokenized, tagged by one of three models; the textbook lab reads the tags" width="100%"></p>

| Model | Idea |
|---|---|
| **Majority** | Gives every token the most frequent training label; the floor to beat |
| **CRF** | Word, affix and neighbor features plus learned label transitions, decoded with Viterbi |
| **ParsBERT** | `HooshvareLab/bert-fa-base-uncased` fine-tuned on PerDT; the label is read from each word's first subword |

## Results

Official test split: 24,133 words in 1,455 sentences. The test split is used only for final evaluation.

| Model | Accuracy | Macro-F1 | Fully correct sentences |
|---|---:|---:|---:|
| Majority baseline | 34.06% | 3.18% | 0% |
| CRF (50 iterations) | 96.02% | 89.01% | 58.76% |
| **ParsBERT** | **97.75%** | **90.65%** | **73.81%** |

These scores use the treebank's own tokenization. From raw text the CRF scores 93.59%, mainly because the live tokenizer does not split attached pronouns.

<p align="center"><img src="docs/assets/evaluation.webp" alt="Evaluation page with model cards and per-label F1" width="800"></p>

## Quick start

Windows PowerShell, Python 3.13:

```powershell
py -3.13 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -e '.[dev]'
& .\.venv\Scripts\python.exe scripts\download_data.py
& .\.venv\Scripts\python.exe scripts\prepare_data.py
& .\.venv\Scripts\python.exe scripts\train.py --model all --max-iterations 50
.\run_local.ps1
```

Open <http://127.0.0.1:8000>. Model weights are not stored in Git. ParsBERT is optional; see below.

<details>
<summary><b>Evaluate and export</b></summary>

```powershell
& .\.venv\Scripts\python.exe scripts\evaluate.py --model all
& .\.venv\Scripts\python.exe scripts\export_site_data.py
```

Training uses official train. Dev is reserved for model selection. Test is used only for final evaluation. The optional Transformer is not downloaded or trained automatically.

</details>

<details>
<summary><b>Run the ParsBERT model</b></summary>

The trained ParsBERT artifact is imported locally and is not retrained by this project workflow. Install the optional CPU inference dependencies with `python -m pip install -e '.[transformer]'`, then follow the import steps below. The separate `scripts/train_transformer.py` is for explicitly configured experiments only; it is not part of local integration.

### Import a Colab-trained checkpoint

Copy the exported ZIP into `artifacts/`, then validate and import it locally:

```powershell
& .\.venv\Scripts\python.exe scripts\import_transformer_artifact.py artifacts\PersianMorph-Transformer-Colab-20261223T121548Z.zip
& .\.venv\Scripts\python.exe scripts\export_site_data.py
.\run_local.ps1
```

The importer validates ZIP CRC, the official dataset revision and label mappings, tokenizer files, Safetensors tensor names/shapes/offsets, and saved Test metrics. It installs the model under `artifacts/PersianMorph-Transformer/`; weights and transfer ZIPs are Git-ignored. Local inference uses CPU and local files only. The optional `.[transformer]` runtime dependencies must be installed first. If the server is already open during import, stop it with `Ctrl+C` and restart it so the newly imported model is loaded.

</details>

<details>
<summary><b>API endpoints and offline use</b></summary>

Stop with `Ctrl+C`. The API binds only to `127.0.0.1`:

- `GET /health`
- `GET /api/models`
- `POST /api/tag`
- `POST /api/compare` (all models on one sentence)
- `POST /api/codemix` (Persian–English text)
- `POST /api/classic` (textbook analyses and sentence warnings)
- `POST /api/chapter7` (full trace of the chapter 7 algorithms)

For offline use, open `dist/PersianMorph-Studio.html` directly. Live tagging requires the local server; offline mode does not fabricate predictions.

</details>

<details>
<summary><b>Detailed evaluation and challenge set</b></summary>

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

</details>

<details>
<summary><b>Tests</b></summary>

```powershell
& .\.venv\Scripts\python.exe -m pytest -q
& .\.venv\Scripts\python.exe -m ruff check .
& .\.venv\Scripts\python.exe -m pip check
```

</details>

## Data and provenance

- Dataset: `UD Persian-PerDT`
- Repository: https://github.com/UniversalDependencies/UD_Persian-PerDT
- Documentation: https://universaldependencies.org/treebanks/fa_perdt/
- License: `CC BY-SA 4.0`
- Verified revision: `c64afd049f719f017892b1885fcec93633e2dbe7`

Official raw files are under `data/raw/`. Provenance and SHA-256 values are recorded in `data/raw/SOURCE.json`.

Current corpus totals: 29,107 sentences and 501,776 words across train/dev/test, with 16 dynamic UPOS labels.

## Limitations

- The interactive tokenizer is lightweight and may differ from expert corpus segmentation.
- Normalization is conservative and does not perform morphological segmentation.
- The imported Transformer weights are local artifacts, ignored by Git, and are not embedded into the standalone HTML.
- Per-token scores are model distributions (CRF marginals, ParsBERT softmax), not guarantees of correctness; the baseline has none.
- The parsers' grammar and verb lexicon are small and hand written; long sentences may parse only partially.
- Sentence warnings cover only a few cases and are not a grammar checker.

## Textbook lab and cinema mode

The web app also illustrates chapters 1-7 of J. Allen, *Natural Language Understanding* (2nd ed.) on the input sentence:
bigram HMM with forward/backward, finite-state affix analysis, top-down, chart and transition-network parsing,
feature unification, verb frames and relative clauses, shift-reduce parsing, PCFG and best-first parsing.
The grammars and verb lexicon are small and hand written, and the PCFG is counted on trees produced by the project's
own parser. These views are teaching aids and do not change the tagger output. The HMM and PCFG are built from
`data/raw` on first use and cached in `checkpoints/models/`.

## Documentation

| Document | Content |
|---|---|
| [مستند علمی پروژه](docs/PROJECT_FA.md) | Full scientific write-up in Persian (also in the app, «مستندات») |
| [دستور زبان و نمادها](docs/GRAMMAR_FA.md) | Every context-free rule and symbol explained |
| [User guide](docs/USER_GUIDE.md) | Using the web app |
| [Methodology](docs/METHODOLOGY.md) | Data, models and metrics |
| [Model card](docs/MODEL_CARD.md) | Scores, intended use and limits |
| [Dataset card](docs/DATASET_CARD.md) | UD Persian-PerDT provenance |
| [گزارش فارسی](docs/REPORT_FA.md) | Error analysis in Persian |

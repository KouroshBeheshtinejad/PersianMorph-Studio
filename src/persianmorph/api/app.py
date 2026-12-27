from __future__ import annotations

import functools
import importlib.util
import json
import time
from pathlib import Path
from threading import RLock

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from persianmorph import codemix
from persianmorph.classic import book, chapter7, chart, morphology
from persianmorph.classic.hmm import HMMTagger
from persianmorph.data.conllu import read_conllu, word_sequences
from persianmorph.models.baseline import MajorityBaseline
from persianmorph.models.crf import CRFTagger
from persianmorph.models.transformer import TransformerTagger
from persianmorph.preprocessing.clitics import tokenize_with_clitics
from persianmorph.preprocessing.persian import normalize_text, normalize_token, tokenize

ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = ROOT / "checkpoints" / "models"
METRIC_DIR = ROOT / "outputs" / "metrics"
WEB_FILE = ROOT / "web" / "index.html"
DIST_FILE = ROOT / "dist" / "PersianMorph-Studio.html"
app = FastAPI(title="PersianMorph Studio API", version="1.0.0", docs_url=None, redoc_url=None)
_model_cache: dict[str, object] = {}
_cache_lock = RLock()


class TagRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    model_id: str = Field(default="crf", pattern="^(majority|crf|transformer)$")
    split_clitics: bool = False


class CompareRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    split_clitics: bool = False


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, error: RequestValidationError):
    del request
    return JSONResponse(
        status_code=422,
        content={
            "error": {"code": "invalid_request", "message": "Request validation failed", "details": error.errors()}
        },
    )


def model_status(model_id: str) -> dict:
    metadata_path = MODEL_DIR / f"{model_id}.metadata.json"
    metric_path = METRIC_DIR / f"{model_id}_test.json"
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        artifact = ROOT / metadata.get("artifact", "")
        status = metadata.get("status", "NOT TRAINED") if artifact.is_file() or artifact.is_dir() else "NOT TRAINED"
        reason = None if status == "TRAINED" else "Checkpoint artifact is missing."
    else:
        metadata = {}
        status = "NOT TRAINED"
        reason = "No trained checkpoint is available."
    metrics = json.loads(metric_path.read_text(encoding="utf-8")) if metric_path.is_file() else None
    if metrics is not None:
        metrics.setdefault("training_seconds", metadata.get("training_seconds"))
    error_path = ROOT / "outputs" / "reports" / f"{model_id}_test_errors.json"
    errors = json.loads(error_path.read_text(encoding="utf-8")) if error_path.is_file() else None
    if model_id == "transformer" and status != "TRAINED":
        reason = "Optional Transformer weights are not installed or trained."
    runtime_available = model_id != "transformer" or all(
        importlib.util.find_spec(package) is not None for package in ("torch", "transformers", "safetensors")
    )
    if model_id == "transformer" and status == "TRAINED" and not runtime_available:
        reason = "Checkpoint is imported, but optional CPU inference dependencies are not installed."
    return {
        "model_id": model_id,
        "status": "EVALUATED" if metrics else status,
        "trained": status == "TRAINED",
        "inference_available": status == "TRAINED" and runtime_available,
        "metadata": metadata,
        "metrics": metrics,
        "errors": errors,
        "reason": reason,
    }


def load_model(model_id: str):
    with _cache_lock:
        if model_id in _model_cache:
            return _model_cache[model_id]
        status = model_status(model_id)
        if not status["trained"]:
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "model_unavailable",
                    "model_id": model_id,
                    "status": status["status"],
                    "message": status["reason"],
                },
            )
        if not status["inference_available"]:
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "inference_runtime_missing",
                    "model_id": model_id,
                    "message": status["reason"],
                },
            )
        if model_id == "majority":
            model = MajorityBaseline.load(MODEL_DIR / "majority.json")
        elif model_id == "crf":
            model = CRFTagger.load(MODEL_DIR / "crf.joblib")
        else:
            metadata = status["metadata"]
            model = TransformerTagger.load(ROOT / metadata["artifact"], max_length=int(metadata.get("max_length", 256)))
        _model_cache[model_id] = model
        return model


@app.get("/health")
def health():
    return {"status": "ok", "service": "persianmorph-studio", "local_only": True}


@app.get("/api/models")
def models():
    return {"models": [model_status(model_id) for model_id in ("majority", "crf", "transformer")]}


@app.post("/api/tag")
def tag(request: TagRequest):
    tokens = (tokenize_with_clitics if request.split_clitics else tokenize)(request.text)
    if not tokens:
        raise HTTPException(
            status_code=422,
            detail={"code": "empty_token_sequence", "message": "Enter at least one word or punctuation token."},
        )
    model = load_model(request.model_id)
    started = time.perf_counter()
    normalized_tokens = [token.normalized for token in tokens]
    if request.model_id == "crf":
        model_trace = model.explain_one(normalized_tokens)
        predictions = model_trace["predicted"]
    elif request.model_id == "transformer":
        model_trace = model.predict_one_with_trace(normalized_tokens)
        predictions = model_trace["predictions"]
    else:
        predictions = model.predict_one(normalized_tokens)
        model_trace = {
            "model_id": "majority",
            "predicted": predictions,
            "features": None,
            "marginal_distributions": None,
            "active_state_weights": None,
            "transition_weights": None,
            "score_type": "No model score is available.",
        }
    latency_ms = (time.perf_counter() - started) * 1000
    if len(predictions) != len(tokens):
        raise HTTPException(
            status_code=500,
            detail={"code": "alignment_error", "message": "Model output did not align with input tokens."},
        )
    normalized_text = normalize_text(request.text)
    return {
        "model_id": request.model_id,
        "source": "live_prediction",
        "latency_ms": latency_ms,
        "trace": {
            "original_text": request.text,
            "normalized_text": normalized_text,
            "normalization_changes": {
                "unicode_normalization": normalized_text != request.text,
                "arabic_persian_character_mapping": any(normalize_token(ch) != ch for ch in request.text),
                "zwnj_preserved": "\u200c" in request.text,
            },
            "model": model_trace,
        },
        "tokens": [
            {
                "index": token.index,
                "surface": token.surface,
                "normalized": token.normalized,
                "start": token.start,
                "end": token.end,
                "predicted_upos": prediction,
                "score": (
                    max(model_trace["per_word_distributions"][token.index].values())
                    if request.model_id == "transformer"
                    else None
                ),
            }
            for token, prediction in zip(tokens, predictions)
        ],
    }


def _top(row: dict[str, float], count: int = 3) -> list:
    return sorted(([tag, float(value)] for tag, value in row.items()), key=lambda item: -item[1])[:count]


def _compare_one(model_id: str, words: list[str]) -> dict:
    """Tags of one model plus, per word, its three most probable tags when the model has probabilities."""
    if model_id == "hmm":
        result = load_hmm().analyze(words)
        probabilities = [_top(dict(zip(result["tags"], row))) for row in result["posterior"]]
        return {"tags": result["predicted"], "probabilities": probabilities}
    model = load_model(model_id)
    if model_id == "crf":
        trace = model.explain_one(words)
        return {"tags": trace["predicted"], "probabilities": [_top(row) for row in trace["marginal_distributions"]]}
    if model_id == "transformer":
        trace = model.predict_one_with_trace(words)
        return {"tags": trace["predictions"], "probabilities": [_top(row) for row in trace["per_word_distributions"]]}
    return {"tags": model.predict_one(words), "probabilities": None}


@app.post("/api/compare")
def compare(request: CompareRequest):
    """Run every available model on the same tokens. A missing model is reported, never imitated."""
    tokens = (tokenize_with_clitics if request.split_clitics else tokenize)(request.text)
    if not tokens or len(tokens) > 120:
        raise HTTPException(
            status_code=422,
            detail={"code": "bad_length", "message": "Enter between 1 and 120 tokens to compare."},
        )
    words = [token.normalized for token in tokens]
    results = {}
    for model_id in ("majority", "hmm", "crf", "transformer"):
        try:
            results[model_id] = {"available": True, **_compare_one(model_id, words)}
        except HTTPException as error:
            results[model_id] = {"available": False, "reason": error.detail.get("message")}
    return {
        "text": request.text,
        "split_clitics": request.split_clitics,
        "tokens": [{"surface": token.surface, "normalized": token.normalized} for token in tokens],
        "models": results,
    }


@app.post("/api/codemix")
def code_mixed(request: CompareRequest):
    """The model comparison plus, per token, its script and whether the train split has seen it."""
    result = compare(request)
    try:
        vocabulary = load_hmm().emissions
    except HTTPException:
        vocabulary = None
    flags = codemix.describe([token["normalized"] for token in result["tokens"]], vocabulary)
    result["tokens"] = [token | flag for token, flag in zip(result["tokens"], flags)]
    return result


class ClassicRequest(BaseModel):
    words: list[str] = Field(min_length=1, max_length=600)
    tags: list[str] = Field(min_length=1, max_length=600)


def load_hmm() -> HMMTagger:
    """Load the textbook HMM, counting it from the train split the first time (a few seconds)."""
    with _cache_lock:
        if "hmm" not in _model_cache:
            path = MODEL_DIR / "hmm.json"
            train = ROOT / "data" / "raw" / "fa_perdt-ud-train.txt"
            if path.is_file():
                _model_cache["hmm"] = HMMTagger.load(path)
            elif train.is_file():
                model = HMMTagger.fit(*zip(*word_sequences(read_conllu(train))))
                model.save(path)
                _model_cache["hmm"] = model
            else:
                raise HTTPException(
                    status_code=409,
                    detail={"code": "model_unavailable", "message": "Run scripts/download_data.py first."},
                )
        return _model_cache["hmm"]


def load_pcfg() -> list:
    with _cache_lock:
        if "pcfg" not in _model_cache:
            train = ROOT / "data" / "raw" / "fa_perdt-ud-train.txt"
            cache = MODEL_DIR / "pcfg.json"
            sentences = word_sequences(read_conllu(train)) if train.is_file() and not cache.is_file() else []
            _model_cache["pcfg"] = book.estimate_pcfg(sentences, cache)
        return _model_cache["pcfg"]


@app.post("/api/classic")
def classic(request: ClassicRequest):
    if len(request.words) != len(request.tags):
        raise HTTPException(status_code=422, detail={"code": "alignment_error", "message": "words and tags differ."})
    model = load_hmm()
    words = [normalize_token(word) for word in request.words]
    return {
        "hmm": model.analyze(words[:80]),
        "morphology": [morphology.analyze_word(word, model.emissions) for word in words],
        "syntax": chart.parse(words, request.tags),
        "book": book.analyze(words, request.tags, load_pcfg()),
    }


class Chapter7Request(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    split_clitics: bool = False


def load_chapter7_tables() -> tuple[dict, dict]:
    """Trigram and context-rule counts from train, counted on first use and cached next to the HMM."""
    with _cache_lock:
        if "chapter7" not in _model_cache:
            train = ROOT / "data" / "raw" / "fa_perdt-ud-train.txt"
            paths = (MODEL_DIR / "trigram.json", MODEL_DIR / "context_rules.json")
            if not train.is_file() and not all(path.is_file() for path in paths):
                raise HTTPException(
                    status_code=409,
                    detail={"code": "model_unavailable", "message": "Run scripts/download_data.py first."},
                )
            sentences = functools.cache(lambda: list(word_sequences(read_conllu(train))))
            _model_cache["chapter7"] = (
                chapter7.cached(paths[0], lambda: chapter7.count_trigrams([tags for _, tags in sentences()])),
                chapter7.cached(paths[1], lambda: chapter7.count_context_rules(sentences())),
            )
        return _model_cache["chapter7"]


@app.post("/api/chapter7")
def chapter7_lab(request: Chapter7Request):
    """Full trace of every chapter 7 algorithm for one sentence."""
    tokens = (tokenize_with_clitics if request.split_clitics else tokenize)(request.text)
    if not tokens or len(tokens) > chapter7.MAX_TOKENS:
        raise HTTPException(
            status_code=422,
            detail={"code": "bad_length", "message": f"Enter between 1 and {chapter7.MAX_TOKENS} tokens."},
        )
    model = load_hmm()
    trigrams, context = load_chapter7_tables()
    result = chapter7.analyze(model, [token.normalized for token in tokens], trigrams, load_pcfg(), context)
    return result | {
        "text": request.text,
        "split_clitics": request.split_clitics,
        "surfaces": [token.surface for token in tokens],
    }


@app.get("/")
def studio():
    entry = DIST_FILE if DIST_FILE.is_file() else WEB_FILE
    if not entry.is_file():
        raise HTTPException(status_code=404, detail={"code": "studio_missing", "message": "web/index.html is missing."})
    return FileResponse(entry, media_type="text/html; charset=utf-8")


@app.get("/standalone")
def standalone():
    if not DIST_FILE.is_file():
        raise HTTPException(
            status_code=404,
            detail={
                "code": "export_missing",
                "message": "Run scripts/export_site_data.py to generate the offline export.",
            },
        )
    return FileResponse(DIST_FILE, media_type="text/html; charset=utf-8", filename="PersianMorph-Studio.html")

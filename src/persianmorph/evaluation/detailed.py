"""Detailed evaluation that reports tokenization and classification errors separately.

Two views are produced for every model:

* classification: the model receives the gold tokens, so every error is a tagging error;
* end_to_end: the model receives the live tokenizer output. Gold tokens whose character
  span is not reproduced stay in the denominator and are counted as errors.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from persianmorph.data.conllu import ConlluSentence
from persianmorph.evaluation.metrics import classification_metrics
from persianmorph.preprocessing.persian import tokenize

UNALIGNED = "<UNALIGNED>"
FOCUS_CONFUSIONS = (
    ("ADV", "NOUN"),
    ("ADV", "ADJ"),
    ("NOUN", "ADV"),
    ("ADJ", "ADV"),
    ("PRON", "NOUN"),
    ("PRON", "VERB"),
    ("NOUN", "PRON"),
    ("VERB", "PRON"),
)


@dataclass(frozen=True)
class GoldSentence:
    id: str
    text: str
    words: list[str]  # exactly what the model receives in the classification view
    tags: list[str]
    spans: list[tuple[int, int] | None]
    reasons: list[str | None]  # why a span is unavailable
    ambiguous: frozenset[int] = frozenset()
    category: str | None = None


def _locate(text: str, form: str, cursor: int) -> tuple[int, int] | None:
    start = text.find(form, cursor)
    return None if start < 0 else (start, start + len(form))


def load_challenge(path: str | Path) -> list[GoldSentence]:
    sentences = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if len(row["tokens"]) != len(row["upos"]):
            raise ValueError(f"{row['id']}: tokens and tags differ in length")
        spans, cursor = [], 0
        for form in row["tokens"]:
            span = _locate(row["text"], form, cursor)
            if span is None:
                raise ValueError(f"{row['id']}: token {form!r} is not in the sentence text")
            spans.append(span)
            cursor = span[1]
        # The same normalization the live pipeline applies before inference.
        words = [tokenize(form)[0].normalized for form in row["tokens"]]
        sentences.append(
            GoldSentence(
                row["id"],
                row["text"],
                words,
                row["upos"],
                spans,
                [None] * len(spans),
                frozenset(item["index"] for item in row.get("ambiguous", [])),
                row.get("category"),
            )
        )
    return sentences


def from_conllu(sentences: Sequence[ConlluSentence]) -> list[GoldSentence]:
    """Gold sentences from a treebank split. Word forms are passed to models unchanged."""
    result = []
    for number, sentence in enumerate(sentences):
        text = sentence.text or " ".join(word.form for word in sentence.words)
        words, tags, spans, reasons = [], [], [], []
        cursor, covered = 0, set()
        parts: dict[int, tuple[int, int]] = {}
        forms = {int(row.token_id): row.form for row in sentence.rows if row.is_word}
        for row in sentence.rows:
            if row.is_multiword_token:
                first, last = (int(part) for part in row.token_id.split("-"))
                covered.update(range(first, last + 1))
                span = _locate(text, row.form, cursor)
                cursor = span[1] if span else cursor
                # When the words spell the surface exactly, each word has its own span inside it.
                pieces = [forms.get(number, "") for number in range(first, last + 1)]
                if span and "".join(pieces) == row.form:
                    start = span[0]
                    for number, piece in zip(range(first, last + 1), pieces):
                        parts[number] = (start, start + len(piece))
                        start += len(piece)
                continue
            if not row.is_word or row.upos is None:
                continue
            span, reason = parts.get(int(row.token_id)), "multiword_token_split_in_treebank"
            if int(row.token_id) not in covered:
                span = _locate(text, row.form, cursor)
                reason = None if span else "form_not_found_in_text"
                cursor = span[1] if span else cursor
            words.append(row.form)
            tags.append(row.upos)
            spans.append(span)
            reasons.append(reason)
        if words:
            result.append(GoldSentence(sentence.sentence_id or str(number), text, words, tags, spans, reasons))
    return result


def _class_errors(metrics: dict) -> dict:
    labels = metrics["confusion_matrix"]["labels"]
    rows = metrics["confusion_matrix"]["values"]
    result = {}
    for index, label in enumerate(labels):
        support = sum(rows[index])
        if support:
            errors = support - rows[index][index]
            result[label] = {"support": support, "errors": errors, "error_rate": errors / support}
    return result


def _focus(gold: Sequence[str], predicted: Sequence[str]) -> dict:
    pairs = Counter(zip(gold, predicted))
    support = Counter(gold)
    return {
        f"{actual}->{guess}": {
            "count": pairs[(actual, guess)],
            "rate_of_gold_class": pairs[(actual, guess)] / support[actual] if support[actual] else None,
        }
        for actual, guess in FOCUS_CONFUSIONS
    }


def evaluate_classification(model, gold: Sequence[GoldSentence], labels: Sequence[str]) -> tuple[dict, list]:
    predicted = model.predict([sentence.words for sentence in gold])
    if len(predicted) != len(gold) or any(len(p) != len(g.tags) for p, g in zip(predicted, gold)):
        raise ValueError("Model did not return exactly one tag per gold token")
    flat_gold = [tag for sentence in gold for tag in sentence.tags]
    flat_predicted = [tag for sentence in predicted for tag in sentence]
    metrics = classification_metrics(flat_gold, flat_predicted, labels=labels)
    # Macro scores over the classes that occur in this gold set, so absent classes do not add zeros.
    present = sorted(set(flat_gold))
    for name in ("precision", "recall", "f1"):
        metrics[f"macro_{name}"] = sum(metrics["per_class"][label][name] for label in present) / len(present)
    metrics["macro_classes"] = present
    metrics["class_errors"] = _class_errors(metrics)
    metrics["focus_confusions"] = _focus(flat_gold, flat_predicted)
    clear = [
        (tag, guess)
        for sentence, guesses in zip(gold, predicted)
        for index, (tag, guess) in enumerate(zip(sentence.tags, guesses))
        if index not in sentence.ambiguous
    ]
    if len(clear) != len(flat_gold):
        metrics["excluding_ambiguous"] = {
            "tokens": len(clear),
            "accuracy": sum(a == b for a, b in clear) / len(clear) if clear else None,
        }
    categories: dict[str, list[int]] = {}
    errors = []
    for sentence, guesses in zip(gold, predicted):
        for index, (word, tag, guess) in enumerate(zip(sentence.words, sentence.tags, guesses)):
            if sentence.category:
                bucket = categories.setdefault(sentence.category, [0, 0])
                bucket[0] += tag == guess
                bucket[1] += 1
            if tag != guess:
                errors.append(
                    {
                        "sentence_id": sentence.id,
                        "index": index,
                        "word": word,
                        "gold": tag,
                        "predicted": guess,
                        "ambiguous": index in sentence.ambiguous,
                        "text": sentence.text,
                    }
                )
    if categories:
        metrics["by_category"] = {
            name: {"tokens": total, "accuracy": right / total} for name, (right, total) in categories.items()
        }
    metrics["errors"] = errors
    return metrics, predicted


def evaluate_tokenization(gold: Sequence[GoldSentence], tokenizer=tokenize) -> dict:
    total = matched = live_total = 0
    reasons: Counter[str] = Counter()
    mismatches = []
    for sentence in gold:
        live = tokenizer(sentence.text)
        live_spans = {(token.start, token.end) for token in live}
        live_total += len(live)
        total += len(sentence.tags)
        missed = []
        for word, span, reason in zip(sentence.words, sentence.spans, sentence.reasons):
            if span is not None and span in live_spans:
                matched += 1
            else:
                reasons[reason or "boundary_mismatch"] += 1
                missed.append(word)
        if missed:
            mismatches.append(
                {
                    "sentence_id": sentence.id,
                    "text": sentence.text,
                    "unmatched_gold_tokens": missed,
                    "live_tokens": [token.surface for token in live],
                }
            )
    precision = matched / live_total if live_total else 0.0
    recall = matched / total if total else 0.0
    return {
        "gold_tokens": total,
        "live_tokens": live_total,
        "matched_tokens": matched,
        "unmatched_gold_tokens": total - matched,
        "unmatched_by_reason": dict(reasons),
        "boundary_precision": precision,
        "boundary_recall": recall,
        "boundary_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "sentences_with_mismatch": len(mismatches),
        "mismatches": mismatches[:200],
    }


def evaluate_end_to_end(model, gold: Sequence[GoldSentence], tokenizer=tokenize) -> dict:
    live = [tokenizer(sentence.text) for sentence in gold]
    predicted = model.predict([[token.normalized for token in tokens] for tokens in live])
    support: Counter[str] = Counter()
    guessed: Counter[str] = Counter()
    correct: Counter[str] = Counter()
    unaligned: Counter[str] = Counter()
    for sentence, tokens, guesses in zip(gold, live, predicted):
        by_span = {(token.start, token.end): guess for token, guess in zip(tokens, guesses)}
        guessed.update(guesses)
        for tag, span in zip(sentence.tags, sentence.spans):
            support[tag] += 1
            guess = by_span.get(span, UNALIGNED) if span is not None else UNALIGNED
            if guess == UNALIGNED:
                unaligned[tag] += 1
            elif guess == tag:
                correct[tag] += 1
    per_class = {}
    for label in sorted(support):
        precision = correct[label] / guessed[label] if guessed[label] else 0.0
        recall = correct[label] / support[label]
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "support": support[label],
            "unaligned": unaligned[label],
        }
    total = sum(support.values())
    return {
        "gold_tokens": total,
        "unaligned_gold_tokens": sum(unaligned.values()),
        "accuracy": sum(correct.values()) / total if total else None,
        "macro_f1": sum(item["f1"] for item in per_class.values()) / len(per_class) if per_class else None,
        "per_class": per_class,
    }


def compare_models(gold: Sequence[GoldSentence], predictions: dict[str, list]) -> dict:
    """Direct token-by-token comparison of every pair of evaluated models."""
    result = {}
    names = list(predictions)
    for position, first in enumerate(names):
        for second in names[position + 1 :]:
            counts: Counter[str] = Counter()
            disagreements = []
            for sentence, a_tags, b_tags in zip(gold, predictions[first], predictions[second]):
                for word, tag, a, b in zip(sentence.words, sentence.tags, a_tags, b_tags):
                    key = ("both_correct" if b == tag else f"only_{first}_correct") if a == tag else (
                        f"only_{second}_correct" if b == tag else "both_wrong"
                    )
                    counts[key] += 1
                    if a != b and len(disagreements) < 300:
                        disagreements.append(
                            {"sentence_id": sentence.id, "word": word, "gold": tag, first: a, second: b}
                        )
            result[f"{first}_vs_{second}"] = {"counts": dict(counts), "disagreements": disagreements}
    return result

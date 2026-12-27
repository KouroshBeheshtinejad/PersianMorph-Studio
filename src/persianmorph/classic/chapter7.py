"""Every algorithm of chapter 7 of J. Allen, Natural Language Understanding (2nd ed.), with its full trace.

All counts come from the PerDT train split. The page rebuilds each product and sum from the numbers
returned here, so nothing shown to the reader is computed by a different method than the result.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from itertools import product
from pathlib import Path

from persianmorph.classic import book, chart
from persianmorph.classic.hmm import START, HMMTagger
from persianmorph.preprocessing.persian import normalize_token

MAX_TOKENS = 20
TRANSITION_ADD = 0.01  # same smoothing as HMMTagger.transition
LEXICAL_ADD = 1e-6  # same smoothing as HMMTagger.lexical
LAMBDAS = (0.1, 0.3, 0.6)  # unigram, bigram, trigram weights: fixed for teaching, not tuned
CONTEXT_WEIGHT = 1.0  # backoff strength of the context-dependent rule probabilities
# Unary rules only point from a later label to an earlier one in this order.
LABEL_ORDER = ("NOM", "NP", "V", "OBJ", "PP", "SBAR", "VP", "COMP", "S")


# ── tables counted once from train ───────────────────────────────────────────
def count_trigrams(labels: Sequence[Sequence[str]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for tags in labels:
        padded = [START, START, *tags]
        for a, b, c in zip(padded, padded[1:], padded[2:]):
            counts[f"{a} {b} {c}"] += 1
    return dict(counts)


def count_context_rules(sentences, limit: int = 4000) -> dict:
    """How often each grammar rule starts with each word, on trees our own chart parser prefers."""
    rules: Counter[str] = Counter()
    heads: Counter[str] = Counter()
    used = 0
    for words, tags in sentences:
        if len(words) > 12:
            continue
        result = chart.parse(words, tags)
        if not result["complete"]:
            continue
        todo = list(result["roots"])
        while todo:
            node = result["constituents"][todo.pop()]
            if node["rule"] is not None:
                word = normalize_token(words[node["start"]])
                rules[f"{node['rule']} {word}"] += 1
                heads[f"{chart.GRAMMAR[node['rule']][0]} {word}"] += 1
                todo.extend(node["children"])
        used += 1
        if used >= limit:
            break
    return {"rules": dict(rules), "heads": dict(heads)}


def unknown_word_detail(model: HMMTagger, source: str) -> dict | None:
    """The counts behind the ending-based estimate of a word that is not in the train split."""
    if not source.startswith("suffix:"):
        return None
    ending = source.removeprefix("suffix:")
    counts = model.suffixes.get(ending, {})
    return {"ending": ending, "counts": counts, "total": sum(counts.values()) or 1,
            "hapax": sum(model.suffixes.get("", {}).values())}


def cached(path: Path, build):
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    value = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    return value


# ── 7.3 Viterbi, 7.4 forward and backward ────────────────────────────────────
def viterbi(start: list, matrix: list, lexical: list) -> dict:
    size = range(len(start))
    score = [[start[i] * lexical[0][i] for i in size]]
    back = [[-1] * len(start)]
    for row in lexical[1:]:
        last = score[-1]
        best = [max(size, key=lambda j: last[j] * matrix[j][i]) for i in size]
        score.append([last[best[i]] * matrix[best[i]][i] * row[i] for i in size])
        back.append(best)
    path = [max(size, key=lambda i: score[-1][i])]
    for pointers in reversed(back[1:]):
        path.append(pointers[path[-1]])
    path.reverse()
    return {"score": score, "back": back, "path": path, "probability": score[-1][path[-1]]}


def forward_backward(start: list, matrix: list, lexical: list) -> dict:
    size = range(len(start))
    alpha = [[start[i] * lexical[0][i] for i in size]]
    for row in lexical[1:]:
        alpha.append([sum(alpha[-1][j] * matrix[j][i] for j in size) * row[i] for i in size])
    beta = [[1.0] * len(start)]
    for row in reversed(lexical[1:]):
        beta.append([sum(matrix[i][j] * row[j] * beta[-1][j] for j in size) for i in size])
    beta.reverse()
    total = sum(alpha[-1])
    gamma = [[a * b / total for a, b in zip(alpha_row, beta_row)] for alpha_row, beta_row in zip(alpha, beta)]
    return {"alpha": alpha, "beta": beta, "gamma": gamma, "probability": total}


def trigram(model: HMMTagger, lexical: list, counts: dict[str, int], lambdas=LAMBDAS) -> dict:
    """Viterbi over pairs of tags with linear interpolation of unigram, bigram and trigram estimates."""
    tags = model.tags
    total = sum(model.tag_counts.values())
    contexts: Counter[str] = Counter()
    for key, value in counts.items():
        contexts[key.rsplit(" ", 1)[0]] += value
    bigram_totals = {prev: sum(row.values()) for prev, row in model.transitions.items()}

    def parts(a: str, b: str, c: str) -> dict:
        seen = counts.get(f"{a} {b} {c}", 0)
        context = contexts.get(f"{a} {b}", 0)
        values = {
            "unigram": model.tag_counts[c] / total,
            "bigram": model.transitions.get(b, {}).get(c, 0) / max(bigram_totals.get(b, 0), 1),
            "trigram": seen / context if context else 0.0,
        }
        values["p"] = sum(weight * values[k] for weight, k in zip(lambdas, ("unigram", "bigram", "trigram")))
        return values | {"trigram_count": seen, "context_count": context}

    score = {(START, c): parts(START, START, c)["p"] * lexical[0][i] for i, c in enumerate(tags)}
    back: list[dict] = []
    for row in lexical[1:]:
        following: dict = {}
        pointers: dict = {}
        for (a, b), value in score.items():
            for (i, c) in enumerate(tags):
                candidate = value * parts(a, b, c)["p"] * row[i]
                if candidate > following.get((b, c), -1.0):
                    following[(b, c)], pointers[(b, c)] = candidate, a
        score = following
        back.append(pointers)
    state = max(score, key=score.get)
    probability = score[state]
    path = [state[1]]
    for pointers in reversed(back):
        path.append(state[0])
        state = (pointers[state], state[0])
    path.reverse()
    steps = []
    history = [START, START]
    for position, tag in enumerate(path):
        steps.append(
            parts(history[-2], history[-1], tag)
            | {"history": history[-2:], "tag": tag, "lexical": lexical[position][tags.index(tag)]}
        )
        history.append(tag)
    return {"lambdas": list(lambdas), "path": path, "probability": probability, "steps": steps}


# ── 7.5 inside probabilities, 7.6 best-first, 7.7 context-dependent ──────────
def inside(categories: Sequence[str], table: list) -> dict:
    """Sum (inside) and maximum (best tree) probability of every constituent over every span."""
    total: dict[tuple[str, int, int], float] = {}
    best: dict[tuple[str, int, int], float] = {}
    cells: list[dict] = []
    size = len(categories)

    def splits(start: int, end: int, parts: int):
        for inner in product(range(start + 1, end), repeat=parts - 1):
            edges = (start, *inner, end)
            if all(left < right for left, right in zip(edges, edges[1:])):
                yield edges

    for length in range(1, size + 1):
        for start in range(size - length + 1):
            end = start + length
            if length == 1:
                total[(categories[start], start, end)] = best[(categories[start], start, end)] = 1.0
            for label in LABEL_ORDER:
                derivations = []
                summed, highest = 0.0, 0.0
                for rule, (lhs, rhs) in enumerate(chart.GRAMMAR):
                    if lhs != label or len(rhs) > length:
                        continue
                    for edges in splits(start, end, len(rhs)):
                        keys = [(symbol, edges[i], edges[i + 1]) for i, symbol in enumerate(rhs)]
                        if not all(key in total for key in keys):
                            continue
                        value = high = table[rule][1]
                        for key in keys:
                            value *= total[key]
                            high *= best[key]
                        summed += value
                        highest = max(highest, high)
                        derivations.append(
                            {"rule": rule, "value": value, "children": [[*key, total[key]] for key in keys]}
                        )
                if derivations:
                    total[(label, start, end)] = summed
                    best[(label, start, end)] = highest
                    cells.append(
                        {"label": label, "start": start, "end": end, "inside": summed, "best": highest,
                         "derivations": derivations}
                    )
    return {"cells": cells, "probability": total.get(("S", 0, size)), "best": best.get(("S", 0, size))}


def analyze(
    model: HMMTagger,
    words: Sequence[str],
    trigram_counts: dict[str, int],
    pcfg: list,
    context: dict,
) -> dict:
    if not words or len(words) > MAX_TOKENS:
        raise ValueError(f"Enter between 1 and {MAX_TOKENS} tokens.")
    words = [normalize_token(word) for word in words]
    tags = model.tags
    size = range(len(tags))
    previous = [START, *tags]
    bigram_counts = [[model.transitions.get(a, {}).get(b, 0) for b in tags] for a in previous]
    probabilities = [[model.transition(a, b) for b in tags] for a in previous]
    start, matrix = probabilities[0], probabilities[1:]
    lexical, sources = zip(*(model.lexical(word) for word in words))
    lexical = [list(row) for row in lexical]
    best = viterbi(start, matrix, lexical)
    predicted = [tags[i] for i in best["path"]]

    categories = ["RA" if word == "را" else tag for word, tag in zip(words, predicted)]

    def weight(rule: int, position: int) -> float:
        head = words[position]
        lhs = chart.GRAMMAR[rule][0]
        seen = context["rules"].get(f"{rule} {head}", 0)
        total = context["heads"].get(f"{lhs} {head}", 0)
        return (seen + CONTEXT_WEIGHT * pcfg[rule][1]) / (total + CONTEXT_WEIGHT)

    plain = book.best_first(categories, pcfg)
    dependent = book.best_first(categories, pcfg, weight=weight)
    for popped in dependent["popped"]:
        if popped["rule"] is not None:
            rule, head = popped["rule"], words[popped["start"]]
            popped.update(
                head=head,
                weight=weight(rule, popped["start"]),
                plain=pcfg[rule][1],
                seen=context["rules"].get(f"{rule} {head}", 0),
                total=context["heads"].get(f"{chart.GRAMMAR[rule][0]} {head}", 0),
            )
    return {
        "words": words,
        "tags": tags,
        "predicted": predicted,
        "tag_counts": [model.tag_counts[t] for t in tags],
        "total_words": sum(model.tag_counts.values()),
        "bigram_counts": bigram_counts,
        "context_totals": [sum(model.transitions.get(a, {}).values()) for a in previous],
        "start": start,
        "transitions": matrix,
        "transition_add": TRANSITION_ADD,
        "lexical_add": LEXICAL_ADD,
        "lexical": lexical,
        "sources": list(sources),
        "unknown": [unknown_word_detail(model, source) for source in sources],
        "word_counts": [model.emissions.get(word, {}) for word in words],
        "viterbi": best,
        "forward_backward": forward_backward(start, matrix, lexical),
        "trigram": trigram(model, lexical, trigram_counts),
        "sequences": str(len(size) ** len(words)),
        "parsing": {
            "categories": categories,
            "rules": [
                {"lhs": lhs, "rhs": list(rhs), "count": pcfg[i][0], "prob": pcfg[i][1]}
                for i, (lhs, rhs) in enumerate(chart.GRAMMAR)
            ],
            "inside": inside(categories, pcfg),
            "best_first": plain,
            "context": dependent,
        },
    }

"""Bottom-up chart parser with active arcs (Allen, ch. 3) over predicted UPOS tags.

The grammar is deliberately small and hand written; many real sentences get only a partial parse.
"""

from __future__ import annotations

from collections.abc import Sequence

# Order matters: earlier rules are preferred when a constituent can be built in several ways.
GRAMMAR: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("S", ("NP", "VP")),
    ("S", ("VP",)),
    ("S", ("S", "PUNCT")),
    ("S", ("S", "CCONJ", "S")),
    ("VP", ("V",)),
    ("VP", ("COMP", "VP")),
    ("V", ("VERB",)),
    ("V", ("VERB", "AUX")),
    ("V", ("AUX", "VERB")),
    ("V", ("AUX",)),
    ("COMP", ("OBJ",)),
    ("COMP", ("PP",)),
    ("COMP", ("ADV",)),
    ("COMP", ("ADJ",)),
    ("COMP", ("NP",)),
    ("COMP", ("SBAR",)),
    ("SBAR", ("SCONJ", "S")),
    ("OBJ", ("NP", "RA")),
    ("PP", ("ADP", "NP")),
    ("NP", ("NOM",)),
    ("NP", ("DET", "NOM")),
    ("NP", ("NUM", "NOM")),
    ("NP", ("DET", "NUM", "NOM")),
    ("NOM", ("NOUN",)),
    ("NOM", ("PROPN",)),
    ("NOM", ("PRON",)),
    ("NOM", ("NOM", "ADJ")),
    ("NOM", ("NOM", "SBAR")),
    ("NOM", ("NOM", "NOM")),
    ("NOM", ("NOM", "CCONJ", "NOM")),
)
MAX_TOKENS = 30


def count_trees(constituents: list[dict], roots: list[int]) -> int:
    """Number of distinct trees packed into the chart under the chosen roots."""
    memo: dict[int, int] = {}

    def count(node_id: int) -> int:
        if node_id not in memo:
            memo[node_id] = 0  # guards against a cycle
            node = constituents[node_id]
            total = 0
            for _, children in node["alts"]:
                product = 1
                for child in children:
                    product *= count(child)
                total += product
            memo[node_id] = total if node["alts"] else 1
        return memo[node_id]

    result = 1
    for root in roots:
        result *= count(root)
    return result


def parse(words: Sequence[str], tags: Sequence[str], *, top_down: bool = False) -> dict:
    if len(words) > MAX_TOKENS:
        return {"skipped": f"تجزیه‌ی نحوی تا {MAX_TOKENS} توکن انجام می‌شود."}
    categories = ["RA" if word == "را" else tag for word, tag in zip(words, tags)]
    constituents: list[dict] = []
    index: dict[tuple[str, int, int], int] = {}
    arcs: dict[tuple[int, int, int, int], tuple[int, ...]] = {}  # (rule, dot, start, end) -> children
    waiting: dict[tuple[int, str], list[tuple[int, int, int]]] = {}  # (position, needed) -> arcs
    events: list[dict] = []
    agenda: list[int] = []
    arc_count = 0
    predicted: set[tuple[int, str]] = set()

    def predict(position: int, symbol: str) -> None:
        if not top_down or (position, symbol) in predicted:
            return
        predicted.add((position, symbol))
        for rule, (lhs, rhs) in enumerate(GRAMMAR):
            if lhs == symbol:
                events.append({"type": "arc", "rule": rule, "dot": 0, "start": position, "end": position,
                               "agenda": list(agenda)})
                predict(position, rhs[0])

    def add(label: str, start: int, end: int, rule: int | None, children: tuple[int, ...]) -> None:
        key = (label, start, end)
        if key in index:
            node = constituents[index[key]]
            alternative = [rule, list(children)]
            if rule is not None and alternative not in node["alts"]:
                node["alts"].append(alternative)
                node["ways"] += 1
            better = rule is not None and node["rule"] is not None and rule < node["rule"]
            if better and index[key] not in children and all(c < index[key] for c in children):
                node.update(rule=rule, children=list(children))
            return
        index[key] = len(constituents)
        constituents.append(
            {"label": label, "start": start, "end": end, "rule": rule, "children": list(children), "ways": 1,
             "alts": [] if rule is None else [[rule, list(children)]]}
        )
        agenda.append(index[key])

    def extend(rule: int, dot: int, start: int, end: int, children: tuple[int, ...]) -> None:
        nonlocal arc_count
        lhs, rhs = GRAMMAR[rule]
        if dot == len(rhs):
            add(lhs, start, end, rule, children)
            return
        key = (rule, dot, start, end)
        if key in arcs:
            return
        arcs[key] = children
        arc_count += 1
        events.append({"type": "arc", "rule": rule, "dot": dot, "start": start, "end": end, "agenda": list(agenda)})
        waiting.setdefault((end, rhs[dot]), []).append((rule, dot, start))
        predict(end, rhs[dot])

    predict(0, "S")
    for position, category in enumerate(categories):
        add(category, position, position + 1, None, ())
        while agenda:  # finish all work ending here before reading the next word
            node_id = agenda.pop()
            node = constituents[node_id]
            label, start, end = node["label"], node["start"], node["end"]
            events.append({"type": "constituent", "id": node_id, "agenda": list(agenda)})
            for rule, (_, rhs) in enumerate(GRAMMAR):
                if rhs[0] == label and (not top_down or (start, GRAMMAR[rule][0]) in predicted):
                    extend(rule, 1, start, end, (node_id,))
            for rule, dot, arc_start in list(waiting.get((start, label), [])):
                extend(rule, dot + 1, arc_start, end, (*arcs[(rule, dot, arc_start, start)], node_id))

    # Cover the sentence left to right with the widest constituents (a single S when parsing succeeds).
    priority = {"S": 0, "SBAR": 1, "VP": 2, "OBJ": 3, "PP": 4, "NP": 5, "NOM": 6, "V": 7, "COMP": 8}
    roots, position = [], 0
    while position < len(categories):
        best = max(
            (i for i, c in enumerate(constituents) if c["start"] == position),
            key=lambda i: (constituents[i]["end"], -priority.get(constituents[i]["label"], 9)),
        )
        roots.append(best)
        position = constituents[best]["end"]
    return {
        "trees": count_trees(constituents, roots),
        "categories": categories,
        "rules": [{"lhs": lhs, "rhs": list(rhs)} for lhs, rhs in GRAMMAR],
        "constituents": constituents,
        "events": events,
        "arc_count": arc_count,
        "roots": roots,
        "complete": len(roots) == 1 and constituents[roots[0]]["label"] == "S",
    }

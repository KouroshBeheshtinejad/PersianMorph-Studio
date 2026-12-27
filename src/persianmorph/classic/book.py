"""Interactive companions to chapters 3-7 of J. Allen, Natural Language Understanding (2nd ed.).

Everything here illustrates textbook methods on the predicted tags. The grammars are small and hand written.
"""

from __future__ import annotations

import heapq
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from persianmorph.classic import chart
from persianmorph.classic.verbs import analyze_verb

NOUNS = ("NOUN", "PROPN", "PRON")

# ── ch. 3: top-down depth-first parser (no left recursion) ─────────────────────
TD_GRAMMAR: dict[str, list[list[str]]] = {
    "S": [["CLAUSE", "MORE", "END"]],
    "CLAUSE": [["COMPS", "V"]],
    "MORE": [["CCONJ", "CLAUSE", "MORE"], []],
    "COMPS": [["COMP", "COMPS"], []],
    "COMP": [["PP"], ["NPC"], ["ADV"], ["ADJ"]],
    "NPC": [["NP", "RA"], ["NP"]],
    "PP": [["ADP", "NP"]],
    "NP": [["DET", "NP1"], ["NUM", "NP1"], ["NP1"]],
    "NP1": [["N", "MODS"]],
    "MODS": [["N", "MODS"], ["ADJ", "MODS"], ["CCONJ", "N", "MODS"], ["SCONJ", "CLAUSE", "MODS"], []],
    "N": [["NOUN"], ["PROPN"], ["PRON"]],
    "V": [["VERB", "AUX"], ["VERB"], ["AUX"]],
    "END": [["PUNCT"], []],
}


def top_down(categories: Sequence[str], limit: int = 600) -> dict:
    """Allen's top-down algorithm: a current state plus a list of backup states."""
    states: list[tuple[list[str], int]] = [(["S"], 0)]
    steps: list[dict] = []
    ok = False
    while states and len(steps) < limit:
        symbols, position = states.pop()
        # the newest backup states, top of the stack last, for the data-structure view
        step = {"symbols": symbols, "position": position, "backups": len(states),
                "waiting": [[" ".join(s) or "ε", p] for s, p in states[-7:]]}
        steps.append(step)
        if not symbols:
            if position == len(categories):
                step["action"], ok = "پذیرش: همه‌ی واژه‌ها مصرف شد", True
                break
            step["action"] = "شکست: واژه باقی مانده، برگشت"
            continue
        first, rest = symbols[0], symbols[1:]
        if first in TD_GRAMMAR:
            options = TD_GRAMMAR[first]
            states.extend((option + rest, position) for option in reversed(options))
            step["action"] = f"بازنویسی {first} → {' '.join(options[0]) or 'ε'}"
        elif position < len(categories) and categories[position] == first:
            states.append((rest, position + 1))
            step["action"] = f"تطبیق {first}"
        else:
            step["action"] = f"{first} تطبیق نشد، برگشت"
    return {"steps": steps, "ok": ok, "truncated": bool(states) and not ok and len(steps) >= limit}


# ── ch. 3: recursive transition networks ──────────────────────────────────────
# arcs: (from, to, label). "push X" calls network X, "jump" consumes nothing.
NETWORKS: dict[str, dict] = {
    "S": {"states": ["S0", "S1", "S2", "S3"], "final": ["S2", "S3"], "arcs": [
        ("S0", "S0", "push PP"), ("S0", "S1", "push NP"), ("S1", "S0", "RA"), ("S1", "S0", "jump"),
        ("S0", "S0", "ADV"), ("S0", "S0", "ADJ"), ("S0", "S2", "VERB"), ("S0", "S3", "AUX"),
        ("S2", "S3", "AUX"), ("S2", "S3", "PUNCT"), ("S3", "S3", "PUNCT"),
        ("S2", "S0", "CCONJ"), ("S3", "S0", "CCONJ")]},
    "NP": {"states": ["NP0", "NP1", "NP2"], "final": ["NP2"], "arcs": [
        ("NP0", "NP1", "DET"), ("NP0", "NP1", "NUM"), ("NP0", "NP1", "jump"), ("NP1", "NP2", "NOUN"),
        ("NP1", "NP2", "PROPN"), ("NP1", "NP2", "PRON"), ("NP2", "NP2", "NOUN"), ("NP2", "NP2", "PROPN"),
        ("NP2", "NP2", "PRON"), ("NP2", "NP2", "ADJ"), ("NP2", "NP1", "CCONJ"), ("NP2", "NP2", "push SBAR")]},
    "SBAR": {"states": ["SBAR0", "SBAR1", "SBAR2"], "final": ["SBAR2"], "arcs": [
        ("SBAR0", "SBAR1", "SCONJ"), ("SBAR1", "SBAR2", "push S")]},
    "PP": {"states": ["PP0", "PP1", "PP2"], "final": ["PP2"], "arcs": [
        ("PP0", "PP1", "ADP"), ("PP1", "PP2", "push NP")]},
}


def rtn(categories: Sequence[str], limit: int = 500) -> dict:
    steps: list[dict] = []
    budget = [4000]

    def walk(net: str, state: str, position: int, depth: int, returns: tuple[str, ...] = ()):
        """Yield every position where network ``net`` can finish from ``state``."""
        budget[0] -= 1
        if budget[0] < 0 or depth > 8:
            return
        spec = NETWORKS[net]
        for index, (source, target, label) in enumerate(spec["arcs"]):
            if source != state:
                continue
            record = {"net": net, "arc": index, "from": source, "to": target, "label": label,
                      "position": position, "depth": depth, "returns": list(returns)}
            if label == "jump":
                steps.append(record)
                yield from walk(net, target, position, depth, returns)
            elif label.startswith("push "):
                sub = label[5:]
                steps.append(record | {"kind": "push"})
                for end in walk(sub, sub + "0", position, depth + 1, (*returns, f"{net}:{target}")):
                    steps.append(record | {"kind": "pop", "position": end})
                    yield from walk(net, target, end, depth, returns)
            elif position < len(categories) and categories[position] == label:
                steps.append(record)
                yield from walk(net, target, position + 1, depth, returns)
        if state in spec["final"]:  # longest match first, so finishing is tried last
            yield position

    ok = any(end == len(categories) for end in walk("S", "S0", 0, 0))
    return {"networks": NETWORKS, "steps": steps[:limit], "ok": ok, "truncated": len(steps) > limit}


# ── ch. 4: features and unification ───────────────────────────────────────────
PRONOUNS = {"من": (1, "مفرد"), "تو": (2, "مفرد"), "او": (3, "مفرد"), "وی": (3, "مفرد"), "ما": (1, "جمع"),
            "شما": (2, "جمع"), "ایشان": (3, "جمع"), "آنها": (3, "جمع"), "آن\u200cها": (3, "جمع"),
            "اینها": (3, "جمع"), "این\u200cها": (3, "جمع")}


FUTURE_ENDINGS = {"م": (1, "مفرد"), "ی": (2, "مفرد"), "د": (3, "مفرد"), "یم": (1, "جمع"), "ید": (2, "جمع"),
                  "ند": (3, "جمع")}


def unify(left: dict, right: dict) -> tuple[dict, list[str]]:
    merged, clashes = dict(left), []
    for key, value in right.items():
        if key in merged and merged[key] != value:
            clashes.append(key)
        merged[key] = value
    return merged, clashes


def find_subject(words: Sequence[str], tags: Sequence[str]) -> int | None:
    """First bare noun group: not after a preposition and not marked by را."""
    index = 0
    while index < len(tags):
        if tags[index] in NOUNS:
            end = index
            # A personal pronoun is a whole noun phrase: it does not take the following noun.
            pronoun = words[index] in PRONOUNS
            while not pronoun and end + 1 < len(tags) and tags[end + 1] in (*NOUNS, "ADJ") and words[end + 1] != "را":
                end += 1
            after_preposition = any(tags[i] == "ADP" and words[i] != "را" for i in range(max(0, index - 2), index))
            is_object = end + 1 < len(words) and words[end + 1] == "را"
            is_time = words[index] in ("امروز", "دیروز", "فردا", "امشب", "دیشب")
            if not (after_preposition or is_object or is_time):
                return index
            index = end + 1
        else:
            index += 1
    return None


def agreement(words: Sequence[str], tags: Sequence[str]) -> dict:
    verbs = [i for i, tag in enumerate(tags) if tag in ("VERB", "AUX")]
    if not verbs:
        return {"available": False, "reason": "در این جمله فعلی پیدا نشد."}
    verb_index = verbs[-1]
    analysis = analyze_verb(words[verb_index])
    previous = words[verb_index - 1] if verb_index - 1 in verbs else ""
    if previous.startswith(("خواه", "نخواه")):
        ending = FUTURE_ENDINGS.get(previous.removeprefix("ن").removeprefix("خواه"))
        if analysis and ending:
            analysis = {**analysis, "person": ending[0], "number": ending[1], "tense": "آینده"}
    if analysis is None:
        return {"available": False, "reason": f"فعل «{words[verb_index]}» در واژگان کوچک این بخش نیست."}
    verb_features = {"شخص": analysis["person"], "شمار": analysis["number"]}
    subject_index = find_subject(words, tags)
    # A noun cannot be a first or second person subject: it is an object and the subject is dropped.
    if subject_index is not None and words[subject_index] not in PRONOUNS and verb_features["شخص"] != 3:
        subject_index = None
    subject_features: dict = {}
    if subject_index is not None:
        head = words[subject_index]
        if head in PRONOUNS:
            person, number = PRONOUNS[head]
        else:
            plural = head.endswith(("ها", "های", "هایی", "ان\u200cها"))
            person, number = 3, "جمع" if plural else "مفرد"
        subject_features = {"شخص": person, "شمار": number}
    merged, clashes = unify(subject_features, verb_features)
    note = None
    if clashes == ["شمار"] and subject_features.get("شخص") == 3:
        note = "در فارسی فاعل جمعِ بی‌جان می‌تواند فعل مفرد بگیرد؛ این دستور ساده آن استثنا را نمی‌شناسد."
    return {"available": True, "subject_index": subject_index, "verb_index": verb_index,
            "subject": subject_features, "verb": verb_features, "unified": merged, "clashes": clashes,
            "analysis": analysis, "note": note}


# ── Sentence warnings: advisory only, predicted tags are never changed ───────
def grammar_check(words: Sequence[str], tags: Sequence[str]) -> list[dict]:
    """Conservative checks for incomplete sentences and subject-verb agreement."""
    issues: list[dict] = []
    content = [i for i, tag in enumerate(tags) if tag != "PUNCT"]
    if len(content) < 2:
        return issues
    last = content[-1]
    verbs = [i for i in content if tags[i] in ("VERB", "AUX")]
    if tags[last] in ("ADP", "SCONJ", "CCONJ") or words[last] == "را":
        issues.append({"kind": "incomplete", "level": "warn", "words": [last], "title": "جمله ناتمام به نظر می‌رسد",
                       "text": f"جمله با «{words[last]}» تمام شده و بعد از آن باید چیزی بیاید."})
    if not verbs:
        issues.append({"kind": "noverb", "level": "info", "words": [last], "title": "فعلی پیدا نشد",
                       "text": "یا جمله فعل ندارد (ناقص است)، یا مدل فعل را با برچسب دیگری شناخته است."})
        return issues
    # Agreement is only judged for a single clause; several clauses need a real parser.
    groups = sum(1 for i in verbs if i - 1 not in verbs)
    if groups != 1 or any(tags[i] in ("SCONJ", "CCONJ") for i in content):
        return issues
    result = agreement(words, tags)
    if not result["available"] or not result["clashes"] or result["subject_index"] is None:
        return issues
    subject, verb = result["subject_index"], result["verb_index"]
    pronoun = words[subject] in PRONOUNS
    plural_noun = result["subject"]["شمار"] == "جمع" and result["verb"]["شمار"] == "مفرد"
    # A noun before a verb may be a bare object with a dropped subject ("کتاب خریدم"), so stay silent.
    if not pronoun and not (plural_noun and result["verb"]["شخص"] == 3):
        return issues
    persons = {1: "اول‌شخص", 2: "دوم‌شخص", 3: "سوم‌شخص"}
    parts = [f"{key}: فاعل «{persons.get(result['subject'][key], result['subject'][key])}» و فعل "
             f"«{persons.get(result['verb'][key], result['verb'][key])}»" for key in result["clashes"]]
    text = f"«{words[subject]}» با «{words[verb]}» مطابقت ندارد؛ " + "، ".join(parts) + "."
    if not pronoun:
        text += " اگر فاعل بی‌جان باشد، فعل مفرد در فارسی درست است."
    issues.append({"kind": "agreement", "level": "warn" if pronoun else "info", "words": [subject, verb],
                   "title": "ناسازگاری فاعل و فعل" if pronoun else "مطابقت را بررسی کنید", "text": text})
    return issues


# ── ch. 5: verb frames, relative clauses, questions, passive ──────────────────
QUESTION_WORDS = ("چه", "کی", "کجا", "چرا", "چگونه", "چطور", "کدام", "چند", "چیست", "کیست")


def constructions(words: Sequence[str], tags: Sequence[str]) -> dict:
    frames = []
    for index, (word, tag) in enumerate(zip(words, tags)):
        if tag not in ("VERB", "AUX"):
            continue
        analysis = analyze_verb(word)
        if analysis is None:
            continue
        slots = []
        for slot in analysis["frame"]:
            if slot == "OBJ":
                found = next((i for i in range(index) if words[i] == "را"), None)
                slots.append({"slot": "مفعول (با «را»)", "at": None if found is None else found - 1})
            elif slot == "متمم":
                found = index - 1 if index and tags[index - 1] in ("ADJ", "NOUN", "PROPN", "PRON", "NUM") else None
                slots.append({"slot": "متمم / مسند", "at": found})
            else:
                found = next((i for i in range(index) if words[i] == slot), None)
                slots.append({"slot": f"گروه «{slot}»", "at": None if found is None else found + 1})
        frames.append({"index": index, "analysis": analysis, "slots": slots})

    relatives = []
    for index, word in enumerate(words):
        if word != "که" or index == 0 or tags[index - 1] not in (*NOUNS, "ADJ"):
            continue
        verb = next((i for i in range(index + 1, len(tags)) if tags[i] in ("VERB", "AUX")), None)
        if verb is None:
            continue
        analysis = analyze_verb(words[verb])
        inside = range(index + 1, verb)
        transitive = bool(analysis) and "OBJ" in analysis["frame"]
        overt_subject = any(tags[i] in NOUNS for i in inside)
        object_gap = transitive and overt_subject and not any(words[i] == "را" for i in inside)
        head = index - 1
        while head and tags[head] == "ADJ":
            head -= 1
        relatives.append({"head": head, "marker": index, "verb": verb, "gap": verb if object_gap else index + 1,
                          "role": "مفعول" if object_gap else "فاعل"})

    asked = [i for i, word in enumerate(words) if word in QUESTION_WORDS]
    if "آیا" in words or (words and words[-1] in ("؟", "?") and not asked):
        kind = "پرسش بله/خیر"
    elif asked:
        kind = "پرسش با واژه‌ی پرسشی (فارسی واژه را جابه‌جا نمی‌کند)"
    elif any(t == "VERB" and w.startswith(("ب", "ن")) and w.endswith(("ید", "و")) for w, t in zip(words, tags)):
        kind = "احتمالاً امری"
    else:
        kind = "خبری"
    passive = [[i - 1, i] for i in range(1, len(words))
               if (analyze_verb(words[i]) or {}).get("verb") == "شدن" and words[i - 1].endswith("ه")]
    return {"frames": frames, "relatives": relatives, "type": kind, "question_words": asked, "passive": passive}


# ── ch. 6: deterministic shift-reduce parser with one word of lookahead ───────
def _choose(stack: list[str], ahead: str | None) -> tuple[int, str, str] | None:
    """Return (how many to pop, new symbol, reason), or None to shift."""
    top = stack[-1] if stack else None
    below = stack[-2] if len(stack) > 1 else None
    continues = ahead in (*NOUNS, "ADJ", "CCONJ")
    if top in NOUNS:
        return 1, "NOM", "اسم، هسته‌ی اسمی است"
    if top == "ADJ" and below == "NOM":
        return 2, "NOM", "صفت به اسم پیش از خود می‌چسبد"
    if top == "NOM" and len(stack) > 2 and below == "CCONJ" and stack[-3] == "NOM":
        return 3, "NOM", "دو هسته‌ی همپایه"
    if top == "NOM" and below == "NOM":
        return 2, "NOM", "ترکیب اضافی"
    if top == "NOM" and not continues:
        start = 2 if below in ("DET", "NUM") else 1
        return start, "NP", "نگاه به واژه‌ی بعد: گروه اسمی تمام شده"
    if top == "RA" and below == "NP":
        return 2, "OBJ", "«را» مفعول را می‌بندد"
    if top == "NP" and below == "ADP":
        return 2, "PP", "حرف اضافه + گروه اسمی"
    if top == "NP" and ahead != "RA":
        return 1, "COMP", "نگاه به واژه‌ی بعد: «را» نیست"
    if top in ("OBJ", "PP", "ADV") or (top == "ADJ" and below != "NOM"):
        return 1, "COMP", "متمم فعل"
    if top == "AUX" and below == "VERB":
        return 2, "V", "فعل و فعل کمکی"
    if (top == "VERB" and ahead != "AUX") or top == "AUX":
        return 1, "V", "فعل کامل شد"
    if top == "V":
        return 1, "VP", "فعل، گروه فعلی می‌سازد"
    if top == "VP" and below == "COMP":
        return 2, "VP", "افزودن متمم از راست"
    if top == "S" and below == "CCONJ" and len(stack) > 2 and stack[-3] == "S":
        return 3, "S", "دو جمله‌ی همپایه"
    if top == "VP" and ahead in (None, "PUNCT", "CCONJ"):
        return 1, "S", "جمله کامل شد"
    if top == "PUNCT" and below == "S":
        return 2, "S", "نشانه‌ی پایانی"
    return None


def shift_reduce(categories: Sequence[str]) -> dict:
    stack: list[str] = []
    position, steps = 0, []
    while True:
        ahead = categories[position] if position < len(categories) else None
        choice = _choose(stack, ahead) if stack else None
        if choice:
            count, symbol, reason = choice
            popped = stack[-count:]
            del stack[-count:]
            stack.append(symbol)
            steps.append({"action": "reduce", "text": f"{symbol} ← {' '.join(popped)}", "reason": reason})
        elif ahead is not None:
            stack.append(ahead)
            position += 1
            steps.append({"action": "shift", "text": f"انتقال {ahead}", "reason": "هنوز قانونی آماده نیست"})
        else:
            break
        steps[-1].update(stack=list(stack), position=position)
    return {"steps": steps, "ok": stack == ["S"]}


# ── ch. 7: probabilistic CFG and best-first parsing ───────────────────────────
def estimate_pcfg(sentences, cache: Path | None = None, limit: int = 4000) -> list[list[float]]:
    """[count, probability] per grammar rule, counted on trees our own chart parser prefers.

    This is self-training on a hand-written grammar, not an estimate from a gold constituency treebank.
    """
    if cache and cache.is_file():
        return json.loads(cache.read_text(encoding="utf-8"))
    counts: Counter[int] = Counter()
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
                counts[node["rule"]] += 1
                todo.extend(node["children"])
        used += 1
        if used >= limit:
            break
    totals: Counter[str] = Counter()
    for rule, (lhs, _) in enumerate(chart.GRAMMAR):
        totals[lhs] += counts[rule] + 0.5
    table = [[counts[r], (counts[r] + 0.5) / totals[lhs]] for r, (lhs, _) in enumerate(chart.GRAMMAR)]
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(table), encoding="utf-8")
    return table


def best_first(categories: Sequence[str], table: list[list[float]], limit: int = 3000, weight=None) -> dict:
    """Always expand the most probable waiting constituent; stop at the first S covering everything.

    ``weight(rule, start)`` may replace the fixed rule probability with one that depends on context.
    """
    agenda: list = []
    done: dict[tuple[str, int, int], float] = {}
    arcs: dict[tuple[int, str], list] = {}
    popped: list[dict] = []
    ticket = 0

    def push(prob: float, label: str, start: int, end: int, rule: int | None) -> None:
        nonlocal ticket
        ticket += 1
        heapq.heappush(agenda, (-prob, ticket, label, start, end, rule))

    def extend(rule: int, dot: int, start: int, end: int, prob: float) -> None:
        lhs, rhs = chart.GRAMMAR[rule]
        if dot == len(rhs):
            push(prob, lhs, start, end, rule)
            return
        arcs.setdefault((end, rhs[dot]), []).append((rule, dot, start, prob))
        for (label, left, right), other in list(done.items()):
            if left == end and label == rhs[dot]:
                extend(rule, dot + 1, start, right, prob * other)

    def front() -> list:
        """The most probable waiting entries, best first, for the priority-queue view."""
        return [[label, start, end, -negative] for negative, _, label, start, end, _ in heapq.nsmallest(7, agenda)]

    for index, category in enumerate(categories):
        push(1.0, category, index, index + 1, None)
    goal = None
    while agenda and len(popped) < limit:
        negative, _, label, start, end, rule = heapq.heappop(agenda)
        prob = -negative
        if (label, start, end) in done:
            continue
        done[(label, start, end)] = prob
        popped.append({"label": label, "start": start, "end": end, "prob": prob, "rule": rule,
                       "waiting": len(agenda)})
        if label == "S" and start == 0 and end == len(categories):
            goal = prob
            popped[-1]["queue"] = front()
            break
        for index, (_, rhs) in enumerate(chart.GRAMMAR):
            if rhs[0] == label:
                extend(index, 1, start, end, prob * (weight(index, start) if weight else table[index][1]))
        for waiting_rule, dot, arc_start, arc_prob in list(arcs.get((start, label), [])):
            extend(waiting_rule, dot + 1, arc_start, end, arc_prob * prob)
        popped[-1]["queue"] = front()
    return {"popped": popped, "probability": goal}


def analyze(words: Sequence[str], tags: Sequence[str], table: list[list[float]]) -> dict:
    if len(words) > chart.MAX_TOKENS:
        return {"skipped": f"آزمایشگاه کتاب تا {chart.MAX_TOKENS} توکن کار می‌کند."}
    categories = ["RA" if word == "را" else tag for word, tag in zip(words, tags)]
    syntax = chart.parse(words, tags)
    return {
        "topdown": top_down(categories),
        "rtn": rtn(categories),
        "tdchart": chart.parse(words, tags, top_down=True),
        "agreement": agreement(words, tags),
        "grammar": grammar_check(words, tags),
        "constructions": constructions(words, tags),
        "shiftreduce": shift_reduce(categories),
        "pcfg": {"rules": table, "best": best_first(categories, table), "exhaustive": len(syntax["constituents"])},
    }

"""Rule-based Persian affix analysis drawn as a finite-state network (Allen, ch. 3).

This explains word structure for display. No tagger uses its output.
"""

from __future__ import annotations

from collections.abc import Container

ZWNJ = "\u200c"
PREFIXES = ("نمی", "می")
# Peeled from the end of the word, outermost slot first.
SUFFIX_SLOTS = (
    ("ضمیر / فعل ربطی", ("مان", "تان", "شان", "ام", "ات", "اش", "اند", "یم", "ید", "م", "ت", "ش")),
    ("نکره / میانجی", ("ای", "یی", "ی")),
    ("تفضیلی", ("ترین", "تر")),
    ("جمع", ("های", "ها", "ان")),
)
VERB_ENDINGS = ("یم", "ید", "ند", "م", "ی", "د")


def analyze_word(word: str, vocabulary: Container[str]) -> list[dict]:
    """Split a word into morphemes. A split is kept only if a ZWNJ marks it or the stem is known."""
    for prefix in PREFIXES:
        if word.startswith(prefix + ZWNJ):
            rest = word[len(prefix) + 1 :]
            for ending in VERB_ENDINGS:
                if rest.endswith(ending) and rest[: -len(ending)] in vocabulary:
                    return [
                        {"text": prefix, "slot": "پیشوند فعلی"},
                        {"text": rest[: -len(ending)], "slot": "ریشه"},
                        {"text": ending, "slot": "شناسه"},
                    ]
            return [{"text": prefix, "slot": "پیشوند فعلی"}, {"text": rest, "slot": "ریشه"}]
    stem, found = word, []
    for slot, suffixes in SUFFIX_SLOTS:
        for suffix in suffixes:
            if not stem.endswith(suffix):
                continue
            head = stem[: -len(suffix)]
            marked = head.endswith(ZWNJ)
            head = head.rstrip(ZWNJ)
            # An unmarked split needs a known stem. One-letter clitics are only peeled off a plural,
            # and unmarked "ان" is never split (it would break باران or تهران).
            known = head in vocabulary and suffix != "ان" and (len(suffix) > 1 or head.endswith(("ان", "ها", "های")))
            known = known and (len(head) >= 3 or suffix in ("ها", "های"))  # خواند is not خو + اند
            marked = marked or head.endswith((ZWNJ + "ها", ZWNJ + "های"))
            if len(head) >= 2 and (marked or known):
                found.insert(0, {"text": suffix, "slot": slot})
                stem = head
                break
    return [{"text": stem, "slot": "ریشه"}, *found]

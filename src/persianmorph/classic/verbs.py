"""A small hand-written Persian verb lexicon: stems, frames (ch. 5) and agreement features (ch. 4)."""

from __future__ import annotations

# infinitive: (past stem, present stem, complements the verb expects besides its subject)
VERBS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "خواندن": ("خواند", "خوان", ("OBJ",)), "دیدن": ("دید", "بین", ("OBJ",)), "خوردن": ("خورد", "خور", ("OBJ",)),
    "خریدن": ("خرید", "خر", ("OBJ",)), "نوشتن": ("نوشت", "نویس", ("OBJ",)), "گفتن": ("گفت", "گو", ("OBJ", "به")),
    "دادن": ("داد", "ده", ("OBJ", "به")), "گرفتن": ("گرفت", "گیر", ("OBJ", "از")), "بردن": ("برد", "بر", ("OBJ",)),
    "آوردن": ("آورد", "آور", ("OBJ",)), "ساختن": ("ساخت", "ساز", ("OBJ",)), "شنیدن": ("شنید", "شنو", ("OBJ",)),
    "کشتن": ("کشت", "کش", ("OBJ",)), "زدن": ("زد", "زن", ("OBJ",)), "کردن": ("کرد", "کن", ("OBJ",)),
    "داشتن": ("داشت", "دار", ("OBJ",)), "خواستن": ("خواست", "خواه", ("OBJ",)), "شناختن": ("شناخت", "شناس", ("OBJ",)),
    "فروختن": ("فروخت", "فروش", ("OBJ",)), "پختن": ("پخت", "پز", ("OBJ",)), "شستن": ("شست", "شو", ("OBJ",)),
    "پرسیدن": ("پرسید", "پرس", ("از",)), "ترسیدن": ("ترسید", "ترس", ("از",)), "رفتن": ("رفت", "رو", ("به",)),
    "آمدن": ("آمد", "آ", ("از",)), "رسیدن": ("رسید", "رس", ("به",)), "برگشتن": ("برگشت", "برگرد", ("به",)),
    "خوابیدن": ("خوابید", "خواب", ()), "نشستن": ("نشست", "نشین", ()), "ایستادن": ("ایستاد", "ایست", ()),
    "مردن": ("مرد", "میر", ()), "دویدن": ("دوید", "دو", ()), "خندیدن": ("خندید", "خند", ()),
    "ماندن": ("ماند", "مان", ()), "توانستن": ("توانست", "توان", ()), "دانستن": ("دانست", "دان", ("OBJ",)),
    "بودن": ("بود", "باش", ("متمم",)), "شدن": ("شد", "شو", ("متمم",)),
}
PERSONS = {"م": (1, "مفرد"), "ی": (2, "مفرد"), "د": (3, "مفرد"), "یم": (1, "جمع"), "ید": (2, "جمع"), "ند": (3, "جمع")}
COPULA = {"است": (3, "مفرد"), "هستم": (1, "مفرد"), "هستی": (2, "مفرد"), "هست": (3, "مفرد"),
          "هستیم": (1, "جمع"), "هستید": (2, "جمع"), "هستند": (3, "جمع"), "اند": (3, "جمع")}


def analyze_verb(form: str) -> dict | None:
    """Find infinitive, tense, person and number. Returns None when the lexicon cannot explain the form."""
    word = form.replace("\u200c", "")
    if word in COPULA:
        person, number = COPULA[word]
        return {"verb": "بودن", "tense": "حال", "person": person, "number": number, "frame": ["متمم"]}
    prefixes = ("نمی", "می", "ن", "ب", "")
    for prefix in prefixes:
        if not word.startswith(prefix):
            continue
        rest = word[len(prefix) :]
        for infinitive, (past, present, frame) in VERBS.items():
            imperfective = prefix in ("می", "نمی")
            if rest.startswith(past):
                ending = rest[len(past) :]
                table = {**PERSONS, "": (3, "مفرد")}
                table.pop("د")
                if ending in table and prefix != "ب":
                    person, number = table[ending]
                    tense = "گذشته‌ی استمراری" if imperfective else "گذشته"
                    return {"verb": infinitive, "tense": tense, "person": person, "number": number,
                            "frame": list(frame)}
            if rest.startswith(present) and prefix in ("می", "نمی", "ب", "ن"):
                ending = rest[len(present) :]
                if ending not in PERSONS:
                    ending = ending.lstrip("ی")
                if ending in PERSONS:
                    person, number = PERSONS[ending]
                    return {"verb": infinitive, "tense": "حال", "person": person, "number": number,
                            "frame": list(frame)}
    return None

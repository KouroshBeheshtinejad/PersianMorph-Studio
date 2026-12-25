from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

_TRANSLATION = str.maketrans(
    {
        "ي": "ی",
        "ى": "ی",
        "ك": "ک",
        "٠": "0",
        "١": "1",
        "٢": "2",
        "٣": "3",
        "٤": "4",
        "٥": "5",
        "٦": "6",
        "٧": "7",
        "٨": "8",
        "٩": "9",
        "۰": "0",
        "۱": "1",
        "۲": "2",
        "۳": "3",
        "۴": "4",
        "۵": "5",
        "۶": "6",
        "۷": "7",
        "۸": "8",
        "۹": "9",
        "،": "،",
        "؛": "؛",
        "؟": "؟",
    }
)

# Persian diacritics (tanvin, tashdid, hamza above ...) belong to the word they sit on.
_WORD = r"\w[\w\u064b-\u065f\u0670]*"
# Numbers that carry separators. Plain integers are already covered by _WORD.
_GROUPED_NUMBER = r"(?<!\d)\d{1,3}(?:[,\u066c]\d{3})+(?:[.\u066b]\d+)?(?!\d)"
_DOTTED_NUMBER = r"(?<!\d)\d+(?:[.\u066b]\d+)+(?!\d)"
# A zero-width non-joiner never forms a token of its own.
_TOKEN_PATTERN = re.compile(
    rf"{_GROUPED_NUMBER}|{_DOTTED_NUMBER}|{_WORD}(?:\u200c+{_WORD})*\u200c*|[^\w\s\u200c]",
    re.UNICODE,
)
_NUMBER_PATTERN = re.compile(rf"{_GROUPED_NUMBER}|{_DOTTED_NUMBER}")
_REPEATED_ZWNJ = re.compile("\u200c{2,}")
_WHITESPACE_PATTERN = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class InputToken:
    index: int
    surface: str
    normalized: str
    start: int
    end: int


def normalize_text(text: str) -> str:
    """Normalize common Arabic/Persian variants without deleting characters."""
    return unicodedata.normalize("NFC", text).translate(_TRANSLATION)


def normalize_token(token: str) -> str:
    return normalize_text(token)


def _normalize_surface(surface: str) -> str:
    """Canonical form of one input token, as handed to the models.

    Kept separate from normalize_token on purpose: corpus word forms used in
    training and evaluation must not be rewritten.
    """
    value = normalize_token(surface)
    if _NUMBER_PATTERN.fullmatch(value):
        return value.replace(",", "").replace("\u066c", "").replace("\u066b", ".")
    return _REPEATED_ZWNJ.sub("\u200c", value).rstrip("\u200c")


def tokenize(text: str) -> list[InputToken]:
    """Tokenize while retaining exact offsets and the original surface forms."""
    result: list[InputToken] = []
    for match in _TOKEN_PATTERN.finditer(text):
        surface = match.group(0)
        result.append(
            InputToken(
                index=len(result),
                surface=surface,
                normalized=_normalize_surface(surface),
                start=match.start(),
                end=match.end(),
            )
        )
    return result


def normalized_words(text: str) -> list[str]:
    return [token.normalized for token in tokenize(text)]


def collapse_whitespace(text: str) -> str:
    return _WHITESPACE_PATTERN.sub(" ", text).strip()

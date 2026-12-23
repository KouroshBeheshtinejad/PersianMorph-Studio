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

_TOKEN_PATTERN = re.compile(r"\w+(?:\u200c\w+)*|[^\w\s]", re.UNICODE)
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


def tokenize(text: str) -> list[InputToken]:
    """Tokenize while retaining exact offsets and the original surface forms."""
    result: list[InputToken] = []
    for match in _TOKEN_PATTERN.finditer(text):
        surface = match.group(0)
        result.append(
            InputToken(
                index=len(result),
                surface=surface,
                normalized=normalize_token(surface),
                start=match.start(),
                end=match.end(),
            )
        )
    return result


def normalized_words(text: str) -> list[str]:
    return [token.normalized for token in tokenize(text)]


def collapse_whitespace(text: str) -> str:
    return _WHITESPACE_PATTERN.sub(" ", text).strip()

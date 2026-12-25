from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True, slots=True)
class ConlluToken:
    token_id: str
    form: str
    lemma: str | None
    upos: str | None
    xpos: str | None
    feats: dict[str, str] = field(default_factory=dict)
    head: str | None = None
    deprel: str | None = None
    deps: str | None = None
    misc: dict[str, str | None] = field(default_factory=dict)

    @property
    def is_word(self) -> bool:
        return self.token_id.isdigit()

    @property
    def is_multiword_token(self) -> bool:
        return "-" in self.token_id

    @property
    def is_empty_node(self) -> bool:
        return "." in self.token_id


@dataclass(frozen=True, slots=True)
class ConlluSentence:
    comments: tuple[str, ...]
    rows: tuple[ConlluToken, ...]

    @property
    def words(self) -> tuple[ConlluToken, ...]:
        return tuple(row for row in self.rows if row.is_word)

    @property
    def sentence_id(self) -> str | None:
        return self.comment_value("sent_id")

    @property
    def text(self) -> str | None:
        return self.comment_value("text")

    def comment_value(self, key: str) -> str | None:
        prefix = f"# {key} = "
        for comment in self.comments:
            if comment.startswith(prefix):
                return comment[len(prefix) :]
        return None


def _parse_map(value: str) -> dict[str, str | None]:
    if value == "_":
        return {}
    result: dict[str, str | None] = {}
    for item in value.split("|"):
        key, separator, content = item.partition("=")
        if not key:
            continue
        result[key] = content if separator else None
    return result


def parse_token_row(line: str, *, source: str = "<input>", line_number: int = 0) -> ConlluToken:
    columns = line.rstrip("\r\n").split("\t")
    if len(columns) != 10:
        raise ValueError(f"{source}:{line_number}: expected 10 tab-separated columns, got {len(columns)}")
    token_id, form, lemma, upos, xpos, feats, head, deprel, deps, misc = columns
    return ConlluToken(
        token_id=token_id,
        form=form,
        lemma=None if lemma == "_" else lemma,
        upos=None if upos == "_" else upos,
        xpos=None if xpos == "_" else xpos,
        feats={key: value or "" for key, value in _parse_map(feats).items()},
        head=None if head == "_" else head,
        deprel=None if deprel == "_" else deprel,
        deps=None if deps == "_" else deps,
        misc=_parse_map(misc),
    )


def iter_conllu(lines: Iterable[str], *, source: str = "<input>") -> Iterator[ConlluSentence]:
    comments: list[str] = []
    rows: list[ConlluToken] = []
    for line_number, raw_line in enumerate(lines, start=1):
        line = raw_line.rstrip("\r\n")
        if not line:
            if comments or rows:
                yield ConlluSentence(tuple(comments), tuple(rows))
                comments, rows = [], []
            continue
        if line.startswith("#"):
            comments.append(line)
            continue
        rows.append(parse_token_row(line, source=source, line_number=line_number))
    if comments or rows:
        yield ConlluSentence(tuple(comments), tuple(rows))


def read_conllu(path: str | Path) -> list[ConlluSentence]:
    path = Path(path)
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(iter_conllu(stream, source=str(path)))


def word_sequences(sentences: Iterable[ConlluSentence]) -> Iterator[tuple[list[str], list[str]]]:
    for sentence in sentences:
        words = [token for token in sentence.words if token.upos is not None]
        if words:
            yield [token.form for token in words], [token.upos for token in words if token.upos is not None]

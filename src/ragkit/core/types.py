"""Shared records. Character spans are half-open in the original document."""

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import Literal

type Kind = Literal["query", "passage"]
type Stage = Literal["input", "documents", "output"]
type Data = Mapping[str, object]


class _FrozenDict(dict):
    """Keep JSON and dataclass serializers compatible with read-only mappings."""

    def _readonly(self, *args, **kwargs):
        raise TypeError("Record mappings are immutable")

    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = (
        __ior__
    ) = _readonly

    def __reduce__(self):
        return type(self), (dict(self),)


def _freeze(value):
    if isinstance(value, Mapping):
        return _FrozenDict({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(map(_freeze, value))
    if isinstance(value, set):
        return frozenset(value)
    return value


class _Record:
    def __post_init__(self):
        for item in fields(self):
            value = getattr(self, item.name)
            object.__setattr__(self, item.name, _freeze(value))


@dataclass(frozen=True)
class Document(_Record):
    id: str
    text: str
    source: str
    metadata: Data = field(default_factory=dict)
    offsets: tuple[int | None, ...] = ()

    def __post_init__(self):
        super().__post_init__()
        if not self.offsets:
            object.__setattr__(self, "offsets", tuple(range(len(self.text))))
        if len(self.offsets) != len(self.text):
            raise ValueError("Expected one offset per character")


@dataclass(frozen=True)
class Span:
    document_id: str
    start: int
    end: int


@dataclass(frozen=True)
class Chunk(_Record):
    id: str
    span: Span
    text: str
    search_texts: tuple[str, ...]
    metadata: Data = field(default_factory=dict)


@dataclass(frozen=True)
class Query:
    text: str
    kind: Kind = "query"


@dataclass(frozen=True)
class Scored:
    chunk: Chunk
    score: float
    retriever: str


@dataclass(frozen=True)
class Question(_Record):
    id: str
    question: str
    gold_answer: str
    gold_spans: tuple[Span, ...]
    tags: Mapping[str, str]


@dataclass(frozen=True)
class Answer(_Record):
    text: str
    cited_chunk_ids: tuple[str, ...] = ()
    confidence: float | None = None


@dataclass(frozen=True)
class Verdict:
    """For a guard, yes means the check passed."""

    yes: bool
    score: float
    reason: str
    replacement: str | None = None


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    cost: float = 0
    seconds: float = 0
    billed_cost: float = 0


@dataclass(frozen=True)
class Reply(_Record):
    text: str
    usage: Usage
    reasoning: str = ""
    tool_calls: tuple[Data, ...] = ()
    logprobs: tuple[Data, ...] = ()
    finish_reason: str | None = None
    system_fingerprint: str | None = None


@dataclass(frozen=True)
class Step(_Record):
    component: str
    inputs: Data
    outputs: Data
    usage: Usage


@dataclass(frozen=True)
class Trace(_Record):
    steps: tuple[Step, ...] = ()


@dataclass(frozen=True)
class Run(_Record):
    config: Data
    versions: Mapping[str, str]
    seed: int
    traces: Mapping[str, Trace]
    scores: Mapping[str, Mapping[str, float]]
    totals: Usage

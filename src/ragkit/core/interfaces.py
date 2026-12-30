from pathlib import Path
from typing import Protocol

from .types import (
    Answer,
    Chunk,
    Data,
    Document,
    Kind,
    Query,
    Question,
    Reply,
    Scored,
    Stage,
    Trace,
    Verdict,
)


class Loader(Protocol):
    def load(self) -> list[Document]: ...


class Dataset(Loader, Protocol):
    def load_questions(self) -> list[Question]: ...


class Cleaner(Protocol):
    def clean(self, document: Document) -> Document: ...


class Chunker(Protocol):
    def chunk(self, document: Document) -> list[Chunk]: ...


class Enricher(Protocol):
    def enrich(self, document: Document, chunks: list[Chunk]) -> list[Chunk]: ...


class Embedder(Protocol):
    def embed(self, texts: list[str], kind: Kind) -> list[list[float]]: ...


class Index(Protocol):
    def save(self, path: Path) -> None: ...
    def load(self, path: Path) -> None: ...
    def build(self, chunks: list[Chunk]) -> None: ...
    def add(self, chunks: list[Chunk]) -> None: ...
    def remove(self, document_ids: list[str]) -> None: ...
    def search(self, query: Query, k: int) -> list[Scored]: ...


class QueryTransform(Protocol):
    def transform(self, query: Query) -> list[Query]: ...


class Retriever(Protocol):
    def retrieve(self, query: Query, k: int) -> list[Scored]: ...


class Fusion(Protocol):
    def fuse(self, rankings: list[list[Scored]]) -> list[Scored]: ...


class PostProcessor(Protocol):
    def process(self, query: Query, results: list[Scored]) -> list[Scored]: ...


class ContextFormat(Protocol):
    def format(self, results: list[Scored]) -> str: ...


class Generator(Protocol):
    def generate(self, query: Query, results: list[Scored]) -> Answer: ...


class Judge(Protocol):
    def judge(self, criterion: str, inputs: Data) -> Verdict: ...


class Guard(Protocol):
    def check(self, text: str, stage: Stage) -> Verdict: ...


class ModelClient(Protocol):
    def complete(
        self,
        messages: list[Data],
        tools: list[Data],
        schema: Data | None,
        *,
        logprobs: bool = False,
        prefix: str | None = None,
    ) -> Reply: ...


class Metric(Protocol):
    def score(
        self,
        question: Question,
        answer: Answer,
        trace: Trace,
        documents: list[Document],
        indexed_chunks: list[Chunk],
    ) -> float: ...


class Pipeline(Protocol):
    def run(self, query: Query) -> tuple[Answer, Trace]: ...

"""Add a zero-argument factory to the relevant parametrization for each variant.
Retriever factories should search the sample chunks below. Supply offline dependencies.
"""

from dataclasses import replace
from itertools import pairwise
from math import isfinite

import pytest

from ragkit.core import interfaces as api
from ragkit.core.models import DeepSeekClient, FakeClient, SpendingLimit
from ragkit.core.types import (
    Answer,
    Chunk,
    Document,
    Query,
    Question,
    Reply,
    Scored,
    Span,
    Trace,
    Usage,
    Verdict,
)
from ragkit.generate.prompting import (
    ChainOfThought,
    ChainOfVerification,
    FewShot,
    SelfConsistency,
    ZeroShot,
)
from ragkit.index.keyword import KeywordIndex, jaccard
from ragkit.index.local import BGE, MiniLM, VectorIndex
from ragkit.ingest.chunkers import DocumentStructure, Recursive
from ragkit.ingest.cleaners import Boilerplate, Tagging, Whitespace
from ragkit.ingest.fixed import Fixed
from ragkit.pipelines.react import ReAct
from ragkit.retrieve.fusion import RRF, Hybrid, MultiQuery
from ragkit.retrieve.vector import VectorRetriever

DOC = Document("d", "Blue sky.", "sample")
CHUNK = Chunk("c", Span("d", 0, 9), DOC.text, ("Blue sky.", "Sky color"))
QUERY = Query("Sky color")
OTHER = Chunk("other", Span("other", 0, 8), "Sky blue", ("Sky blue",))
SECOND = Scored(OTHER, 0.5, "sample")
HIT = Scored(CHUNK, 1.0, "sample")
ANSWER = Answer("Blue", ("c",))
QUESTION = Question("q", QUERY.text, "Blue", (CHUNK.span,), {})


class FakeLoader:
    def load(self):
        return [DOC]


class FakeCleaner:
    def clean(self, document):
        return document


class FakeChunker:
    def chunk(self, document):
        return [
            replace(
                CHUNK,
                span=Span(document.id, document.offsets[0], document.offsets[-1] + 1),
            )
        ]


class FakeEnricher:
    def enrich(self, document, chunks):
        return chunks


class FakeEmbedder:
    def embed(self, texts, kind):
        return [[1.0, float(text == QUERY.text)] for text in texts]


class FakeIndex:
    def build(self, chunks):
        self.chunks = list(chunks)

    def add(self, chunks):
        self.chunks.extend(chunks)

    def remove(self, document_ids):
        self.chunks = [c for c in self.chunks if c.span.document_id not in document_ids]

    def search(self, query, k):
        hits = [
            Scored(c, 1.0 if query.text in c.search_texts else 0.5, "sample")
            for c in self.chunks
        ]
        return sorted(hits, key=lambda hit: hit.score, reverse=True)[:k]


class FakeTransform:
    def transform(self, query):
        return [query]


class FakeRetriever:
    def retrieve(self, query, k):
        return [HIT, SECOND][:k]


class FakeFusion:
    def fuse(self, rankings):
        return list(
            {hit.chunk.id: hit for ranking in rankings for hit in ranking}.values()
        )


class FakeProcessor:
    def process(self, query, results):
        return results


class FakeFormat:
    def format(self, results):
        return results[0].chunk.text


class FakeGenerator:
    def generate(self, query, results):
        return ANSWER


class FakeJudge:
    def judge(self, criterion, inputs):
        return Verdict(True, 1.0, "ok")


class FakeGuard:
    def check(self, text, stage):
        return Verdict(True, 1.0, "ok")


class FakeMetric:
    def score(self, question, answer, trace, documents, indexed_chunks):
        return 1.0


class FakePipeline:
    def run(self, query):
        return ANSWER, Trace()


@pytest.mark.parametrize("factory", [FakeLoader])
def test_loader(factory):
    loader: api.Loader = factory()
    docs = loader.load()
    assert docs and len({d.id for d in docs}) == len(docs)
    for doc in docs:
        assert isinstance(doc, Document)
        assert doc.offsets == tuple(range(len(doc.text)))


@pytest.mark.parametrize(
    "factory",
    [
        FakeCleaner,
        Whitespace,
        lambda: Boilerplate(["footer"]),
        lambda: Tagging(["sample"], {"kind": "doc"}),
    ],
)
def test_cleaner(factory):
    cleaner: api.Cleaner = factory()
    doc = cleaner.clean(DOC)
    assert isinstance(doc, Document) and doc.id == DOC.id
    assert len(doc.offsets) == len(doc.text)
    previous = -1
    for char, offset in zip(doc.text, doc.offsets, strict=True):
        if offset is not None:
            assert previous < offset < len(DOC.text)
            assert char == DOC.text[offset]
            previous = offset


@pytest.mark.parametrize("factory", [FakeChunker, Fixed, Recursive, DocumentStructure])
def test_chunker(factory):
    chunker: api.Chunker = factory()
    original = "Removed: " + DOC.text
    shift = len(original) - len(DOC.text)
    cleaned = replace(DOC, offsets=tuple(range(shift, len(original))))
    chunks = chunker.chunk(cleaned)
    assert chunks and len({c.id for c in chunks}) == len(chunks)
    for c in chunks:
        assert isinstance(c, Chunk) and c.span.document_id == DOC.id
        assert shift <= c.span.start < c.span.end <= len(original)
        assert c.text == original[c.span.start : c.span.end]
        assert c.search_texts and all(text.strip() for text in c.search_texts)


@pytest.mark.parametrize("factory", [FakeEnricher])
def test_enricher(factory):
    enricher: api.Enricher = factory()
    (chunk,) = enricher.enrich(DOC, [CHUNK])
    assert (chunk.id, chunk.span, chunk.text) == (CHUNK.id, CHUNK.span, CHUNK.text)
    assert chunk.search_texts


def offline_model(adapter):
    from types import SimpleNamespace

    model = adapter.__new__(adapter)
    token = SimpleNamespace(ids=[1], attention_mask=[1], type_ids=[0])
    model.tokenizer = SimpleNamespace(encode_batch=lambda texts: [token] * len(texts))
    model.model = SimpleNamespace(
        run=lambda _, inputs: [inputs["input_ids"][:, :, None]]
    )
    return model


@pytest.mark.parametrize(
    "factory", [FakeEmbedder, lambda: offline_model(BGE), lambda: offline_model(MiniLM)]
)
def test_embedder(factory):
    embedder: api.Embedder = factory()
    (q,) = embedder.embed([QUERY.text], "query")
    a, b = embedder.embed(list(CHUNK.search_texts), "passage")
    assert len(q) == len(a) == len(b) > 0
    assert all(isfinite(x) for row in (a, b, q) for x in row)


def ranked(results):
    assert isinstance(results, list)
    assert all(
        isinstance(r, Scored) and isfinite(r.score) and r.retriever for r in results
    )
    assert len({r.chunk.id for r in results}) == len(results)
    assert all(a.score >= b.score for a, b in pairwise(results))
    return {r.chunk.id for r in results}


@pytest.mark.parametrize(
    "factory",
    [
        FakeIndex,
        lambda: VectorIndex(FakeEmbedder()),
        KeywordIndex,
        lambda: KeywordIndex(jaccard),
    ],
)
def test_index(factory):
    index: api.Index = factory()
    index.build([OTHER])
    assert ranked(index.search(QUERY, 2)) == {"other"}
    index.add([CHUNK])
    assert ranked(index.search(QUERY, 1)) == {"c"}
    assert ranked(index.search(QUERY, 2)) == {"c", "other"}
    index.remove(["d"])
    assert ranked(index.search(QUERY, 2)) == {"other"}


@pytest.mark.parametrize(
    "factory",
    [
        FakeTransform,
        lambda: MultiQuery(FakeClient([Reply('{"queries":["blue"]}', Usage())]), 1),
    ],
)
def test_transform(factory):
    transform: api.QueryTransform = factory()
    queries = transform.transform(QUERY)
    assert queries and all(
        isinstance(q, Query) and q.text and q.kind in ("query", "passage")
        for q in queries
    )


def searcher(mode):
    vector = VectorIndex(FakeEmbedder())
    keyword = KeywordIndex()
    for index in (vector, keyword):
        index.build([OTHER, CHUNK])
    if mode == "hybrid":
        return Hybrid(vector, keyword, RRF())
    return VectorRetriever(vector if mode == "vector" else keyword)


@pytest.mark.parametrize(
    "factory",
    [
        FakeRetriever,
        lambda: searcher("vector"),
        lambda: searcher("keyword"),
        lambda: searcher("hybrid"),
    ],
)
def test_retriever(factory):
    retriever: api.Retriever = factory()
    assert ranked(retriever.retrieve(QUERY, 2)) == {"c", "other"}
    assert ranked(retriever.retrieve(QUERY, 1)) == {"c"}


@pytest.mark.parametrize("factory", [FakeFusion, RRF])
def test_fusion(factory):
    fusion: api.Fusion = factory()
    assert ranked(fusion.fuse([[HIT], [SECOND], [HIT]])) == {"c", "other"}


@pytest.mark.parametrize("factory", [FakeProcessor])
def test_processor(factory):
    processor: api.PostProcessor = factory()
    assert ranked(processor.process(QUERY, [HIT])) <= {"c"}


@pytest.mark.parametrize("factory", [FakeFormat])
def test_format(factory):
    formatter: api.ContextFormat = factory()
    assert CHUNK.text in formatter.format([HIT])


@pytest.mark.parametrize(
    "factory",
    [
        FakeGenerator,
        lambda: ZeroShot(FakeClient()),
        lambda: FewShot(FakeClient()),
        lambda: ChainOfThought(FakeClient()),
        lambda: ChainOfVerification(FakeClient()),
        lambda: SelfConsistency(FakeClient()),
    ],
)
def test_generator(factory):
    generator: api.Generator = factory()
    answer = generator.generate(QUERY, [HIT])
    assert isinstance(answer, Answer) and set(answer.cited_chunk_ids) <= {"c"}


def check_verdict(value):
    assert isinstance(value, Verdict) and isinstance(value.yes, bool)
    assert isfinite(value.score) and isinstance(value.reason, str)


@pytest.mark.parametrize("factory", [FakeJudge])
def test_judge(factory):
    judge: api.Judge = factory()
    check_verdict(judge.judge("correctness", {"question": QUESTION, "answer": ANSWER}))


@pytest.mark.parametrize("factory", [FakeGuard])
def test_guard(factory):
    guard: api.Guard = factory()
    for stage in ("input", "documents", "output"):
        check_verdict(guard.check(DOC.text, stage))


@pytest.mark.parametrize(
    "factory", [FakeClient, lambda: DeepSeekClient(limit=SpendingLimit())]
)
def test_client(factory, post):
    client: api.ModelClient = factory()
    reply = client.complete([{"role": "user", "content": QUERY.text}], [], None)
    assert isinstance(reply, Reply) and isinstance(reply.usage, Usage)


@pytest.mark.parametrize("factory", [FakeMetric])
def test_metric(factory):
    metric: api.Metric = factory()
    assert isfinite(metric.score(QUESTION, ANSWER, Trace(), [DOC], [CHUNK]))


@pytest.mark.parametrize(
    "factory",
    [FakePipeline, lambda: ReAct(FakeClient(), FakeRetriever(), 1, max_steps=2)],
)
def test_pipeline(factory):
    pipeline: api.Pipeline = factory()
    answer, trace = pipeline.run(QUERY)
    assert isinstance(answer, Answer) and isinstance(trace, Trace)

import json
from pathlib import Path

import numpy as np
import pytest

from ragkit.cli import execute, registry
from ragkit.core.config import ConfigError, load_config
from ragkit.core.models import FakeClient
from ragkit.core.types import (
    Chunk,
    Document,
    Query,
    Question,
    Reply,
    Scored,
    Span,
    Usage,
)
from ragkit.index.keyword import KeywordIndex, jaccard
from ragkit.index.local import BGE, MiniLM, VectorIndex, cosine, dot, euclidean
from ragkit.index.rows import cached_build
from ragkit.retrieve.fusion import RRF

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
A = Chunk("a", Span("d", 0, 4), "rain", ("rain", "sun moon"), {"tags": ["sky"]})
B = Chunk("b", Span("e", 0, 3), "sun", ("sun",))


class Embeddings(BGE):
    def __init__(self):
        self.calls = 0
        self.value = 1

    def embed(self, texts, kind):
        self.calls += 1
        return [[self.value, float(text == "sun")] for text in texts]


@pytest.mark.parametrize(
    "factory",
    [lambda: VectorIndex(Embeddings()), KeywordIndex, lambda: KeywordIndex(jaccard)],
)
def test_cache_round_trip(factory, tmp_path):
    index = factory()
    index.build([A, B])
    path = tmp_path / "rows"
    index.save(path)
    restored = factory()
    restored.load(path)
    results = restored.search(Query("sun"), 2)
    assert results == index.search(Query("sun"), 2)
    assert [r.chunk for r in results] == [B, A]
    restored.remove(["e"])
    assert restored.search(Query("rain"), 1)[0].chunk == A


def test_metrics():
    matrix = np.array([[3, 4], [0, 0]])
    q = np.array([3, 0])
    assert cosine(matrix, q) == pytest.approx([0.6, 0])
    assert dot(matrix, q) == pytest.approx([9, 0])
    assert euclidean(matrix, q) == pytest.approx([-4, -3])
    assert KeywordIndex(jaccard).search(Query(""), 2) == []
    index = KeywordIndex(jaccard)
    index.build([A])
    assert index.search(Query("SUN sun"), 1)[0].score == 0.5
    pooled = MiniLM.pool(None, np.array([[[1], [3], [10]]]), np.array([[1, 1, 0]]))
    assert pooled.tolist() == [[2]]


def test_rrf():
    a, b = Scored(A, 100, "vector"), Scored(B, 1, "vector")
    assert RRF().fuse([[a, b], [b]]) == [
        Scored(B, 1 / 62 + 1 / 61, "rrf"),
        Scored(A, 1 / 61, "rrf"),
    ]


def test_cache_key(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = load_config(CONFIGS / "base.yaml", registry())
    docs = [Document("d", "rain", "source")]

    embedder = Embeddings()

    def build():
        cached_build(VectorIndex(embedder), [A], docs, config, dense=True)
        return embedder.calls

    assert build() == 1
    config["index"]["similarity"] = "dot"
    assert build() == 1
    config["index"]["embedder"]["name"] = "minilm_l6_v2"
    assert build() == 2
    config["ingest"]["cleaners"] = [{"name": "whitespace"}]
    assert build() == 3
    config["ingest"]["chunker"]["size"] = 900
    assert build() == 4
    docs.clear()
    assert build() == 5


@pytest.mark.parametrize(
    "field", ["model_hash", "tokenizer_hash", "length", "passage_version"]
)
def test_same_name_revision(tmp_path, monkeypatch, field):
    monkeypatch.chdir(tmp_path)
    config = load_config(CONFIGS / "base.yaml", registry())
    docs = [Document("d", "rain", "source")]
    embedder = Embeddings()

    def vector():
        index = VectorIndex(embedder)
        cached_build(index, [A], docs, config, dense=True)
        return index.rows[0][1].tolist()

    assert vector() == [1, 0]
    cached_build(KeywordIndex(), [A], docs, config, dense=False)
    setattr(embedder, field, 2)
    embedder.value = 2
    assert vector() == [2, 0]
    assert vector() == [2, 0]
    assert embedder.calls == 2
    config["index"]["embedder"]["name"] = "minilm_l6_v2"
    keyword = KeywordIndex()
    monkeypatch.setattr(
        keyword, "build", lambda _: pytest.fail("rebuilt keyword index")
    )
    cached_build(keyword, [A], docs, config, dense=False)
    assert keyword.search(Query("rain"), 1)[0].chunk == A


class Data:
    def load(self):
        return [Document("d", "rain", "source"), Document("e", "sun", "source")]

    def load_questions(self):
        return [Question("q", "sun", "", (), {})]


@pytest.mark.parametrize("name", ["keyword", "hybrid", "rag_fusion"])
def test_experiment(name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = load_config(CONFIGS / "experiments" / f"{name}.yaml", registry())
    replies = [Reply("answer", Usage())]
    if name == "rag_fusion":
        replies.insert(
            0, Reply('{"queries":["rain","cloud","sky"]}', Usage(input_tokens=5))
        )
    client = FakeClient(replies)
    run = json.loads(execute(config, Data(), client, Embeddings()).read_text())
    assert json.loads(client.calls[-1][0][-1]["content"])["question"] == "sun"
    steps = run["traces"]["q"]["steps"]
    if name == "rag_fusion":
        assert steps[0]["component"] == "multi_query"
        assert run["totals"]["input_tokens"] == 5
    assert steps[-3]["outputs"]["ranked"][0]["retriever"] == (
        "bm25" if name == "keyword" else "rrf"
    )


@pytest.mark.parametrize(
    "override",
    [
        "index: {similarity: jaccard}",
        "retrieve: {retriever: {name: hybrid, k: 2}}",
        "retrieve: {transforms: [{name: multi_query, n: 2}]}",
    ],
)
def test_conflicts(tmp_path, override):
    path = tmp_path / "bad.yaml"
    path.write_text(f"extends: {CONFIGS / 'base.yaml'}\n{override}")
    with pytest.raises(ConfigError):
        load_config(path, registry())


@pytest.mark.parametrize("dense", [True, False])
@pytest.mark.parametrize("name", ["contextual", "hypothetical_questions"])
def test_enrichment_cache(tmp_path, monkeypatch, dense, name):
    from ragkit.index.rows import PROMPT_VERSIONS

    monkeypatch.chdir(tmp_path)
    config = load_config(CONFIGS / "base.yaml", registry())
    index = VectorIndex(Embeddings()) if dense else KeywordIndex()

    def build():
        cached_build(index, [A], [], config, dense=dense)
        return len(list(Path(".cache/index").iterdir()))

    assert build() == 1
    config["model"]["id"] = "other"
    assert build() == 1
    config["ingest"]["enrichers"] = [{"name": name}]
    assert build() == 2
    config["model"]["id"] = "new"
    assert build() == 3
    monkeypatch.setitem(PROMPT_VERSIONS, name, PROMPT_VERSIONS[name] + 1)
    assert build() == 4
    assert build() == 4


def test_incremental_features(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = load_config(CONFIGS / "base.yaml", registry())
    embedder = Embeddings()
    index = VectorIndex(embedder)
    docs = Data().load()
    cached_build(index, [A, B], docs, config, dense=True)
    calls = []

    def embed(texts, kind):
        calls.extend(texts)
        return [[0, 1] for _ in texts]

    monkeypatch.setattr(embedder, "embed", embed)
    changed = Chunk("a", A.span, "snow", ("snow", "sun moon"))
    cached_build(
        index, [changed], [Document("d", "snow", "source")], config, dense=True
    )
    assert calls == ["snow"]
    assert [chunk for chunk, _ in index.rows] == [changed, changed]
    assert [v.tolist() for _, v in index.rows] == [[0, 1], [1, 0]]

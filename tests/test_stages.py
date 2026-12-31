import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ragkit.cli import execute, registry
from ragkit.core.config import ConfigError, load_config
from ragkit.core.models import FakeClient
from ragkit.core.types import Document, Query, Question, Reply, Scored, Usage
from ragkit.index.local import VectorIndex
from ragkit.ingest.chunkers import DocumentStructure, ParentSections
from ragkit.retrieve.stages import CrossEncoder, Diversity, Hierarchical, Temporal


class Embedder:
    def __init__(self):
        self.calls = []

    def embed(self, texts, kind):
        self.calls.append((texts, kind))
        return [[1, 0] if "sun" in t else [0, 1] for t in texts]


def test_structure():
    index = VectorIndex(Embedder())
    doc = Document("a", "# rain\nsun sun", "")
    other = Document("b", "# sun\nrain\n# moon\nstars", "")
    index.build(DocumentStructure().chunk(doc) + DocumentStructure().chunk(other))
    hits = Hierarchical(index, 1).retrieve(Query("sun"), 5)
    assert [h.chunk.span.document_id for h in hits] == ["b", "b"]
    index.build(ParentSections(4, 2).chunk(doc))
    hits = index.search(Query("sun"), 5)
    assert len(hits) == 1 and hits[0].score == 1
    assert hits[0].chunk.text == doc.text


def recipe(tmp_path, settings):
    path = tmp_path / "test.yaml"
    base = Path(__file__).resolve().parents[1] / "configs/base.yaml"
    path.write_text(f"extends: {base}\n{settings}")
    return load_config(path, registry())


@pytest.mark.parametrize(
    "settings",
    [
        "retrieve: {retriever: {name: small_to_big, k: 1}}",
        "retrieve: {retriever: {name: hierarchical, k: 1, n: 1}}",
        "retrieve: {postprocessors: [{name: compression, n: 1}, {name: diversity, n: 1}]}",
        "index: {embedder: null, similarity: bm25}\nretrieve: {retriever: {name: keyword, k: 1}, transforms: [{name: hyde}]}",
    ],
)
def test_invalid(tmp_path, settings):
    with pytest.raises(ConfigError):
        recipe(tmp_path, settings)


def test_search_text_and_answer_context(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = recipe(
        tmp_path,
        """
ingest:
  enrichers: [{name: contextual}, {name: hypothetical_questions}]
retrieve:
  transforms: [{name: rewrite}, {name: hyde}]
  postprocessors: [{name: compression, n: 1}]
""",
    )
    text = "Rain falls. Sun shines."
    data = SimpleNamespace(
        load=lambda: [Document("a", text, "")],
        load_questions=lambda: [Question("q", "sun", "", (), {})],
    )
    client = FakeClient(
        [
            Reply(json.dumps({"text": t}), Usage(input_tokens=1))
            for t in ["weather", "sun?", "rewrite", "hypothesis"]
        ]
        + [Reply("answer", Usage())]
    )
    embedder = Embedder()
    run = json.loads(execute(config, data, client, embedder).read_text())
    assert embedder.calls == [
        (["weather\n" + text, "sun?"], "passage"),
        (["hypothesis"], "passage"),
    ]
    assert client.calls[3][0][-1]["content"] == "rewrite"
    assert run["totals"]["input_tokens"] == 4
    steps = run["traces"]["q"]["steps"]
    assert [s["component"] for s in run["indexing_trace"]["steps"]] == [
        "contextual",
        "hypothetical_questions",
    ]
    assert steps[0]["component"] == "rewrite"
    assert steps[-3]["outputs"]["ranked"][0]["chunk"]["text"] == text
    assert steps[-1]["inputs"]["passages"] == ["Sun shines."]


def test_processors(monkeypatch):
    query = Query("sun")
    chunks = DocumentStructure().chunk(
        Document("a", "# a\n# b", "")
    ) + DocumentStructure().chunk(Document("b", "# c", "", {"date": "2025-01-01"}))
    hits = [Scored(c, 0, "vector") for c in chunks]
    assert Diversity(1).process(query, hits) == [hits[0], hits[2]]
    recent = Temporal("2025-01-02", 1).process(query, hits)[0]
    assert recent.chunk == chunks[2] and recent.score == 0.5

    def encode(question, text):
        assert question == "sun"
        return SimpleNamespace(
            ids=[ord(text.strip()[-1])], attention_mask=[1], type_ids=[0]
        )

    monkeypatch.setattr(CrossEncoder, "__init__", lambda self: None)
    encoder = CrossEncoder()
    encoder.tokenizer = SimpleNamespace(encode=encode)
    encoder.model = SimpleNamespace(
        get_inputs=lambda: [SimpleNamespace(name="input_ids")],
        run=lambda _, inputs: [np.array(inputs["input_ids"])],
    )
    assert encoder.process(query, hits)[0].chunk == chunks[2]


@pytest.mark.parametrize("count,rewrite", [(2, False), (1, False), (1, True)])
def test_partial_run(tmp_path, monkeypatch, count, rewrite):
    monkeypatch.chdir(tmp_path)
    settings = "ingest: {enrichers: [{name: contextual}]}"
    replies = [Reply('{"text":"context"}', Usage(input_tokens=42))]
    if rewrite:
        settings += "\nretrieve: {transforms: [{name: rewrite}]}"
        replies.append(Reply('{"text":"query"}', Usage(input_tokens=7)))
    config = recipe(tmp_path, settings)
    data = SimpleNamespace(
        load=lambda: [Document(str(i), "rain", "") for i in range(count)],
        load_questions=lambda: [Question("q", "sun", "", (), {})],
    )
    with pytest.raises(RuntimeError, match="exhausted"):
        execute(config, data, FakeClient(replies), Embedder())
    (path,) = Path("runs").glob("*/run.json")
    run = json.loads(path.read_text())
    assert not run["complete"]
    assert run["totals"]["input_tokens"] == (49 if rewrite else 42)
    assert [s["component"] for s in run["indexing_trace"]["steps"]] == ["contextual"]
    if count == 2:
        assert run["traces"] == {}
    else:
        assert [s["component"] for s in run["traces"]["q"]["steps"]] == (
            ["rewrite", "retrieve"] if rewrite else ["retrieve"]
        )


def test_hierarchical_requires_memory_store(tmp_path):
    settings = """
ingest: {chunker: {name: document}}
retrieve: {retriever: {name: hierarchical, k: 1, n: 1}}
"""
    recipe(tmp_path, settings)
    with pytest.raises(
        ConfigError,
        match="hierarchical requires index.store:memory.*index.store=chroma",
    ):
        recipe(tmp_path, settings + "index: {store: {name: chroma}}")

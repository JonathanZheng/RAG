import json
from pathlib import Path

import pytest

from ragkit.cli import _prepare, registry
from ragkit.core.config import load_config
from ragkit.core.models import FakeClient
from ragkit.core.types import Document, Query, Reply, Usage


class Data:
    def load(self):
        return [
            Document("a", "Atlas north", "North"),
            Document("b", "# South\nAtlas south\n# East\nrain", "Directions"),
            Document("c", "snow", "Weather"),
        ]


class Embedder:
    def embed(self, texts, kind):
        return [[1, float("south" in text)] for text in texts]


def prepare(name, *replies, **retrieve):
    config = load_config(
        Path(__file__).parents[1] / "configs" / "experiments" / f"{name}.yaml",
        registry(),
    )
    if retrieve:
        config["retrieve"].update(retrieve)
    client = FakeClient(
        [
            r
            if isinstance(r, Reply)
            else Reply(r, Usage(input_tokens=1), finish_reason="stop")
            for r in replies
        ]
    )
    pipeline, _, _, chunks = _prepare(config, Data(), client, Embedder(), [])
    return pipeline, client, chunks


def tool(name, text):
    return Reply(
        "",
        Usage(input_tokens=1),
        tool_calls=[
            {"function": {"name": name, "arguments": json.dumps({"query": text})}}
        ],
    )


def test_plan_limit_and_redaction():
    pipeline, _, _ = prepare(
        "plan",
        "secret\nsecret\nb\nc\nd",
        Reply("", Usage(), finish_reason="content_filter"),
    )
    answer, trace = pipeline.run(Query("question"))
    assert answer.text == "Blocked"
    assert "secret" not in repr(trace)
    assert sum(s.component == "retrieve" for s in trace.steps) == 3


def test_agent_repeated_tool_stops():
    call = tool("search", "north")
    pipeline, client, _ = prepare("agentic", call, call, "answer")
    _, trace = pipeline.run(Query("question"))
    assert sum(s.component == "retrieve" for s in trace.steps) == 1
    assert len(client.calls) == 3
    assert "Atlas north" in client.calls[1][0][-1]["content"]


def test_a_rag(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pipeline, client, _ = prepare(
        "a_rag",
        tool("keyword", "Atlas"),
        tool("semantic", "south"),
        tool("chunk", "a:0"),
        Reply("answer", Usage()),
    )
    _, trace = pipeline.run(Query("question"))
    assert trace.steps[-1].inputs["passages"] == ("Atlas north",)
    assert sum(s.usage.input_tokens for s in trace.steps) == 3
    assert len(client.calls) == 4


def test_graph():
    pipeline, _, _ = prepare("graph", "answer")
    pipeline.k = 2
    _, trace = pipeline.run(Query("north"))
    assert trace.steps[0].outputs["ranked"][1].retriever == "graph"


def test_tree():
    pipeline, client, _ = prepare("tree", "1 99", "1", "answer")
    _, trace = pipeline.run(Query("question"))
    assert len(client.calls) == 3
    assert trace.steps[-1].inputs["passages"][0].startswith("# East")


def test_cache_prefix():
    pipeline, client, _ = prepare("cache_approximation", "a", "b")
    pipeline.run(Query("first"))
    pipeline.run(Query("second"))
    first, second = [call[0] for call in client.calls]
    assert first[:-1] == second[:-1]
    assert "Atlas north" in first[1]["content"]
    assert first[-1] != second[-1]


def test_unknown_chunk_cannot_read_document(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pipeline, _, _ = prepare("a_rag", tool("chunk", "a:0"), "answer")
    _, trace = pipeline.run(Query("question"))
    assert trace.steps[-1].inputs["passages"] == ()


@pytest.mark.parametrize("rewrite", [[], ['{"text":"private rewrite"}']])
def test_plan_filtered_before_or_after_search(rewrite):
    pipeline, client, _ = prepare(
        "plan",
        "private plan",
        *rewrite,
        Reply("", Usage(input_tokens=1), finish_reason="content_filter"),
        transforms=[{"name": "rewrite"}],
    )
    answer, trace = pipeline.run(Query("question"))
    assert answer.text == "Blocked"
    assert "private" not in repr(trace)
    assert trace.steps[-2].outputs["count"] == 1
    assert sum(s.usage.input_tokens for s in trace.steps) == len(client.calls)


@pytest.mark.parametrize(
    "decision", ["stop", tool("chunk", "unknown"), tool("chunk", "a:0")]
)
def test_read_full_chunk_only_on_request(tmp_path, monkeypatch, decision):
    monkeypatch.chdir(tmp_path)
    text = "Atlas north. " + "word " * 50 + "Later sentence."
    monkeypatch.setattr(Data, "load", lambda self: [Document("a", text, "North")])
    pipeline, client, _ = prepare(
        "a_rag",
        tool("keyword", "Atlas"),
        decision,
        "stop",
        "answer",
        postprocessors=[{"name": "compression", "n": 1}],
    )
    _, trace = pipeline.run(Query("question"))
    assert "Later sentence" not in client.calls[1][0][-1]["content"]
    assert trace.steps[-1].inputs["passages"] == (
        (text,) if decision == tool("chunk", "a:0") else ()
    )


def test_headingless_pages_skip_section_choice():
    pipeline, client, _ = prepare("tree", "2 0", "answer")
    _, trace = pipeline.run(Query("question"))
    assert len(client.calls) == 2
    assert trace.steps[-1].inputs["passages"] == ("snow", "Atlas north")

import json
from pathlib import Path

import pytest

from ragkit.cli import registry
from ragkit.core.config import load_config
from ragkit.core.models import FakeClient
from ragkit.core.types import Chunk, Query, Reply, Scored, Span, Usage

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "experiments"


class Search:
    def __init__(self):
        self.queries = []

    def retrieve(self, query, k):
        self.queries.append(query.text)
        chunk = Chunk(query.text, Span("doc", 0, 1), query.text, ())
        return [Scored(chunk, 1, "fake")]


def run(name, *responses):
    r = registry()
    recipe = load_config(CONFIGS / f"{name}.yaml", r)["pipeline"].copy()
    factory = r.lookup("pipeline", recipe.pop("name")).implementation
    client = FakeClient(
        [
            Reply(
                text,
                Usage(input_tokens=1),
                finish_reason="content_filter" if text == "filtered" else "stop",
            )
            for text in (*responses, "answer")
        ]
    )
    search = Search()
    answer, trace = factory(client, search, 5, **recipe).run(Query("question"))
    assert answer.text == ("Blocked" if "filtered" in responses else "answer")
    assert sum(s.usage.input_tokens for s in trace.steps) == len(client.calls)
    return search.queries, trace, client.calls


def test_advanced():
    stages = load_config(CONFIGS / "advanced.yaml", registry())["retrieve"]
    assert stages["transforms"] == [{"name": "rewrite"}]
    assert stages["postprocessors"][0]["name"] == "cross_encoder"


@pytest.mark.parametrize("route", ["direct", "single", "unknown"])
def test_route(route):
    queries, trace, _ = run("adaptive", route)
    assert queries == ([] if route == "direct" else ["question"])
    assert trace.steps[-1].inputs["passages"] == tuple(queries)


def test_reflect():
    queries, _, calls = run(
        "adaptive", "self_rag", "guess", "more", "supported", "DONE"
    )
    assert queries == ["question", "more"]
    assert json.loads(calls[2][0][1]["content"])["draft"] == "guess"


def test_bound():
    queries, _, _ = run("self_rag", "a", "one", "b", "two", "c", "three")
    assert queries == ["question", "one", "two", "three"]


def test_flare_resumes_and_stops_on_repeat():
    queries, _, calls = run("flare", "First. [SEARCH] more", "Next. [SEARCH] more")
    assert queries == ["question", "more"]
    assert json.loads(calls[1][0][1]["content"])["draft"].strip() == "First."


def test_correction():
    _, trace, _ = run(
        "corrective", '{"keep":[],"search":"better"}', '{"keep":[0],"search":""}'
    )
    assert trace.steps[-1].inputs["passages"] == ("better",)


def test_filtered_reflection():
    _, trace, calls = run("self_rag", "secret draft", "filtered")
    assert len(calls) == 2
    assert "secret draft" not in repr(trace)
    assert trace.steps[-2].component == "provider_block"

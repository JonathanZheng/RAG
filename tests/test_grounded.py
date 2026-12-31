import json

import pytest

from ragkit.core.models import FakeClient
from ragkit.core.types import Answer, Chunk, Query, Reply, Scored, Span, Usage
from ragkit.generate.grounded import Grounded


@pytest.mark.parametrize(
    "ids,score", [([], 0), (["x"], 0), (["a"], 0.4), (["a", "a"], 1)]
)
def test_cited_evidence(ids, score):
    hits = [
        Scored(Chunk(key, Span("d", 0, 1), text, ()), 1, "vector")
        for key, text in [("a", "sun"), ("b", "moon")]
    ]
    client = FakeClient(
        [
            Reply(json.dumps({"answer": "sun", "citations": ids}), Usage()),
            Reply(json.dumps({"groundedness": score}), Usage()),
            Reply('{"citation":1}', Usage()),
        ]
    )
    answer = Grounded(client).generate(Query("?"), hits)
    assert answer == (
        Answer("sun", ("a",), 1) if score == 1 else Answer("I don't know.", (), score)
    )
    if score:
        assert json.loads(client.calls[1][0][1]["content"])["passages"] == ["sun"]
    else:
        assert len(client.calls) == 1


@pytest.mark.parametrize(
    "marker", ["[fake]", "[1]", "【invented】", "(Source: fake)", "¹"]
)
def test_inline_reference_abstains_before_judging(marker):
    hit = Scored(Chunk("a", Span("d", 0, 1), "Paris is in France", ()), 1, "vector")
    draft = {"answer": f"Paris is in France {marker}", "citations": ["a"]}
    client = FakeClient([Reply(json.dumps(draft), Usage())])
    assert Grounded(client).generate(Query("?"), [hit]) == Answer(
        "I don't know.", (), 0
    )


@pytest.mark.parametrize("second_supports", [True, False])
def test_each_citation_must_contribute(second_supports):
    second = "Paris is French" if second_supports else "Ice melts"
    hits = [
        Scored(Chunk(key, Span("d", 0, 1), text, ()), 1, "vector")
        for key, text in [("a", "Paris is in France"), ("b", second)]
    ]
    client = FakeClient(
        [
            Reply(json.dumps(data), Usage())
            for data in [
                {"answer": "Paris is in France", "citations": ["a", "b"]},
                {"groundedness": 1},
                {"citation": 1},
                {"citation": int(second_supports)},
            ]
        ]
    )
    answer = Grounded(client).generate(Query("?"), hits)
    assert answer == (
        Answer("Paris is in France", ("a", "b"), 1)
        if second_supports
        else Answer("I don't know.", (), 1)
    )
    assert [
        json.loads(call[0][1]["content"])["passage"] for call in client.calls[2:]
    ] == ["Paris is in France", second]

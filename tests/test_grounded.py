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

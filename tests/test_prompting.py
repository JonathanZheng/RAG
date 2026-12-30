import json
from pathlib import Path

import pytest

from ragkit.cli import registry
from ragkit.core.config import ConfigError, load_config
from ragkit.core.models import FakeClient
from ragkit.core.types import Query, Reply, Usage
from ragkit.pipelines.react import ReAct

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
QUERY = Query("Where?")


def generate(name, *answers):
    r = registry()
    config = load_config(CONFIGS / "experiments" / f"{name}.yaml", r)
    client = FakeClient([Reply(text, Usage()) for text in answers])
    generator = r.lookup("generate", config["generate"]["name"]).implementation(client)
    return generator.generate(QUERY, []).text, client.calls


@pytest.mark.parametrize(
    "name,marker",
    [
        ("zero_shot", "Answer briefly"),
        ("few_shot", "Answer: Lima"),
        ("chain_of_thought", "step by step"),
    ],
)
def test_single(name, marker):
    answer, calls = generate(name, "Paris")
    assert answer == "Paris" and len(calls) == 1
    assert marker in calls[0][0][0]["content"]


def test_verification():
    answer, calls = generate(
        "chain_of_verification",
        "draft answer",
        "check location",
        "verified location",
        "Paris",
    )
    inputs = [json.loads(call[0][1]["content"]) for call in calls]
    assert inputs[1]["draft"] == "draft answer"
    assert inputs[2] == {"question": "Where?", "checks": "check location"}
    assert inputs[3]["verification"] == "verified location"
    assert answer == "Paris"


def test_vote(tmp_path):
    assert generate("self_consistency", "Rome", "Paris", " paris ")[0] == "Paris"
    assert generate("self_consistency", "Rome", "Paris", "Lima")[0] == "Rome"
    path = tmp_path / "bad.yaml"
    path.write_text(
        f"extends: {CONFIGS}/base.yaml\ngenerate: {{name: self_consistency}}"
    )
    with pytest.raises(ConfigError, match="positive_temperature"):
        load_config(path, registry())


@pytest.mark.parametrize("limit", [1, 3])
def test_react(limit):
    config = load_config(CONFIGS / "experiments/react.yaml", registry())
    assert config["pipeline"]["name"] == "react"

    class Search:
        def retrieve(self, query, k):
            from ragkit.core.types import Document, Scored
            from ragkit.ingest.fixed import Fixed

            chunk = Fixed(30, 0).chunk(Document(query.text, query.text, "test"))[0]
            return [Scored(chunk, 1, "fake")]

    call = {"function": {"name": "search", "arguments": '{"query":"city"}'}}
    usage = Usage(input_tokens=2)
    replies = [Reply("", usage, tool_calls=(call,))]
    if limit > 1:
        replies.append(Reply("DONE", usage))
    client = FakeClient([*replies, Reply("Paris", usage)])
    answer, trace = ReAct(client, Search(), 1, max_steps=limit).run(QUERY)
    assert answer.text == "Paris"
    assert client.calls[0][1][0]["function"]["name"] == "search"
    assert trace.steps[-1].inputs["passages"] == ("Where?", "city")
    assert sum(step.usage.input_tokens for step in trace.steps) == 2 * (
        len(replies) + 1
    )
    if limit > 1:
        assert "city" in client.calls[1][0][1]["content"]


@pytest.mark.parametrize(
    "entry", [None, "search", {"function": {"name": "search", "arguments": "{"}}]
)
def test_invalid_tool_entry(entry):
    class Search:
        def retrieve(self, query, k):
            return []

    client = FakeClient(
        [Reply("", Usage(), tool_calls=(entry,)), Reply("Paris", Usage())]
    )
    answer, trace = ReAct(client, Search(), 1, max_steps=2).run(QUERY)
    assert answer.text == "Paris"
    assert [step.component for step in trace.steps] == [
        "retrieve",
        "react",
        "generate",
        "answer",
    ]


@pytest.mark.parametrize("text,reason", [("  ", "stop"), ("Par", "length")])
def test_incomplete_samples_do_not_outvote_answer(text, reason):
    from ragkit.generate.prompting import SelfConsistency

    bad = Reply(text, Usage(), finish_reason=reason)
    client = FakeClient([bad, bad, Reply("Paris", Usage())])
    assert SelfConsistency(client).generate(QUERY, []).text == "Paris"

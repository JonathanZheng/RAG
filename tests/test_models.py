import traceback
from datetime import UTC, datetime
from unittest.mock import Mock

import pytest

from ragkit.core import models
from ragkit.core.models import DeepSeekClient, FakeClient, SpendingLimit
from ragkit.core.types import Reply, Usage


@pytest.fixture
def post(monkeypatch):
    stub = Mock(
        return_value={
            "created": datetime(2026, 12, 30, 1, tzinfo=UTC).timestamp(),
            "usage": {
                "prompt_tokens": 10,
                "prompt_cache_hit_tokens": 8,
                "prompt_cache_miss_tokens": 2,
                "completion_tokens": 1,
            },
            "choices": [
                {
                    "message": {
                        "content": "OK",
                        "reasoning_content": "why",
                        "tool_calls": [{"id": "x"}],
                    },
                    "logprobs": {"content": [{"token": "OK"}]},
                    "finish_reason": "stop",
                }
            ],
            "system_fingerprint": "version",
        }
    )
    monkeypatch.setattr(models, "_post", stub)
    return stub


def test_fake():
    reply = Reply("OK", Usage(1, 2))
    client = FakeClient([reply])
    assert client.complete([], [], None) == reply
    assert client.calls == [([], [], None, False, None)]


@pytest.mark.parametrize(
    ("day", "hour", "peak"),
    [
        (30, 1, True),
        (30, 4, False),
        (30, 6, True),
        (30, 10, False),
        (26, 2, False),
        (1, 2, False),
    ],
)
def test_prices(post, day, hour, peak):
    post.return_value["created"] = datetime(
        2026, 1 if day == 1 else 12, day, hour, tzinfo=UTC
    ).timestamp()
    client = DeepSeekClient(thinking=False, temperature=0)
    reply = client.complete(
        [], [{"type": "function"}], {"type": "object"}, prefix="O", logprobs=True
    )
    path, data = post.call_args.args
    assert path == "/beta/chat/completions"
    assert data["messages"][-1]["prefix"] and data["tools"] and data["logprobs"]
    assert data["temperature"] == 0 and data["thinking"]["type"] == "disabled"
    assert data["response_format"] == {"type": "json_object"}
    assert reply.usage == Usage(
        10, 1, 8, 0.000001848, reply.usage.seconds, 0.000001848 if peak else 0.000000924
    )
    assert reply.logprobs[0]["token"] == "OK" and reply.tool_calls[0]["id"] == "x"
    assert (
        reply.reasoning == "why"
        and reply.text == "OK"
        and reply.system_fingerprint == "version"
    )


def test_shared_limit(post):
    limit = SpendingLimit("0.3169728")
    DeepSeekClient(limit=limit).complete([], [], None)
    with pytest.raises(RuntimeError, match="limit"):
        DeepSeekClient(limit=limit).complete([], [], None)
    assert post.call_count == 1


def test_uncertain_charge(post):
    client = DeepSeekClient()
    post.return_value["usage"]["prompt_cache_hit_tokens"] = 11
    with pytest.raises(RuntimeError, match="Invalid"):
        client.complete([], [], None)
    with pytest.raises(RuntimeError, match="limit"):
        client.complete([], [], None)
    assert post.call_count == 1


def test_transport_error(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "dummy-secret")
    connection = Mock()
    connection.return_value.request.side_effect = OSError("dummy-secret")
    monkeypatch.setattr(models, "HTTPSConnection", connection)
    with pytest.raises(RuntimeError, match="failed") as caught:
        DeepSeekClient().complete([], [], None)
    assert "dummy-secret" not in "".join(traceback.format_exception(caught.value))
    assert caught.value.__context__ is None

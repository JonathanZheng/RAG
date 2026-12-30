import json
import traceback
from datetime import UTC, datetime
from unittest.mock import Mock

import pytest

from ragkit.core import models
from ragkit.core.models import DeepSeekClient, FakeClient, SpendingLimit
from ragkit.core.types import Reply, Usage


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
    client = DeepSeekClient(limit=SpendingLimit(), thinking=False, temperature=0)
    reply = client.complete(
        [], [{"type": "function"}], {"type": "object"}, prefix="O", logprobs=True
    )
    path, body = post.call_args.args
    data = json.loads(body)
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
        and reply.text == "{}"
        and reply.system_fingerprint == "version"
    )


def test_shared_limit(post):
    limit = SpendingLimit("0.3169728")
    DeepSeekClient(limit=limit).complete([], [], None)
    with pytest.raises(RuntimeError, match="limit"):
        DeepSeekClient(limit=limit).complete([], [], None)
    assert post.call_count == 1


def test_uncertain_charge(post):
    client = DeepSeekClient(limit=SpendingLimit())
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
        DeepSeekClient(limit=SpendingLimit()).complete([], [], None)
    assert "dummy-secret" not in "".join(traceback.format_exception(caught.value))
    assert caught.value.__context__ is None


def test_registry():
    registry = models.Registry()
    models.register_models(registry)
    with pytest.raises(TypeError, match="limit"):
        registry.lookup("model", "deepseek").implementation()
    fake = registry.lookup("model", "fake").implementation()
    assert fake.complete([], [], None).text == "OK"
    with pytest.raises(RuntimeError, match="exhausted"):
        FakeClient([]).complete([], [], None)


def test_preflight(post, monkeypatch):
    client = DeepSeekClient(limit=SpendingLimit())
    for kind in ("deepseek_web_search", "deepseek_read_url", "unknown"):
        with pytest.raises(ValueError, match="function"):
            client.complete([], [{"type": kind}], None)
    with pytest.raises(TypeError):
        client.complete([{"content": object()}], [], None)
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    with pytest.raises(RuntimeError, match="DEEPSEEK_API_KEY"):
        client.complete([], [], None)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "offline")
    client.complete([], [], None)
    assert post.call_count == 1


def test_status(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "dummy-secret")
    connection = Mock()
    connection.return_value.getresponse.return_value.status = 429
    monkeypatch.setattr(models, "HTTPSConnection", connection)
    with pytest.raises(RuntimeError, match="HTTP 429"):
        DeepSeekClient(limit=SpendingLimit()).complete([], [], None)


def test_retry(post):
    from copy import deepcopy

    bad = deepcopy(post.return_value)
    bad["choices"][0]["message"]["content"] = "[]"
    post.side_effect = [bad, post.return_value]
    reply = DeepSeekClient(limit=SpendingLimit()).complete([], [], {"type": "object"})
    assert reply.usage.input_tokens == 20 and reply.usage.cost == 0.000003696


def test_invalid_json(post):
    post.return_value["choices"][0]["message"]["content"] = ""
    with pytest.raises(RuntimeError, match="Invalid JSON"):
        DeepSeekClient(limit=SpendingLimit()).complete([], [], {})
    assert post.call_count == 2


def test_extra_usage(post):
    post.return_value["usage"]["completion_tokens"] = 300000
    client = DeepSeekClient(limit=SpendingLimit("0.65"))
    assert client.complete([], [], None).usage.output_tokens == 300000
    with pytest.raises(RuntimeError, match="limit"):
        client.complete([], [], None)

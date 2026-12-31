from unittest.mock import Mock

import pytest

from ragkit.cli import _checked_documents
from ragkit.core.models import DeepSeekClient, SpendingLimit
from ragkit.core.types import Document, Reply, Usage
from ragkit.ops import service
from ragkit.ops.service import AnswerCache, Unavailable


def test_retry_reserves_again(post):
    client = DeepSeekClient(limit=SpendingLimit())
    post.side_effect = Unavailable("busy")
    with pytest.raises(Unavailable):
        client.complete([], [], None)
    assert post.call_count == 1
    assert not client.healthy()


def test_retry_and_recovery(post, monkeypatch):
    now = [1]
    monkeypatch.setattr(service, "monotonic", lambda: now[0])
    monkeypatch.setattr(
        service, "sleep", lambda delay: now.__setitem__(0, now[0] + delay)
    )
    limit = SpendingLimit("5")
    client = DeepSeekClient(limit=limit)
    busy = Unavailable("busy")
    post.side_effect = [busy, post.return_value, busy, busy, busy, post.return_value]
    assert client.complete([], [], None).text == "{}"
    assert now[0] == pytest.approx(1.1)
    for _ in range(2):
        with pytest.raises(Unavailable):
            client.complete([], [], None)
    assert not client.healthy()
    with pytest.raises(Unavailable, match="Circuit"):
        DeepSeekClient(limit=limit).complete([], [], None)
    assert post.call_count == 5
    now[0] += 31
    assert client.complete([], [], None).text == "{}"
    assert client.healthy()


def test_answers():
    client = Mock()
    ok = Reply("yes", Usage(input_tokens=3), finish_reason="stop")
    blocked = Reply("", Usage(), finish_reason="content_filter")
    client.complete.side_effect = [Unavailable(), blocked, ok, ok]
    cache = AnswerCache(client, model_version="a", prompt_version=1)
    assert cache.answer([]).finish_reason == "unavailable"
    assert cache.answer([]) == blocked
    assert cache.answer([]) == ok
    assert cache.answer([]).usage == Usage()
    assert cache.answer([{"content": "new context"}]) == ok
    assert client.complete.call_count == 4


@pytest.mark.parametrize("ids", [["a", "a"], [" "], ["a"]])
def test_quality(ids):
    dataset = Mock()
    dataset.load.return_value = [
        Document(i, " " if ids == ["a"] else "text", "") for i in ids
    ]
    with pytest.raises(ValueError, match="document"):
        _checked_documents(dataset)


def test_queue_serializes_calls():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    queue = service.RequestQueue(interval=0)
    started, release = Event(), Event()

    def first():
        started.set()
        assert release.wait(5)

    with ThreadPoolExecutor(2) as pool:
        active = pool.submit(queue.run, first)
        assert started.wait(5)
        pending = pool.submit(queue.run, lambda: "second")
        try:
            with queue.condition:
                assert queue.condition.wait_for(
                    lambda: len(queue.waiting) == 2, timeout=2
                )
            assert not pending.done()
        finally:
            release.set()
        active.result()
        assert pending.result() == "second"


@pytest.mark.parametrize("headroom, attempts", [(1, 1), (2, 2)])
def test_body_timeout_reserves_each_attempt(monkeypatch, headroom, attempts):
    from ragkit.core import models

    monkeypatch.setenv("DEEPSEEK_API_KEY", "offline")
    connection = Mock()
    response = connection.return_value.getresponse.return_value
    response.status = 200
    response.read.side_effect = TimeoutError("private")
    monkeypatch.setattr(models, "HTTPSConnection", connection)
    limit = SpendingLimit("0.32" if headroom == 1 else "0.64")
    client = DeepSeekClient(limit=limit)
    answers = AnswerCache(client, model_version="a", prompt_version=1)
    assert answers.answer([]).finish_reason == "unavailable"
    assert response.read.call_count == attempts
    assert limit.queue.failures == attempts
    with pytest.raises(RuntimeError, match="limit"):
        client.preflight()


def test_malformed_body_is_permanent(monkeypatch):
    from ragkit.core import models

    monkeypatch.setenv("DEEPSEEK_API_KEY", "offline")
    connection = Mock()
    response = connection.return_value.getresponse.return_value
    response.status = 200
    response.read.return_value = b"invalid json"
    monkeypatch.setattr(models, "HTTPSConnection", connection)
    client = DeepSeekClient(limit=SpendingLimit("2"))
    with pytest.raises(RuntimeError, match="failed") as caught:
        client.complete([], [], None)
    assert not isinstance(caught.value, Unavailable)
    assert response.read.call_count == 1


def test_permanent_error_interrupts_transient_streak():
    queue = service.RequestQueue(interval=0)
    busy = Unavailable("busy")
    call = Mock(side_effect=[busy, RuntimeError("HTTP 400"), busy, busy, busy])
    for message in ("busy", "HTTP 400", "busy", "busy"):
        with pytest.raises(RuntimeError, match=message):
            queue.run(call)
    assert queue.healthy()
    with pytest.raises(Unavailable, match="busy"):
        queue.run(call)
    assert not queue.healthy()

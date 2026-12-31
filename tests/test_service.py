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

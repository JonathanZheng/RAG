"""In-process controls for a single provider and interactive answer session."""

import json
from collections import deque
from dataclasses import replace
from threading import Condition
from time import monotonic, sleep

from ragkit.core.types import Reply, Usage


class Unavailable(RuntimeError):
    """A transient provider failure or open circuit."""


class RequestQueue:
    """Serialize attempts in arrival order, including retries."""

    def __init__(self, interval=0.1, cooldown=30):
        self.interval = interval
        self.cooldown = cooldown
        self.condition = Condition()
        self.waiting = deque()
        self.next_start = self.blocked_until = 0
        self.failures = 0

    def healthy(self):
        return monotonic() >= self.blocked_until

    def run(self, call):
        ticket = object()
        with self.condition:
            if len(self.waiting) >= 32:
                raise Unavailable("Request queue full")
            self.waiting.append(ticket)
            self.condition.notify_all()
        try:
            with self.condition:
                self.condition.wait_for(lambda: self.waiting[0] is ticket)
            if not self.healthy():
                raise Unavailable("Circuit open")
            delay = self.next_start - monotonic()
            if delay > 0:
                sleep(delay)
            self.next_start = monotonic() + self.interval
            try:
                result = call()
            except Unavailable:
                self.failures += 1
                if self.failures >= 3:
                    self.blocked_until = monotonic() + self.cooldown
                raise
            except Exception:
                self.failures = 0
                raise
            self.failures = 0
            return result
        finally:
            with self.condition:
                self.waiting.remove(ticket)
                self.condition.notify_all()


class AnswerCache:
    """Opt in for interactive plain answers only. Bind one client per version."""

    def __init__(self, client, *, model_version, prompt_version):
        self.client = client
        self.version = (model_version, prompt_version)
        self.answers = {}

    def answer(self, messages):
        key = self.version, json.dumps(messages, allow_nan=False)
        if key in self.answers:
            return replace(self.answers[key], usage=Usage())
        try:
            reply = self.client.complete(messages, [], None)
        except Unavailable:
            return Reply(
                "Answer service unavailable.", Usage(), finish_reason="unavailable"
            )
        if (
            reply.finish_reason == "stop"
            and not reply.tool_calls
            and reply.text.strip()
        ):
            if len(self.answers) >= 128:
                self.answers.pop(next(iter(self.answers)))
            self.answers[key] = reply
        return reply

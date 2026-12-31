"""One client per run. Share a SpendingLimit across clients in the same run."""

import json
import os
from dataclasses import fields, replace
from datetime import UTC, datetime
from decimal import Decimal
from http.client import HTTPException, HTTPSConnection
from itertools import repeat
from threading import Lock
from time import monotonic
from uuid import uuid4

import holidays
from jsonschema import Draft202012Validator

from ragkit.ops.service import RequestQueue, Unavailable

from .registry import Registry, Variant
from .types import Data, Reply, Usage

_HOLIDAYS = holidays.CN()
# Nanodollars per token, https://api-docs.deepseek.com/quick_start/pricing/
_MISS, _HIT, _OUTPUT = 300, 6, 1200
_SCALE = 1_000_000_000
_CONTEXT = 1 << 20


def cache_report(usage: Usage):
    return {
        "cache_hit_share": usage.cached_tokens / usage.input_tokens
        if usage.input_tokens
        else 0.0,
        "cache_saving_usd": usage.cached_tokens * (_MISS - _HIT) / _SCALE,
    }


def _peak(time: datetime) -> bool:
    return (
        time.weekday() < 5
        and (1 <= time.hour < 4 or 6 <= time.hour < 10)
        and time.date() not in _HOLIDAYS
    )


class SpendingLimit:
    """Reserve peak charges atomically. Unknown charges stay reserved."""

    def __init__(self, usd: str = "0.50"):
        limit = Decimal(str(usd))
        if not limit.is_finite() or limit < 0:
            raise ValueError("Expected a finite nonnegative USD limit")
        self._remaining = int(limit * _SCALE)
        self._lock = Lock()
        self.queue = RequestQueue()
        self.user_id = uuid4().hex

    def _check(self, amount: int):
        if amount > self._remaining:
            raise RuntimeError(
                f"DeepSeek spending limit reached. Required headroom is USD {amount / _SCALE:.9f}"
            )

    def check(self, amount: int):
        with self._lock:
            self._check(amount)

    def reserve(self, amount: int):
        with self._lock:
            self._check(amount)
            self._remaining -= amount

    def settle(self, reserved: int, charge: int):
        with self._lock:
            self._remaining += reserved - charge


def _post(path: str, body: str) -> dict:
    status = None
    transport_failure = False
    try:
        key = os.environ["DEEPSEEK_API_KEY"]
        connection = HTTPSConnection("api.deepseek.com", timeout=60)
        connection.set_debuglevel(0)
        try:
            connection.request(
                "POST",
                path,
                body,
                {"Authorization": "Bearer " + key, "Content-Type": "application/json"},
            )
            response = connection.getresponse()
            status = response.status
            if status == 200:
                result = json.load(response)
                if key not in str(result):
                    return result
        finally:
            connection.close()
    except (OSError, HTTPException):
        transport_failure = True
    except Exception:  # noqa: BLE001, S110
        # Discard transport exceptions and provider bodies, including their chains.
        pass
    key = connection = result = response = None
    detail = f" (HTTP {status})" if type(status) is int else ""
    error = (
        Unavailable
        if transport_failure or status in (None, 408, 429, 500, 502, 503, 504)
        else RuntimeError
    )
    raise error("DeepSeek request failed" + detail)


def _reply(result: dict, seconds: float) -> tuple[Reply, int]:
    counts = result["usage"]
    prompt = counts["prompt_tokens"]
    cached = counts["prompt_cache_hit_tokens"]
    output = counts["completion_tokens"]
    if (
        any(type(n) is not int or n < 0 for n in (prompt, cached, output))
        or prompt == 0
        or cached > prompt
        or counts["prompt_cache_miss_tokens"] != prompt - cached
    ):
        raise ValueError
    cost = (prompt - cached) * _MISS + cached * _HIT + output * _OUTPUT
    created = datetime.fromtimestamp(result["created"], UTC)
    billed = cost if _peak(created) else cost // 2
    choice = result["choices"][0]
    message = choice["message"]
    return Reply(
        text=message["content"] or "",
        usage=Usage(prompt, output, cached, cost / _SCALE, seconds, billed / _SCALE),
        reasoning=message.get("reasoning_content") or "",
        tool_calls=tuple(message.get("tool_calls") or ()),
        logprobs=tuple((choice.get("logprobs") or {}).get("content") or ()),
        finish_reason=choice["finish_reason"],
        system_fingerprint=result.get("system_fingerprint"),
    ), cost


class SchemaRetryError(RuntimeError):
    """Known usage from completed attempts, even if the retry failed."""

    def __init__(self, message: str, usage: Usage):
        super().__init__(message)
        self.usage = usage


class DeepSeekClient:
    def __init__(
        self,
        *,
        id="deepseek-flash",
        thinking=True,
        temperature=None,
        effort=None,
        max_tokens=2000,
        limit: SpendingLimit,
    ):
        if (
            id != "deepseek-flash"
            or type(max_tokens) is not int
            or not 0 < max_tokens <= 384 * 1024
        ):
            raise ValueError("Invalid Flash model or output limit")
        self._limit = limit
        self._options = {
            "model": id,
            "max_tokens": max_tokens,
            "user_id": self._limit.user_id,
            "thinking": {"type": "enabled" if thinking else "disabled"},
        }
        if temperature is not None:
            if thinking or not 0 <= temperature <= 2:
                raise ValueError(
                    "Temperature requires thinking off and a value in [0, 2]"
                )
            self._options["temperature"] = temperature
        if effort is not None:
            if not thinking or effort not in ("low", "high", "max"):
                raise ValueError("Invalid thinking effort")
            self._options["reasoning_effort"] = effort

    def complete(
        self,
        messages: list[Data],
        tools: list[Data],
        schema: Data | None,
        *,
        logprobs: bool = False,
        prefix: str | None = None,
    ) -> Reply:
        payload = dict(self._options, messages=list(messages), logprobs=logprobs)
        if tools:
            functions = [dict(tool) for tool in tools]
            if any(tool.get("type") != "function" for tool in functions):
                raise ValueError("Only function tools are supported")
            payload["tools"] = functions
        if schema is not None:
            payload["response_format"] = {"type": "json_object"}
            payload["messages"].insert(
                0,
                {
                    "role": "system",
                    "content": "Return JSON matching this schema: "
                    + json.dumps(schema),
                },
            )
        path = "/chat/completions"
        if prefix is not None:
            path = "/beta" + path
            payload["messages"].append(
                {"role": "assistant", "content": prefix, "prefix": True}
            )
        body = json.dumps(payload, allow_nan=False)
        if not os.getenv("DEEPSEEK_API_KEY"):
            raise RuntimeError("Set DEEPSEEK_API_KEY")
        if schema is None:
            return self._request(path, body)
        Draft202012Validator.check_schema(schema)
        validator = Draft202012Validator(schema)
        total = Usage()
        for attempt in range(2):
            try:
                reply = self._request(path, body)
            except RuntimeError as error:
                if not attempt:
                    raise
                raise SchemaRetryError(str(error), total) from error
            total = Usage(
                **{
                    f.name: getattr(total, f.name) + getattr(reply.usage, f.name)
                    for f in fields(Usage)
                }
            )
            if reply.tool_calls or reply.finish_reason in (
                "tool_calls",
                "content_filter",
            ):
                return replace(reply, usage=total)
            try:
                value = json.loads(reply.text)
            except json.JSONDecodeError:
                continue
            if validator.is_valid(value):
                return replace(reply, usage=total)
        raise SchemaRetryError("Invalid JSON output after two attempts", total)

    def _reservation(self) -> int:
        return _CONTEXT * _MISS + self._options["max_tokens"] * _OUTPUT

    def preflight(self):
        """Check headroom without holding funds during indexing."""
        self._limit.check(self._reservation())

    def healthy(self):
        """Local readiness, without making a billable probe."""
        try:
            self.preflight()
        except RuntimeError:
            return False
        return bool(os.getenv("DEEPSEEK_API_KEY")) and self._limit.queue.healthy()

    def _request(self, path: str, body: str) -> Reply:
        for attempt in range(2):
            try:
                return self._limit.queue.run(lambda: self._attempt(path, body))
            except Unavailable:
                if attempt or not self.healthy():
                    raise

    def _attempt(self, path: str, body: str) -> Reply:
        reserved = self._reservation()
        self._limit.reserve(reserved)
        start = monotonic()
        result = _post(path, body)
        try:
            reply, cost = _reply(result, monotonic() - start)
        except (
            LookupError,
            ValueError,
            TypeError,
            AttributeError,
            OverflowError,
            OSError,
        ):
            raise RuntimeError("Invalid DeepSeek response") from None
        # Peak accounting keeps the cap safe across billing boundaries.
        self._limit.settle(reserved, cost)
        return reply


class FakeClient:
    def __init__(self, replies=None):
        self._replies = (
            repeat(Reply("OK", Usage())) if replies is None else iter(replies)
        )
        self.calls = []

    def complete(
        self,
        messages: list[Data],
        tools: list[Data],
        schema: Data | None,
        *,
        logprobs: bool = False,
        prefix: str | None = None,
    ) -> Reply:
        self.calls.append((messages, tools, schema, logprobs, prefix))
        try:
            return next(self._replies)
        except StopIteration:
            raise RuntimeError("FakeClient script exhausted") from None


def register_models(registry: Registry):
    registry.register(
        "model",
        "deepseek",
        Variant(
            DeepSeekClient,
            {
                "id": str,
                "thinking": bool,
                "temperature": float,
                "effort": str,
                "max_tokens": int,
            },
            provides=frozenset({"tools"}),
        ),
    )
    registry.register(
        "model", "fake", Variant(FakeClient, provides=frozenset({"tools"}))
    )

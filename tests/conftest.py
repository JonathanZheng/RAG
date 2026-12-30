from datetime import UTC, datetime
from unittest.mock import Mock

import pytest

from ragkit.core import models


@pytest.fixture
def post(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "offline")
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
                        "content": "{}",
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

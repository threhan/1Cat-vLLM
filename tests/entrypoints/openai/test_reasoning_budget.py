# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
from typing import Any

import pytest

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.reasoning_budget import parse_reasoning_budget_policy

POLICY: dict[str, Any] = {
    "budgets": {
        "none": 0,
        "minimal": 1024,
        "low": 4096,
        "medium": 16384,
        "high": 32768,
        "xhigh": 32768,
        "max": 32768,
    },
    "template_efforts": {"minimal": "low", "high": "xhigh", "max": "xhigh"},
    "default_effort": "high",
}


@pytest.fixture(autouse=True)
def policy(monkeypatch):
    monkeypatch.setenv("VLLM_REASONING_EFFORT_POLICY", json.dumps(POLICY))


def request(**kwargs):
    return ChatCompletionRequest(
        model="test", messages=[{"role": "user", "content": "Hi"}], **kwargs
    )


def budget(req):
    return req.to_sampling_params(36864, {}).thinking_token_budget


def template(req):
    return req.build_chat_params(None, "auto").chat_template_kwargs


@pytest.mark.parametrize("effort,expected", POLICY["budgets"].items())
@pytest.mark.parametrize("nested", [False, True])
def test_effort_caps(effort, expected, nested):
    kwargs = (
        {"chat_template_kwargs": {"reasoning_effort": effort}}
        if nested
        else {"reasoning_effort": effort}
    )
    req = request(**kwargs)
    assert budget(req) == expected
    rendered = template(req)
    assert rendered["enable_thinking"] is (effort != "none")
    if effort != "none":
        assert rendered["reasoning_effort"] == POLICY["template_efforts"].get(
            effort, effort
        )


@pytest.mark.parametrize(
    "explicit,expected", [(0, 0), (7, 7), (-1, None), (None, None)]
)
def test_explicit_override(explicit, expected):
    assert (
        budget(request(reasoning_effort="low", thinking_token_budget=explicit))
        == expected
    )


def test_default_and_off():
    assert budget(request()) == 32768
    req = request(
        reasoning_effort="high",
        thinking_token_budget=123,
        chat_template_kwargs={"enable_thinking": False, "preserve_thinking": True},
    )
    assert budget(req) == 0
    assert template(req)["enable_thinking"] is False
    assert template(req)["preserve_thinking"] is True


def test_policy_disabled_is_compatible(monkeypatch):
    monkeypatch.delenv("VLLM_REASONING_EFFORT_POLICY")
    assert budget(request(reasoning_effort="low")) is None
    assert budget(request(thinking_token_budget=7)) == 7
    assert template(request(reasoning_effort="high"))["reasoning_effort"] == "high"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"reasoning_effort": "invalid"},
        {"chat_template_kwargs": {"reasoning_effort": []}},
        {"chat_template_kwargs": {"enable_thinking": "false"}},
        {
            "reasoning_effort": "low",
            "chat_template_kwargs": {"reasoning_effort": "high"},
        },
        {"thinking_token_budget": 2**31},
        {"thinking_token_budget": True},
        {"thinking_token_budget": -2},
    ],
)
def test_invalid_request(kwargs):
    with pytest.raises(ValueError):
        request(**kwargs)


@pytest.mark.parametrize(
    "raw",
    [
        "[]",
        "{}",
        '{"budgets":{"low":true}}',
        '{"budgets":{"none":1}}',
        '{"budgets":{"low":4096},"default_effort":"high"}',
    ],
)
def test_invalid_policy(raw):
    with pytest.raises(ValueError):
        parse_reasoning_budget_policy(raw)


def test_request_isolation_and_revalidation():
    original = {"preserve_thinking": True, "reasoning_effort": "high"}
    high = request(chat_template_kwargs=original)
    low = request(reasoning_effort="low")
    assert budget(high) == 32768 and budget(low) == 4096
    assert original == {"preserve_thinking": True, "reasoning_effort": "high"}
    assert budget(ChatCompletionRequest.model_validate(high)) == 32768
    assert (
        budget(
            ChatCompletionRequest.model_validate(high.model_dump(exclude_unset=True))
        )
        == 32768
    )

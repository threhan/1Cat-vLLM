# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in, deployment-specific effort budgets; no model-name heuristics."""

import json
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

EFFORTS = frozenset({"none", "minimal", "low", "medium", "high", "xhigh", "max"})
MAX_BUDGET = 2**31 - 1


@dataclass(frozen=True)
class ReasoningBudgetPolicy:
    budgets: dict[str, int]
    template_efforts: dict[str, str]
    default_effort: str | None


@dataclass(frozen=True)
class ReasoningBudgetResolution:
    budget: int | None
    template_kwargs: dict[str, Any]
    effort: str | None
    source: str


@lru_cache(maxsize=8)
def parse_reasoning_budget_policy(raw: str) -> ReasoningBudgetPolicy:
    data = json.loads(raw)
    if not isinstance(data, dict) or set(data) - {
        "budgets",
        "template_efforts",
        "default_effort",
    }:
        raise ValueError("Invalid reasoning effort policy fields")
    budgets = data.get("budgets", {})
    templates = data.get("template_efforts", {})
    default = data.get("default_effort")
    if not isinstance(budgets, dict) or not budgets:
        raise ValueError("Reasoning effort policy requires nonempty budgets")
    for effort, budget in budgets.items():
        if (
            effort not in EFFORTS
            or type(budget) is not int
            or not 0 <= budget <= MAX_BUDGET
        ):
            raise ValueError("Effort budgets must be nonnegative int32 values")
    if budgets.get("none", 0) != 0:
        raise ValueError("The none effort budget must be zero")
    if not isinstance(templates, dict) or any(
        key not in EFFORTS or not isinstance(value, str) or not value
        for key, value in templates.items()
    ):
        raise ValueError("Invalid template effort mapping")
    if default is not None and (not isinstance(default, str) or default not in budgets):
        raise ValueError("Default effort must have a configured budget")
    return ReasoningBudgetPolicy(budgets, templates, default)


def resolve_reasoning_budget(
    policy: ReasoningBudgetPolicy,
    effort: str | None,
    template_kwargs: dict[str, Any] | None,
    budget: int | None,
    budget_is_explicit: bool,
) -> ReasoningBudgetResolution:
    kwargs = dict(template_kwargs or {})
    template_effort = kwargs.get("reasoning_effort")
    if template_effort is not None and (
        not isinstance(template_effort, str) or template_effort not in EFFORTS
    ):
        raise ValueError("Unsupported chat_template_kwargs.reasoning_effort")
    if effort is not None and template_effort is not None and effort != template_effort:
        raise ValueError("Conflicting top-level and template reasoning_effort")
    if "enable_thinking" in kwargs and type(kwargs["enable_thinking"]) is not bool:
        raise ValueError("enable_thinking must be a boolean")
    if budget is not None and (
        type(budget) is not int or not 0 <= budget <= MAX_BUDGET
    ):
        raise ValueError("thinking_token_budget must fit a nonnegative int32")
    selected = effort or template_effort or policy.default_effort
    disabled = selected == "none" or kwargs.get("enable_thinking") is False
    resolved: int | None
    if disabled:
        resolved, source = 0, "disabled"
    elif budget_is_explicit:
        # Explicit null/-1 means uncapped; preserve it instead of applying a default.
        resolved, source = budget, "explicit"
    elif selected is None:
        resolved, source = budget, "unchanged"
    elif selected in policy.budgets:
        resolved, source = policy.budgets[selected], "effort"
    else:
        raise ValueError(f"No thinking budget configured for effort {selected!r}")
    if disabled:
        kwargs["enable_thinking"] = False
        kwargs.pop("reasoning_effort", None)
    elif selected is not None:
        kwargs["enable_thinking"] = True
        kwargs["reasoning_effort"] = policy.template_efforts.get(selected, selected)
    return ReasoningBudgetResolution(resolved, kwargs, selected, source)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PP8 independent verification frames and conservative DSpark admission."""

from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from tests.v1.test_1214_sample import executor, request, step
from vllm.models.deepseek_v41.pipeline_1214 import Pipeline


def group():
    e = executor(request(3), request(1))
    e.multi_draft = e.draft = True

    def call(**data):
        e.calls.append(data)
        if "propose" in data:
            return {
                "drafts": torch.tensor(
                    [
                        [4, 5, 6, 7, 8] if row[0] == 3 else [11, 12, 13, 14, 15]
                        for row in data["propose"]
                    ]
                )
            }
        return {"ids": torch.tensor([11, 17, 99, 4, 5, 6, 7, 8, 20])}

    e.runner.call = call
    return e


def sample(e, x=1, y=2):
    e.pending = (["3", "1"], {"3": torch.tensor([x]), "1": torch.tensor([y])}, {})
    return e._sample(None).sampled_token_ids


def test_group_rejection_and_unrelated_row():
    e = group()
    e.draft = False
    e._execute(step({"1": 3, "3": 6}, {"3": [4, 5, 6, 7, 8], "1": [11, 12]}))
    assert len(e.calls) == 1
    frame = e.calls[0]
    assert frame["verify_parts"].tolist() == [3, 6]
    assert frame["slots"].tolist() == [1] * 3 + [3] * 6
    assert frame["windows"][:, 0].tolist() == [30, 11, 12, 30, 4, 5, 6, 7, 8]
    assert e._sample(None).sampled_token_ids == [[11, 17], [4, 5, 6, 7, 8, 20]]
    assert [e.requests[k].accepted for k in ("1", "3")] == [1, 5]
    assert [e.requests[k].id_rows for k in ("1", "3")] == [3, 6]


def test_shadow_then_real():
    e = group()
    assert sample(e) == [[1], [2]]
    assert e.draft_ids is None and len(e.calls) == 1
    for a, b in [(4, 11), (5, 12)]:
        assert sample(e, a, b) == [[a], [b]]
        assert e.draft_ids is None and len(e.calls) == 1
    e.requests["1"].width = 2
    assert sample(e, 6, 13) == [[6], [13]]
    assert e.draft_ids.req_ids == ["3", "1"]
    assert e.draft_ids.draft_token_ids == [[4, 5, 6, 7, 8], [11, 12]]
    assert len(e.calls) == 2
    assert e.requests["3"].proposed == 0


def test_shadow_miss_blocks_group():
    e = group()
    sample(e)
    for a, b in [(4, 11), (5, 7), (6, 13), (7, 14)]:
        sample(e, a, b)
        assert e.draft_ids is None
    assert len(e.calls) == 1
    assert e.requests["1"].multi_blocked and not e.requests["3"].multi_blocked
    assert e.requests["3"].multi_probe == ()


@pytest.mark.parametrize(
    "case", ["off", "quota", "pause", "image", "stop", "remaining", "budget", "width"]
)
def test_guard(case):
    e = group()
    r = e.requests["3"]
    if case == "off":
        e.multi_draft = False
    if case == "quota":
        r.params.max_tokens = 24
    if case == "pause":
        r.pause_until = 20
    if case == "image":
        r.images = {0: torch.ones(1)}
    if case == "remaining":
        e.limit = 24
    if case == "budget":
        r.params.max_tokens = 6
    if case == "width":
        r.width = 2
    sample(e, 99 if case == "stop" else 1)
    assert not e.calls and e.draft_ids is None


@pytest.mark.parametrize(
    "change",
    [
        {"logprobs": 0},
        {"structured_outputs": NS()},
        {"temperature": 0.5},
        {"thinking_token_budget": 3},
    ],
)
def test_mixed_uses_original_query(change):
    e = executor(request(3), request(1, **change))
    e.multi_draft = True
    e._execute(step({"1": 3, "3": 3}, {"1": [4, 5], "3": [11, 12]}))
    assert len(e.calls) == 2 and all("verify" in f and "pick" not in f for f in e.calls)


def test_invalid_replies():
    e = group()
    e.runner.call = lambda **kw: dict(drafts=torch.ones(1, 5, dtype=torch.long))
    with pytest.raises(ValueError, match="draft rows"):
        sample(e)
    e = group()
    e.runner.call = lambda **kw: dict(ids=torch.ones(3, dtype=torch.long))
    with pytest.raises(ValueError, match="greedy response"):
        e._execute(step({"1": 3, "3": 3}, {"1": [4, 5], "3": [11, 12]}))


@pytest.mark.parametrize(
    "case",
    [
        "valid",
        "overlap",
        "repeated",
        "short",
        "shape",
        "dtype",
        "gap",
        "unknown",
        "count",
    ],
)
def test_atomic_depth(case):
    p = Pipeline.__new__(Pipeline)
    p.engine = NS(adapter=object())
    p.slots, p.context = 8, 215040
    p.depth = np.array([0, 6, 0, 3, 0, 0, 0, 0])
    before = p.depth.copy()
    req = dict(
        pos=torch.tensor([3, 4, 5, 6, 7, 8, 9, 10, 11]),
        slots=torch.tensor([3] * 3 + [1] * 6),
        windows=torch.zeros(9, 4, dtype=torch.long),
    )
    counts = [3, 6]
    if case == "overlap":
        req["slots"][5] = 3
    if case == "repeated":
        req["slots"][3:] = 3
    if case == "short":
        counts = [3, 5]
    if case == "shape":
        req["windows"] = req["windows"][:, :3]
    if case == "dtype":
        req["pos"] = req["pos"].int()
    if case == "gap":
        req["pos"][3:] += 2
    if case == "unknown":
        req["other"] = torch.zeros(1)
    if case == "count":
        counts = [3, 6.0]
    if case == "valid":
        tasks = p._verification_blocks(req, counts)
        assert [stop for stop, _ in tasks] == [6, 12]
        assert p.depth[[3, 1]].tolist() == [6, 12]
        return
    with pytest.raises(ValueError):
        p._verification_blocks(req, counts)
    assert np.array_equal(before, p.depth)


def test_runtime_failure_requires_reload():
    p = Pipeline.__new__(Pipeline)
    p.engine = NS(adapter=object())
    p.slots, p.context = 2, 215040
    p.depth = np.array([0, 0])

    def fail(jobs):
        assert len(jobs) == 2
        raise RuntimeError("simulated device error")

    p._run_verifiers = fail
    req = dict(
        pos=torch.tensor([0, 1, 2, 0, 1, 2]),
        slots=torch.tensor([0, 0, 0, 1, 1, 1]),
        windows=torch.zeros(6, 4, dtype=torch.long),
        verify_parts=torch.tensor([3, 3]),
    )
    with pytest.raises(RuntimeError, match="device error"):
        p.forward(req)
    with pytest.raises(RuntimeError, match="reload the pipeline"):
        p.forward({})

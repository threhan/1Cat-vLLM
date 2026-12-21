# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Independent DSpark admission must never shift verification to another slot."""

import pytest
import torch

from tests.v1.test_1214_multi import group, sample
from tests.v1.test_1214_sample import executor, request, step


def test_shadow_miss_blocks_only_the_failed_slot():
    e = group()
    e.selective = True
    for a, b in [(1, 2), (4, 11), (5, 7)]:
        assert sample(e, a, b) == [[a], [b]]
        assert e.draft_ids is None
    assert e.requests["1"].multi_blocked
    assert sample(e, 6, 13) == [[6], [13]]
    assert e.draft_ids.req_ids == ["3"]
    assert e.draft_ids.draft_token_ids == [[4, 5, 6, 7, 8]]
    assert e.calls[-1]["propose"].tolist() == [[3, 4, 6, 5]]


@pytest.mark.parametrize("selective", [False, True])
def test_newcomer_never_enters_real_proposals(selective):
    e = group()
    e.selective = selective
    e.requests["1"].multi_probe = ()
    e.requests["1"].width = 2
    sample(e, 8, 9)
    assert e.requests["3"].multi_probe == (4, 5, 6)
    if not selective:
        assert e.draft_ids is None
        assert e.calls[0]["propose"].tolist() == [[3, 1, 8, 5]]
        return
    assert e.calls[0]["propose"].tolist() == [[3, 1, 8, 5], [1, 1, 9, 2]]
    assert e.draft_ids.req_ids == ["1"]
    assert e.draft_ids.draft_token_ids == [[11, 12]]
    sample(e, 4, 2)
    assert e.requests["3"].multi_probe == (5, 6)
    assert e.calls[-1]["propose"].tolist() == [[1, 2, 2, 2]]
    assert e.draft_ids.req_ids == ["1"]


@pytest.mark.parametrize("case", ["pause", "stop", "quota", "width", "pending", "tail"])
def test_individual_exclusions(case):
    e = group()
    e.selective = True
    r = e.requests["3"]
    e.requests["1"].multi_probe = ()
    if case == "pause":
        r.pause_until = 20
    if case == "quota":
        r.params.max_tokens = 24
    if case == "width":
        r.width = 2
    if case == "pending":
        r.multi_probe = (1, 2, 3)
    if case == "tail":
        r.multi_probe = ()
        r.params.max_tokens = 6
    sample(e, 99 if case == "stop" else 1)
    assert e.calls[0]["propose"].tolist() == [[1, 1, 2, 5]]
    assert e.draft_ids.req_ids == ["1"]
    assert e.draft_ids.draft_token_ids == [[11, 12, 13, 14, 15]]


@pytest.mark.parametrize("case", ["image", "budget", "off", "partial"])
def test_group_guards_still_apply(case):
    e = group()
    e.selective = True
    e.requests["1"].multi_probe = ()
    if case == "image":
        e.requests["3"].images = {0: torch.ones(1)}
    if case == "budget":
        e.requests["3"].params.thinking_token_budget = 1
    if case == "off":
        e.multi_draft = False
    if case == "partial":
        e.pending = (["3", "1"], {"1": torch.tensor([3])}, {})
        e._sample(None)
    elif case == "budget":
        rows = {"3": torch.tensor([[0.0, 1.0]]), "1": torch.tensor([[1.0, 0.0]])}
        e.pending = (["3", "1"], rows, {})
        e._sample(None)
    else:
        sample(e)
    assert not e.calls and e.draft_ids is None


def test_verify_parts_and_ordinary_rows_preserve_scheduler_order():
    e = executor(*(request(i) for i in (7, 4, 3, 2)))
    e.selective = e.multi_draft = True

    def run(**data):
        e.calls.append(data)
        if "verify_parts" in data:
            assert data["verify_parts"].tolist() == [6, 3]
            assert data["slots"].tolist() == [4] * 6 + [2] * 3
            assert data["windows"][:, 0].tolist() == [30, 4, 5, 6, 7, 8, 30, 11, 12]
            return {"ids": torch.tensor([4, 5, 6, 7, 8, 20, 11, 17, 98])}
        assert "verify" not in data and "bulk" not in data
        assert data["slots"].tolist() == [7, 3]
        return {"ids": torch.tensor([23, 25])}

    e.runner.call = run
    e._execute(
        step(
            {"7": 1, "4": 6, "3": 1, "2": 3},
            {"2": [11, 12], "4": [4, 5, 6, 7, 8]},
        )
    )
    assert len(e.calls) == 2
    out = e._sample(None)
    assert out.req_ids == ["7", "4", "3", "2"]
    assert out.sampled_token_ids == [[23], [4, 5, 6, 7, 8, 20], [25], [11, 17]]
    assert [e.requests[k].proposed for k in out.req_ids] == [0, 5, 0, 2]
    assert [e.requests[k].accepted for k in out.req_ids] == [0, 5, 0, 1]


def test_one_verified_slot_and_regular_decode():
    e = executor(request(6), request(0))
    e.selective = e.multi_draft = True
    e._execute(step({"6": 1, "0": 3}, {"0": [7, 8]}))
    assert len(e.calls) == 2
    assert "verify" in e.calls[0] and "verify" not in e.calls[1]
    assert e._sample(None).sampled_token_ids == [[7], [7, 14]]


def test_single_request_keeps_original_policy_after_cohort_exits():
    e = executor(request(1))
    e.draft = e.selective = e.multi_draft = True
    e.requests["1"].multi_blocked = True
    e.pending = (["1"], {"1": torch.tensor([3])}, {})
    e._sample(None)
    assert e.draft_ids.req_ids == ["1"]
    assert e.draft_ids.draft_token_ids == [[7, 8, 9, 10, 11]]

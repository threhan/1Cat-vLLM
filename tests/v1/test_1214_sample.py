# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Safety, trace accounting and DSpark contracts for PP8 compact sampling."""

from itertools import count
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from vllm.v1.executor import deepseek_1214 as executor_module
from vllm.v1.executor.deepseek_1214 import Deepseek1214Executor, Request


def request(slot=0, **kwargs):
    params = dict(
        temperature=0,
        repetition_penalty=1,
        presence_penalty=0,
        frequency_penalty=0,
        bad_words_token_ids=None,
        allowed_token_ids=None,
        logit_bias=None,
        structured_outputs=None,
        min_tokens=0,
        max_tokens=128,
        all_stop_token_ids={99},
        logprobs=None,
        thinking_token_budget=None,
    )
    params.update(kwargs)
    return Request(slot, 1, [30], NS(**params), None)


def executor(*requests):
    e = Deepseek1214Executor.__new__(Deepseek1214Executor)
    e.requests = {str(r.slot): r for r in requests}
    e.trace = e.pick = e.short = True
    e.draft = e.dynamic = False
    e.chunk, e.depth, e.limit = 128, 8, 215040
    e.free = set()
    e.calls = []

    def forward(**data):
        e.calls.append(data)
        if "propose" in data:
            return {"drafts": torch.tensor([[7, 8, 9, 10, 11]])}
        ids = (
            torch.tensor([7, 14, 20])
            if "verify" in data
            else torch.full((len(set(data["slots"])),), 7, dtype=torch.int64)
        )
        if "pick" in data:
            return {"ids": ids}
        return {"logits": torch.nn.functional.one_hot(ids, 32).float()}

    e.runner = NS(call=forward)
    return e


def step(sizes, drafts=None, **flags):
    return NS(
        finished_req_ids=[],
        scheduled_new_reqs=[],
        scheduled_cached_reqs=NS(
            req_ids=list(sizes), num_computed_tokens=[0] * len(sizes)
        ),
        num_scheduled_tokens=sizes,
        scheduled_spec_decode_tokens=drafts or {},
        **flags,
    )


@pytest.mark.parametrize(
    "change",
    [
        {"temperature": 0.3},
        {"logprobs": 0},
        {"prompt_logprobs": 1},
        {"logprob_token_ids": [9]},
        {"bad_words_token_ids": [[2, 3]]},
        {"bad_words": ["hello"]},
        {"min_tokens": 1},
        {"logit_bias": {1: 2}},
        {"allowed_token_ids": [1]},
        {"repetition_penalty": 1.1},
        {"presence_penalty": 0.1},
        {"frequency_penalty": 0.5},
        {"structured_outputs": NS()},
        {"extra_args": {"custom": True}},
        {"logits_processors": [1]},
        {"thinking_token_budget": 0},
        {"top_p": 0.5},
        {"top_k": 2},
        {"min_p": 0.1},
    ],
)
def test_mixed_step_stays_on_logits(change):
    e = executor(request(), request(1, **change))
    assert e.requests["0"].can_pick()
    assert not e.requests["1"].can_pick()
    # Different RPCs, same scheduler step. Restriction also protects the other RPC.
    e._execute(step({"0": 3, "1": 1}, {"0": [7, 8]}))
    assert len(e.calls) == 2
    assert all("pick" not in c for c in e.calls)
    assert e.requests["0"].logits_rows == 3


def test_grammar_and_unexpected_mask():
    e = executor(request())
    e._execute(step({"0": 1}, has_structured_output_requests=True))
    assert "pick" not in e.calls[0]
    grammar = NS(
        structured_output_request_ids=["0"],
        grammar_bitmask=np.array([[1 << 6]], dtype=np.int32),
    )
    assert e._sample(grammar).sampled_token_ids == [[6]]
    with pytest.raises(ValueError):
        e._draw(e.requests["0"], torch.tensor(7), np.array([1], np.int32), None)


@pytest.mark.parametrize("compact", [False, True])
def test_greedy_verification_and_width(compact, monkeypatch):
    r = request()
    ticks = count(int(r.admitted) + 1)
    monkeypatch.setattr(executor_module, "time", NS(monotonic=lambda: next(ticks)))
    r.width = 2
    e = executor(r)
    e.pick = e.short = e.trace = compact
    e.draft = True
    e._execute(step({"0": 3}, {"0": [7, 8]}))
    assert ("pick" in e.calls[0]) == compact
    assert e._sample(None).sampled_token_ids == [[7, 14]]
    assert (r.proposed, r.accepted) == (2, 1)
    assert e.calls[-1]["propose"].tolist() == [[0, 2, 14] + ([2] if compact else [])]
    assert e.draft_ids.draft_token_ids == [[7, 8]]
    assert r.logits_rows == 0
    if compact:
        assert r.id_rows == 3
        assert r.target_s == r.sample_s == r.draft_s == 1
    else:
        assert r.id_rows == 0
        assert r.target_s == r.sample_s == r.draft_s == 0


def test_multislot_and_bulk_shape():
    a, b = request(), request(1)
    e = executor(a, b)
    e._execute(step({"0": 1, "1": 1}))
    assert e._sample(None).sampled_token_ids == [[7], [7]]
    assert a.id_rows == b.id_rows == 1 and a.target_s == b.target_s
    a.tokens = [9] * 260
    a.prompt = 260
    e._execute(step({"0": 260}))
    assert "bulk" in e.calls[-1] and "pick" in e.calls[-1]
    assert e._sample(None).sampled_token_ids == [[7]]


def test_reject_nonfinite_and_preserve_thinking_boundary():
    r = request()
    e = executor(r)
    with pytest.raises(ValueError):
        e._draw(r, torch.tensor(-1), None, None)
    r.append(128821)
    r.tokens.extend([2] * 98303)
    assert e._draw(r, torch.tensor(7), None, None) == (7, None)
    r.append(7)
    assert e._draw(r, torch.tensor(8), None, None) == (128822, None)
    r.append(128822)
    assert e._draw(r, torch.tensor(9), None, None) == (9, None)


def test_reject_bad_rpc_shape():
    e = executor(request())
    e.runner = NS(call=lambda **kw: {"ids": torch.tensor([1, 2])})
    with pytest.raises(ValueError):
        e._query([("0", 0, 1)])
    with pytest.raises(ValueError):
        e._query([("0", 0, 1)], allow_pick=False)

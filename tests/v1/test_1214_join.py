# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from tests.v1.test_1214_sample import executor, request, step
from vllm.models.deepseek_v41.pipeline_1214 import SHORT_GRAPHS, Pipeline, _short_prompt
from vllm.v1.executor.deepseek_1214 import _warm_lengths


@pytest.mark.parametrize(
    "text", ["8", "49", "10,10", "12,15,21,25", "0", "-1", "17,", "zz"]
)
def test_invalid_warm(text):
    with pytest.raises(ValueError):
        _warm_lengths(text, 215040)


def test_lengths():
    assert _warm_lengths("9,15,48", 100) == (9, 15, 48)
    assert _short_prompt(9, 9) and _short_prompt(48, 48)
    assert not any(
        _short_prompt(n, t) for n, t in [(8, 8), (49, 49), (9, 10), (33, 999)]
    )


def pipeline():
    p = Pipeline.__new__(Pipeline)
    p.slots = 8
    p.context = 215040
    p.engine = NS(adapter=object())
    p.depth = np.zeros(8, dtype=np.int64)
    p.graphs = True
    p.prefill = SHORT_GRAPHS
    p.pick = True
    p.trace = None
    return p


def pack(slots, pos):
    return dict(
        slots=torch.tensor(slots),
        pos=torch.tensor(pos),
        windows=torch.zeros((len(pos), 4), dtype=torch.int64),
    )


@pytest.mark.parametrize("tail", [[1], [1, 3], [1, 3, 7]])
def test_split(tail):
    p = pipeline()
    jobs = p._verification_blocks(
        pack([2] * 3 + tail, [0, 1, 2] + [0] * len(tail)), [3], len(tail)
    )
    assert len(jobs) == 2 and jobs[-1][1]["slots"].tolist() == tail and p.depth[2] == 3
    assert (p.depth[tail] == 1).all()


@pytest.mark.parametrize("tail", [[2], [3, 3], [3, 2], [1] * 8, [9]])
def test_conflict(tail):
    p = pipeline()
    with pytest.raises(ValueError):
        p._verification_blocks(
            pack([2] * 3 + tail, [0, 1, 2] + [0] * len(tail)), [3], len(tail)
        )
    assert not p.depth.any()


@pytest.mark.parametrize(
    "tail",
    [torch.tensor([0]), torch.tensor([1, 2]), torch.tensor([1.0]), torch.tensor([-1])],
)
def test_malformed(tail):
    p = pipeline()
    with pytest.raises(ValueError):
        p._verify_slots(
            dict(**pack([2] * 3 + [3], [0, 1, 2, 0]), decode_tail=tail), [3]
        )
    assert not p.depth.any()


def test_proposals_suffix():
    e = executor(*(request(i) for i in (7, 4, 3, 2)))
    e.multi_draft = e.join_decode = True

    def call(**x):
        e.calls.append(x)
        assert x["verify_parts"].tolist() == [6, 3] and x["decode_tail"].tolist() == [2]
        assert x["windows"][:, 0].tolist() == [30, 4, 5, 6, 7, 8, 30, 11, 12, 30, 30]
        return {"ids": torch.tensor([4, 5, 6, 7, 8, 20, 11, 17, 98, 23, 25])}

    e.runner.call = call
    e._execute(
        step({"7": 1, "4": 6, "3": 1, "2": 3}, {"2": [11, 12], "4": [4, 5, 6, 7, 8]})
    )
    assert len(e.calls) == 1
    out = e._sample(None)
    assert out.req_ids == ["7", "4", "3", "2"] and out.sampled_token_ids == [
        [23],
        [4, 5, 6, 7, 8, 20],
        [25],
        [11, 17],
    ]


def test_short_order():
    p = pipeline()

    def run(jobs, all_rows):
        assert not all_rows
        return [(stop, int(block["slots"][0])) for stop, block in jobs]

    p._run_verifiers = run
    r = p._prefill(
        dict(
            **pack([6] * 13 + [2] * 19, list(range(13)) + list(range(19))),
            parts=torch.tensor([13, 19]),
            bulk=torch.tensor([128, 8]),
        )
    )
    assert r == [(13, 6), (19, 2)]
    assert p.depth.tolist() == [0, 0, 19, 0, 0, 0, 13, 0]

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from vllm.models.deepseek_v41.pipeline_1214 import Pipeline, graph_width


def test_fine_lengths():
    for n in (
        1,
        128,
        8192,
        8193,
        16384,
        16385,
        32769,
        45000,
        65536,
        81000,
        89023,
        131073,
        215040,
    ):
        assert (
            n <= graph_width(n, 215040, True) <= graph_width(n, 215040, False) <= 215040
        )
    assert graph_width(45686, 215040, True) == 49152
    assert graph_width(89025, 215040, True) == 98304


def setup():
    p = Pipeline.__new__(Pipeline)
    p.engine = NS(adapter=True)
    p.stages = [1, 2]
    p.slots = 8
    p.context = 215040
    p.depth = np.zeros(8, dtype=np.int64)
    p._remote = lambda block: block
    rows = []

    def task(i, prev, stop, final):
        b = prev.result()
        if i == 0:
            return b
        slot = int(b["slots"][0])
        rows.append((slot, stop, final))
        if final:
            return {"ids": torch.tensor([slot])}

    p._stage_task = task
    return p, rows


def inputs():
    return dict(
        slots=torch.tensor([6] * 260 + [1] * 70 + [4] * 135),
        pos=torch.cat([torch.arange(n) for n in [260, 70, 135]]),
        windows=torch.zeros(465, 4, dtype=torch.long),
        parts=torch.tensor([260, 70, 135]),
        bulk=torch.tensor([128, 3]),
        pick=torch.ones(1),
    )


def test_interleave():
    p, rows = setup()
    assert p.forward(inputs())["ids"].tolist() == [6, 1, 4]
    assert rows == [
        (6, 128, False),
        (1, 70, True),
        (4, 128, False),
        (6, 256, False),
        (4, 135, True),
        (6, 260, True),
    ]
    assert p.depth.tolist() == [0, 70, 0, 0, 135, 0, 260, 0]


@pytest.mark.parametrize(
    "s", [[], [260, 70, 134], [260, 70, 1, 134], [260, 70, 0, 135], [260, 71, 134]]
)
def test_bad_groups(s):
    p, rows = setup()
    with pytest.raises(ValueError):
        p.forward({**inputs(), "parts": torch.tensor(s)})
    assert not rows

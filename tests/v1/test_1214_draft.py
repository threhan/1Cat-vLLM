# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark block inputs, head truncation and static graph replay contract."""

from contextlib import nullcontext
from types import SimpleNamespace as NS

import pytest
import torch
from torch.nn import functional as F

from vllm.models.deepseek_v41 import draft_1214 as module


def make(monkeypatch):
    d = module.Draft.__new__(module.Draft)
    d.graphs = None
    d.slots = 2
    d.devices = ["cpu"] * 3
    embedding = NS(data=range(129280))
    d.engine = NS(adapter=NS(tensors={"token_embd.weight": embedding}))
    d.output = {"output.weight": (None, None)}
    d.params = {
        "output_norm.weight": (None,),
        "markov_w1.weight": (torch.eye(8),),
        "markov_w2.weight": (torch.eye(8).roll(1, dims=0),),
    }
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(
        module,
        "gguf_embedding",
        lambda t, ids: ids.astype("float32").reshape(5, 1).repeat(8, axis=1),
    )
    monkeypatch.setattr(module, "collapse_hc", lambda x, pre, w: x[:, 0])
    return d


@pytest.mark.parametrize("width", [2, 5])
def test_short_head_keeps_all_inputs(monkeypatch, width):
    d = make(monkeypatch)
    blocks = []
    heads = []
    steps = []
    linear = F.linear

    def markov(*args):
        steps.append(1)
        return linear(*args)

    def dense(x, *args):
        heads.append(len(x))
        return torch.zeros(len(x), 8)

    def block(i, x, pre, pos, slot):
        assert x[:, 0, 0].tolist() == [2, 128799, 128799, 128799, 128799]
        assert slot == 1 and len(pre) == 5
        assert pos.tolist() == [90000, 90001, 90002, 90003, 90004]
        blocks.append(i)
        return x, pre

    monkeypatch.setattr(F, "linear", markov)
    monkeypatch.setattr(module, "dense", dense)
    d._block = block
    ids = d.propose(1, 90000, 2, width)
    assert ids.tolist() == [3, 4, 5, 6, 7][:width] + [0] * (5 - width)
    assert ids.dtype == torch.int64
    assert blocks == [0, 1, 2]
    assert heads == [width] and len(steps) == width


def test_local_dynamic_inputs(monkeypatch):
    d = make(monkeypatch)
    ring = torch.arange(2 * 128).reshape(2, 128)
    x = torch.zeros(5, 4, 8)
    pre = torch.ones(5, 4)
    meta = torch.zeros(3, dtype=torch.long)

    def block(i, x, pre, pos, slot):
        assert slot.shape == (1,)
        prev = (pos[:1] + torch.arange(-128, 0)) % 128
        return ring[slot, prev], pre

    d._block = block
    d._head = lambda h, pre, previous, width: (h, previous.item(), width)
    for slot, start, anchor, width in [(1, 37, 3, 2), (0, 8192, 1, 5)]:
        meta.copy_(torch.tensor([slot, start, anchor]))
        h, token, n = d._local(2, x, pre, meta, width)
        assert torch.equal(h, ring[slot].roll(-start))
        assert (token, n) == (anchor, width)


@pytest.mark.parametrize("params", [(0, 0, 1, 3), (2, 0, 1), (0, -1, 1), (0, 3, -1)])
def test_bad_input(monkeypatch, params):
    d = make(monkeypatch)
    with pytest.raises(ValueError):
        d.propose(*params)

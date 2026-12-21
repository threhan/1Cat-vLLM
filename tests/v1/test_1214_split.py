# SPDX-License-Identifier: Apache-2.0
"""Exact independent DSpark proposals and strictly typed PP8 tiles."""

from types import SimpleNamespace

import pytest
import torch

from tests.v1.test_1214_cold import valid
from vllm.models.deepseek_v41 import packed_1214 as pack
from vllm.models.deepseek_v41.draft_1214 import Draft


def test_xxs():
    x, w, _, ids = valid()
    w.shape = (384, 5120, 882)
    assert pack._down_shape(x, w, pack.Q.IQ3_XXS, ids, xxs=True)
    assert not pack._down_shape(x, w, pack.Q.IQ3_XXS, ids)
    assert not pack._down_shape(x, w, pack.Q.IQ3_S, ids, xxs=True)
    w.shape = (384, 5120, 990)
    assert not pack._down_shape(x, w, pack.Q.IQ3_XXS, ids, xxs=True)


@pytest.mark.parametrize("size", [1, 6, 127, 129, 256])
def test_no_wrong_shape_launch(monkeypatch, size):
    x, w, _, ids = valid()
    x.shape = (size * 6, 2304)
    ids.shape = (size * 6, 1)
    w.shape = (384, 5120, 882)
    monkeypatch.setattr(pack, "routed", lambda *args: args)
    assert pack._project_down((None, True), x, w, pack.Q.IQ3_XXS, ids) == (
        x,
        w,
        pack.Q.IQ3_XXS,
        ids,
    )


@pytest.mark.parametrize("graphs,n", [({}, 8), ({}, 2), ({}, 1), (None, 3)])
def test_proposals(graphs, n):
    args = []

    def propose(*values, defer=False):
        args.append((values, defer))
        return torch.tensor([*values, 0])

    d = SimpleNamespace(graphs=graphs, slots=8, propose=propose)
    rows = [[7 - i, 120 + i, 2 * i, 5 if i % 2 else 2] for i in range(n)]
    assert Draft.propose_many(d, rows).tolist() == [r + [0] for r in rows]
    assert args == [(tuple(r), graphs is not None and n > 1) for r in rows]


def test_reject_duplicate():
    d = SimpleNamespace(graphs={}, slots=8)
    with pytest.raises(ValueError, match="independent"):
        Draft.propose_many(d, [[0, 13, 123, 5], [0, 14, 234, 2]])


def test_snapshot():
    from contextlib import nullcontext
    from unittest.mock import patch

    import numpy as np

    d = Draft.__new__(Draft)
    d.slots = 8
    d.graphs = {}
    d.devices = [torch.device("cpu")]
    d.engine = SimpleNamespace(
        adapter=SimpleNamespace(
            tensors={"token_embd.weight": SimpleNamespace(data=range(32))}
        )
    )
    reusable = torch.zeros(5, dtype=torch.long)

    def replay(i, x, pre, meta, width, *, defer=False):
        return reusable.fill_(int(meta[2]))

    d._replay = replay
    with (
        patch("torch.cuda.device", return_value=nullcontext()),
        patch(
            "vllm.models.deepseek_v41.draft_1214.gguf_embedding",
            return_value=np.zeros((5, 32), dtype=np.float32),
        ),
    ):
        assert d.propose_many([[1, 13, 9, 5], [3, 9, 8, 5]]).tolist() == [
            [9] * 5,
            [8] * 5,
        ]

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM70 PP8 long-prefill dispatch tests."""

from types import SimpleNamespace as NS

import pytest
import torch

from vllm.models.deepseek_v41 import packed_1214 as pack


def metadata(shape, dtype, **kwargs):
    defaults = dict(
        shape=shape,
        dtype=dtype,
        is_cuda=True,
        device="cuda:0",
        storage_offset=lambda: 0,
        is_contiguous=lambda: True,
    )
    return NS(**(defaults | kwargs))


def valid():
    return [
        metadata((768, 2304), torch.float16),
        metadata((384, 5120, 990), torch.uint8),
        pack.Q.IQ3_S,
        metadata((768, 1), torch.int32),
    ]


def test_iq3s_down():
    assert pack._down_shape(*valid())


@pytest.mark.parametrize(
    "index,attr,value",
    [
        (0, "shape", (6, 2304)),
        (0, "shape", (768, 2048)),
        (0, "dtype", torch.bfloat16),
        (0, "is_cuda", False),
        (0, "storage_offset", lambda: 16),
        (0, "is_contiguous", lambda: False),
        (1, "shape", (384, 5120, 989)),
        (1, "device", "cuda:1"),
        (1, "storage_offset", lambda: 1),
        (1, "is_contiguous", lambda: False),
        (1, "dtype", torch.float16),
        (3, "device", "cuda:2"),
        (3, "shape", (128, 6)),
        (3, "dtype", torch.int64),
        (3, "is_contiguous", lambda: False),
    ],
)
def test_invalid_layout(index, attr, value):
    v = valid()
    setattr(v[index], attr, value)
    assert not pack._down_shape(*v)


@pytest.mark.parametrize("kind", [pack.Q.IQ3_XXS, pack.Q.Q8_0, pack.Q.MXFP4])
def test_fallback(monkeypatch, kind):
    x, w, _, ids = valid()
    monkeypatch.setattr(pack, "routed", lambda x, w, q, i: (q, i))
    assert pack._project_down(None, x, w, kind, ids) == (kind, ids)

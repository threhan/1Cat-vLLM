# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest
import torch

from vllm.models.deepseek_v41.packed_1214 import (
    Q,
    _load_attention,
    _project_groups,
    _tile_shape,
    routed,
)
from vllm.models.deepseek_v41.pipeline_1214 import (
    WINDOW,
    _assemble_keys,
    _stream_ranges,
)


@pytest.mark.parametrize("tail", [1, 3, 6])
def test_stream_ranges(tail):
    def spans(sizes, split=True):
        return _stream_ranges([(0, 0, False, {"pos": range(n)}) for n in sizes], split)

    assert spans([128, 128, tail], False) == {}
    assert spans([128, 128, tail]) == {0: 2}
    assert spans([128, tail, 128]) == {}
    assert spans([tail, 128, 128, tail, 128, 128, 128, tail]) == {1: 3, 4: 7}
    assert spans([128, 128, 96]) == {0: 3}
    assert spans([tail]) == {}


def test_window_refresh_and_selection_change():
    slots = torch.tensor([0, 0, 0])
    mask = torch.arange(WINDOW).expand(3, -1) > 1
    sel = torch.tensor([[0, -1], [1, 0], [2, 1]], dtype=torch.int32)
    bank = torch.arange(3 * 640).view(1, 3, 640).half()
    window = torch.ones(3, WINDOW, 512, dtype=torch.half)
    cache = []
    out, valid = _assemble_keys(window, mask, bank, slots, sel, cache)
    old = out.clone()
    newer = window + 3
    new, live = _assemble_keys(newer, mask, bank, slots, sel, cache)
    assert out is new and live is valid
    assert torch.equal(old[:, WINDOW:], new[:, WINDOW:])
    assert torch.equal(new[:, :WINDOW], newer)
    assert not live[0, -1]
    for current, ids in ((bank, sel.flip(1)), (bank + 1, sel), (bank, sel)):
        ref = _assemble_keys(newer, mask, current, slots, ids, None)
        got = _assemble_keys(newer, mask, current, slots, ids, cache)
        assert all(torch.equal(a, b) for a, b in zip(ref, got))


@pytest.mark.parametrize("q,width", [(Q.Q6_K, 3360), (Q.Q8_0, 4352)])
def test_dispatch(q, width):
    def tensor(shape, kind):
        return SimpleNamespace(
            shape=shape,
            dtype=kind,
            is_cuda=True,
            device="cuda:0",
            is_contiguous=lambda: True,
        )

    x = tensor((1024, 4096), torch.half)
    w = tensor((8192, width), torch.uint8)
    assert _tile_shape(x, w, q)
    small = tensor((64, 4096), torch.half)
    assert _tile_shape(small, w, q, decode8=True)
    assert not _tile_shape(small, w, q)
    assert not _tile_shape(x, w, q, decode8=True)
    for attr, value in (
        ("shape", (128, 4096)),
        ("dtype", torch.float32),
        ("device", "cuda:1"),
        ("is_cuda", False),
        ("is_contiguous", lambda: False),
    ):
        bad = SimpleNamespace(**{**vars(x), attr: value})
        assert not _tile_shape(bad, w, q)
    assert not _tile_shape(x, tensor((8192, width - 1), torch.uint8), q)
    assert not _tile_shape(x, w, Q.Q4_K)


@pytest.mark.parametrize("q,size", [(Q.Q6_K, 210), (Q.Q8_0, 34)])
@pytest.mark.parametrize("decode8", [False, True])
def test_cuda_projection(q, size, decode8):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
        pytest.skip("requires SM70")
    try:
        call = _load_attention(decode8=decode8)
    except RuntimeError as exc:
        pytest.skip(str(exc))
    gen = torch.Generator(device="cuda").manual_seed(41)
    w = torch.randint(
        0,
        256,
        (8192, 4096 // (256 if q == Q.Q6_K else 32), size),
        generator=gen,
        device="cuda",
        dtype=torch.uint8,
    )
    # Overwrite scale halves with a finite d = 2**-10.
    lo = 0 if q == Q.Q8_0 else size - 2
    w[:, :, lo] = 0
    w[:, :, lo + 1] = 20
    w = w.flatten(1)
    count = 8 if decode8 else 128
    ids = torch.arange(8, dtype=torch.int32, device="cuda").repeat(count).view(-1, 1)
    for i in range(3):
        x = torch.randn(
            (count * 8, 4096), device="cuda", dtype=torch.half, generator=gen
        )
        if i == 1:
            x.zero_()
        if i == 2:
            x[::8].mul_(0.25)
        y = routed(x, w.view(8, 1024, -1), q, ids)
        actual = _project_groups(call, x, w, q)
        assert torch.isfinite(actual).all()
        assert torch.equal(actual, y)

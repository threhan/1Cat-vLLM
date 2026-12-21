# SPDX-License-Identifier: Apache-2.0
"""Rebalance contracts independent of model weights and visible GPUs."""

from types import SimpleNamespace as NS

import pytest
import torch

from vllm.models.deepseek_v41 import placement_1214 as mod

ORIG = tuple(torch.device("cuda", i) for i in [0, 1, 5, 2, 3, 6, 4])


def fake():
    b, d, m = mod.layout_spec(0, ORIG)
    p = NS(
        bounds=b,
        devices=d,
        by_layer=m,
        layers={i: {"w": (torch.tensor(i), 0)} for i in m},
    )
    return NS(placement=p, runtime=None)


@pytest.mark.parametrize("code", [0, 1, 2])
def test_boundaries(code):
    bounds, dev, map_ = mod.layout_spec(code, ORIG)
    assert sorted(map_) == list(range(9, 40))
    assert bounds[:3] == (9, 15, 20)
    assert bounds[-3:] == (31, 36, 40)
    assert dev[-1] == ORIG[-1]
    assert set(dev) == set(ORIG)
    assert map_[14] == ORIG[0]
    if code == 1:
        assert [v.index for v in dev] == [0, 1, 2, 3, 5, 6, 4]
        assert [map_[i].index for i in range(20, 31)] == [2] * 3 + [3] * 3 + [5] * 5


@pytest.mark.parametrize("code", [-1, 3, 105])
def test_invalid(code):
    with pytest.raises(ValueError):
        mod.layout_spec(code, ORIG)


def test_wrong_devices():
    with pytest.raises(ValueError):
        mod.layout_spec(1, ORIG[:5])
    with pytest.raises(ValueError):
        mod.layout_spec(1, ORIG[:6] + ORIG[:1])


def test_padding():
    storage = torch.arange(126, dtype=torch.uint8)
    x = storage[:16].view(4, 4)
    y = mod._move({"a": (x, 3)}, "cpu")["a"][0]
    assert torch.equal(x, y)
    assert torch.equal(storage, mod._flat(y))
    for v in [x[1:], x.T]:
        with pytest.raises(ValueError):
            mod._flat(v)


def test_guard():
    x = fake()
    x.runtime = True
    with pytest.raises(RuntimeError):
        mod.rebalance(x, 1)
    x.runtime = None
    x.placement.by_layer.pop(30)
    with pytest.raises(ValueError):
        mod.rebalance(x, 1)


def test_roundtrip(monkeypatch):
    calls = []

    def swap(p, changed, owners):
        calls.append(set(changed))

    monkeypatch.setattr(mod, "_replace", swap)
    x = fake()
    for code in [0, 1, 1, 0, 2, 0]:
        mod.rebalance(x, code)
        p = x.placement
        assert (p.bounds, p.devices, p.by_layer) == mod.layout_spec(code, ORIG)
        assert getattr(p, "_original_devices", ORIG) == ORIG
    assert len(calls) == 4
    assert calls[0] == calls[1] == set(range(20, 31))
    assert calls[2] == calls[3] == set(range(20, 25)) | set(range(31, 36))


def test_atomic(monkeypatch):
    x = fake()
    monkeypatch.setattr(mod, "_cpu_headroom", lambda: 0)
    with pytest.raises(MemoryError):
        mod.rebalance(x, 1)
    monkeypatch.setattr(mod, "_cpu_headroom", lambda: 100 << 30)
    monkeypatch.setattr(mod, "_release", lambda ds: None)
    p = x.placement

    def maybe_fail(layers, saved, owners):
        if owners != p.by_layer:
            layers[20] = {"w": (torch.tensor(-1), 0)}
            raise RuntimeError("copy rejected")
        layers.update(saved)

    monkeypatch.setattr(mod, "_refill", maybe_fail)
    with pytest.raises(RuntimeError, match="placement restored"):
        mod.rebalance(x, 1)
    assert p.devices == ORIG
    assert all(int(p.layers[i]["w"][0]) == i for i in p.by_layer)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_real_copy_padding():
    x = torch.arange(110 * 256, dtype=torch.int32).to(torch.uint8).cuda()
    w = {"k": (x[:-110].view(255, 110), 21)}
    cpu = mod._move(w, "cpu")
    assert cpu["k"][0].device.type == "cpu"
    gpu = mod._move(cpu, x.device)
    assert torch.equal(mod._flat(gpu["k"][0]), x)
    assert gpu["k"][0].shape == w["k"][0].shape

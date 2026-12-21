# SPDX-License-Identifier: Apache-2.0
"""Reposition whole PP8 stages between requests, before allocating KV or graphs."""

import logging
import time

import torch

log = logging.getLogger(__name__)
# Only the seven local ranks move. Keep the remote seam at 9 and the head at 36.
# Values in order are rank indices into the original physical device list.
_LAYOUTS = {
    0: ((9, 15, 20, 25, 28, 31, 36, 40), (0, 1, 2, 3, 4, 5, 6)),
    1: ((9, 15, 20, 23, 26, 31, 36, 40), (0, 1, 3, 4, 2, 5, 6)),
    2: ((9, 15, 20, 25, 28, 31, 36, 40), (0, 1, 5, 3, 4, 2, 6)),
}


def layout_spec(layout, original):
    if layout not in _LAYOUTS or len(original) != 7 or len(set(original)) != 7:
        raise ValueError("Unsupported PP8 local layout")
    bounds, order = _LAYOUTS[layout]
    devices = tuple(original[k] for k in order)
    owners = {
        i: d
        for d, a, b in zip(devices, bounds[:-1], bounds[1:], strict=True)
        for i in range(a, b)
    }
    return bounds, devices, owners


def _flat(t):
    # Preserve upload()'s hidden tail padding. .to() on the visible view drops it.
    size = t.untyped_storage().nbytes()
    if not t.is_contiguous() or t.storage_offset() or size % t.element_size():
        raise ValueError("Expected contiguous packed stage weights at storage origin")
    return t.as_strided((size // t.element_size(),), (1,), 0)


def _move(weights, device):
    result = {}
    for key, (tensor, kind) in weights.items():
        flat = _flat(tensor).to(device)
        result[key] = (flat[: tensor.numel()].view(tensor.shape), kind)
    return result


def _cpu_headroom():
    from pathlib import Path

    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("Unknown available host memory")


def _release(devices):
    for d in devices:
        with torch.cuda.device(d):
            torch.cuda.synchronize(d)
            torch.cuda.empty_cache()


def _refill(layers, saved, owners):
    for i, tensors in saved.items():
        layers[i] = _move(tensors, owners[i])


def _replace(p, changed, owners):
    # A failed copy leaves the old tensors intact until *all* CPU copies exist.
    # GPU-side exceptions must unwind before allocating the fallback (their
    # traceback can still hold several GiB). No new requests are accepted here.
    affected = {owners[i] for i in changed} | {p.by_layer[i] for i in changed}
    need = sum(_flat(t).nbytes for i in changed for t, _ in p.layers[i].values())
    if _cpu_headroom() < need + (12 << 30):
        raise MemoryError("Insufficient host staging space for PP8 rebalance")
    start = time.monotonic()
    saved = {i: _move(p.layers[i], "cpu") for i in changed}
    for i in changed:
        p.layers[i] = {}
    _release(affected)
    try:
        _refill(p.layers, saved, owners)
        _release(affected)
    except Exception as exc:
        reason = str(exc)
    else:
        log.info("PP8 moved %d MiB in %.2fs", need >> 20, time.monotonic() - start)
        return
    for i in changed:
        p.layers[i] = {}
    _release(affected)
    _refill(p.layers, saved, p.by_layer)
    _release(affected)
    raise RuntimeError("PP8 placement restored after transfer error: " + reason)


def rebalance(engine, layout):
    """Called only by the resident reload after discarding the previous runtime."""
    p = engine.placement
    if layout == 0 and not hasattr(p, "_original_devices"):
        return
    if engine.runtime is not None:
        raise RuntimeError("Release the previous PP8 runtime before rebalancing")
    original = getattr(p, "_original_devices", p.devices)
    old = getattr(p, "_active_layout", 0)
    if layout_spec(old, original) != (p.bounds, p.devices, p.by_layer):
        raise ValueError("Unexpected current PP8 placement")
    bounds, devices, owners = layout_spec(layout, original)
    if set(p.layers) != set(owners):
        raise ValueError("Incomplete PP8 placement")
    changed = [i for i, d in owners.items() if p.by_layer[i] != d]
    if changed:
        _replace(p, changed, owners)
    p._original_devices = original
    p._active_layout = layout
    p.bounds, p.devices, p.by_layer = bounds, devices, owners
    print(
        "PP8_LAYOUT",
        layout,
        "ranks",
        [d.index for d in devices],
        "bounds",
        bounds,
        "draft",
        [original[i].index for i in (3, 4, -1)],
        flush=True,
    )

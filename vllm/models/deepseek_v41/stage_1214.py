# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Resident stage weights and framed tensor transport for 1214 PP.

The first stage is reached using the caller's authenticated stdin/stdout
transport. No network listener, checkpoint code execution or pickled objects.
"""

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .packed_1214 import Q, upload

# Stages always have a single owner for each transformer block. When a group
# crosses a boundary only its new compact rows and index decisions move.
BOUNDS = (0, 9, 15, 20, 25, 28, 31, 36, 40)
KV_SOURCES = (2, 8, 14, 20)
INDEX_SOURCES = (*KV_SOURCES, 24, 28, 32, 36)


def read_exact(stream, size):
    pieces = bytearray(size)
    view = memoryview(pieces)
    while view:
        count = stream.readinto(view)
        if not count:
            raise EOFError("Closed pipeline transport")
        view = view[count:]
    return pieces


def send(stream, arrays):
    host = {}
    for key, t in arrays.items():
        if t is None:
            continue
        if isinstance(t, torch.Tensor):
            t = t.detach().cpu().numpy()
        host[key] = np.ascontiguousarray(t)
    frame = {k: [str(t.dtype), list(t.shape)] for k, t in host.items()}
    stream.write(json.dumps(frame, separators=(",", ":")).encode() + b"\n")
    for t in host.values():
        stream.write(memoryview(t).cast("B"))
    stream.flush()


def receive(stream):
    header = stream.readline(8193)
    if not header:
        raise EOFError("Pipeline disconnected")
    if not header.endswith(b"\n") or len(header) > 8192:
        raise ValueError("Invalid pipeline header")
    frame = json.loads(header)
    result = {}
    remaining = 256 << 20
    for k, (dtype, shape) in frame.items():
        if (
            dtype not in ("uint8", "int32", "int64", "float16", "float32", "bool")
            or len(shape) > 5
            or any(type(n) is not int or n < 1 or n > 2**23 for n in shape)
        ):
            raise ValueError("Invalid tensor descriptor")
        size = math.prod(shape) * np.dtype(dtype).itemsize
        remaining -= size
        if remaining < 0:
            raise ValueError("Oversized pipeline payload")
        result[k] = torch.frombuffer(
            read_exact(stream, size), dtype=getattr(torch, dtype)
        ).view(shape)
    return result


def remote_weights(manifest, cache):
    """Use previously transferred packed tensors, validating their exact bytes."""
    manifest = Path(manifest)
    for key, item in json.loads(manifest.read_text()).items():
        name = item["file"]
        if name is not None and (
            len(name) != 16 or any(c not in "0123456789abcdef" for c in name)
        ):
            raise ValueError("Invalid cache key")
        path = Path(cache) / name if name else manifest.with_name("small-weights.bin")
        dtype = np.dtype(item["dtype"])
        if dtype not in (np.uint8, np.float32, np.float16, np.uint16):
            raise ValueError("Bad stored weight type")
        array = np.memmap(
            path,
            mode="r",
            offset=item["offset"],
            dtype=dtype,
            shape=tuple(item["shape"]),
        )
        if hashlib.sha256(array).hexdigest() != item["sha"]:
            raise ValueError(f"Corrupt stage tensor {key}")
        yield key, array, Q(item["q"])


class Placement:
    def __init__(self, bounds, devices):
        self.bounds = tuple(bounds)
        self.devices = tuple(torch.device(d) for d in devices)
        if len(self.bounds) != len(self.devices) + 1 or any(
            a >= b for a, b in zip(bounds, bounds[1:])
        ):
            raise ValueError(
                "Each pipeline stage requires a non-empty consecutive range"
            )
        self.layers = {i: {} for i in range(self.bounds[0], self.bounds[-1])}
        self.output = {}
        self.by_layer = {
            i: d
            for d, left, r in zip(self.devices, bounds, bounds[1:])
            for i in range(left, r)
        }

    def load(self, items):
        start = time.monotonic()
        previous = -1
        for name, array, kind in items:
            if name.startswith("blk."):
                _, i, key = name.split(".", 2)
                layer = int(i)
                if layer not in self.layers:
                    continue
                group = self.layers[layer]
                d = self.by_layer[layer]
            elif (
                name in ("output.weight", "output_norm.weight")
                and self.bounds[-1] == 40
            ):
                group = self.output
                key = name
                layer = 40
                d = self.devices[-1]
            else:
                continue
            if layer != previous:
                elapsed = time.monotonic() - start
                print(f"Loading layer {layer} on {d} after {elapsed:.1f}s", flush=True)
                previous = layer
            if key in group:
                raise ValueError("Duplicate tensor " + name)
            with torch.cuda.device(d):
                group[key] = (upload(array, kind, d), kind)
        for d in self.devices:
            torch.cuda.synchronize(d)
            print(
                d,
                "allocated MiB",
                torch.cuda.memory_allocated(d) // 2**20,
                "free MiB",
                torch.cuda.mem_get_info(d)[0] // 2**20,
                flush=True,
            )
        if any("ffn_down_exps.weight" not in layer for layer in self.layers.values()):
            raise ValueError("Incomplete expert banks")

    def load_checkpoint(self, adapter):
        self.load(
            (t.name, t.data, t.tensor_type)
            for r in adapter.readers
            for t in sorted(r.tensors, key=lambda t: t.data_offset)
        )

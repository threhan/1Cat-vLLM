# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native V4.1 1214 forward. One contiguous query or independent decode rows.

Keep a private raw window per layer, one packed 512+128 cache per source
and device, and move only the newly computed rows between stages. Index
choices and candidate blocks follow the same source until recomputed.
"""

import time

import numpy as np
import torch

from vllm.model_executor.kernels.mhc.deepseek_v41 import (
    collapse_hc,
    expand_hc,
    hc_mixes,
)
from vllm.model_executor.layers.deepseek_v41_engram import apply_engram_gate
from vllm.triton_utils import tl, triton

from .packed_1214 import (
    PackedLayer,
    _load_attention,
    _load_down,
    _project_groups,
    _tile_shape,
    dense,
    ops,
    routed,
)
from .quant_rope import apply_rope, rope_table
from .stage_1214 import INDEX_SOURCES, KV_SOURCES, receive, send

REUSE_KEYS = 1
SPLIT_TAILS = 4
ATTENTION_TILE = 8
EXPERT_DOWN = 64
EXPERT_DOWN_XXS = 128
WIDE_INDEX = 1024
SHORT_GRAPHS = 2048
WINDOW = 128
CHUNK = 256
OVERLAP = 4096
RING = WINDOW + OVERLAP + CHUNK


@triton.jit(do_not_specialize=["width"])
def _index_reduce_kernel(scores, weights, out, width, BLOCK: tl.constexpr):
    # 32 indexer heads, independent keys in adjacent lanes.
    row = tl.program_id(1)
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    head = tl.arange(0, 32)
    offset = row * 32 + head
    v = tl.load(
        scores + offset[:, None] * width + col[None, :],
        mask=col[None, :] < width,
        other=0.0,
    ).to(tl.float32)
    w = tl.load(weights + offset).to(tl.float32)
    acc = tl.sum(tl.maximum(v, 0.0) * w[:, None], axis=0)
    tl.store(out + row * width + col, acc, mask=col < width)


def index_reduce(scores, weights, fused=True):
    """Avoid three expanded FP32 intermediates when scoring long histories."""
    rows, heads, width = scores.shape
    if (
        not fused
        or width < 4096
        or heads != 32
        or not scores.is_cuda
        or not scores.is_contiguous()
        or not weights.is_contiguous()
    ):
        return (scores.float().relu() * weights[:, :, None]).sum(1)
    out = torch.empty((rows, width), device=scores.device, dtype=torch.float32)
    block = 64
    _index_reduce_kernel[(triton.cdiv(width, block), rows)](
        scores, weights, out, width, BLOCK=block, num_warps=4, enable_fp_fusion=False
    )
    return out


def ratio(i):
    return 0 if i < 2 or i >= 40 else 2 if i < 20 else 1


def norm(x, w):
    f = x.float()
    return (f * torch.rsqrt(f.square().mean(-1, keepdim=True) + 1e-20) * w).half()


def unpack(data, q, width):
    return ops.ggml_dequantize_upstream(
        data.reshape(-1, data.shape[-1]),
        q,
        data.numel() // data.shape[-1],
        width,
        torch.float16,
    )


def transfer(state, d):
    return {k: v.to(d) for k, v in state.items()}


def _assemble_keys(window, valid, bank, slots, selection, cache):
    # Only stable within this stage's contiguous, single-slot forward.
    # A new selector or KV source invalidates the immutable compact tail.
    # The local window is layer-specific and must be refreshed each time.
    if cache and cache[0] is bank and cache[1] is selection:
        keys, mask = cache[2:]
        keys[:, :WINDOW].copy_(window)
        return keys, mask
    sel = selection.long()
    compact = bank[slots[:, None], sel.clamp_min(0), :512]
    keys = torch.cat((window, compact), 1)
    mask = torch.cat((valid, sel >= 0), 1)
    if cache is not None:
        cache[:] = bank, selection, keys, mask
    return keys, mask


def _short_prompt(n, stop):
    return 9 <= n <= 48 and n == stop


def _stream_ranges(jobs, split):
    """Mark contiguous streamable ranges. Tiny tails keep WSL decode graphs."""
    start = 0
    spans = {}
    for index, (_, _, _, block) in enumerate(jobs):
        if len(block["pos"]) not in (1, 3, 6):
            continue
        if not split:
            return {}
        if index - start >= 2:
            spans[start] = index
        start = index + 1
    if len(jobs) - start >= 2:
        spans[start] = len(jobs)
    return spans


class StageTrace:
    """Bounded counters, copied out on a diagnostic command between forwards."""

    def __init__(self):
        self.events = []
        self.rows = {}
        self.dropped = 0

    def add(self, key, start):
        x = self.rows.setdefault(key, [0, 0.0, 0.0])
        x[0] += 1
        x[1] += (time.perf_counter() - start) * 1e3

    def start(self):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return time.perf_counter(), event

    def end(self, key, pair):
        start, left = pair
        self.add(key, start)
        if len(self.events) < 8192:
            right = torch.cuda.Event(enable_timing=True)
            right.record()
            self.events.append((key, left, right))
        else:
            self.dropped += 1

    def take(self):
        for key, left, right in self.events:
            right.synchronize()
            self.rows[key][2] += left.elapsed_time(right)
        if self.dropped:
            self.rows["dropped"] = [self.dropped, 0.0, 0.0]
        result = {
            k: np.array([v[0], round(v[1] * 1000), round(v[2] * 1000)], dtype=np.int64)
            for k, v in self.rows.items()
        }
        self.__init__()
        return result


def _pin_worker(mode, node):
    # Affects only a short-lived prefill worker, never the API or resident.
    if not mode:
        return
    import os
    from pathlib import Path

    cpus = set()
    if mode in (2, 3):
        node = mode - 2
    s = Path(f"/sys/devices/system/node/node{node}/cpulist")
    if s.exists():
        for interval in s.read_text().strip().split(","):
            bounds = list(map(int, interval.split("-")))
            cpus.update(range(bounds[0], bounds[-1] + 1))
        allowed = cpus & os.sched_getaffinity(0)
        if allowed:
            os.sched_setaffinity(0, allowed)


def graph_width(stop, context, fine):
    edges = (
        (
            128,
            512,
            2048,
            8192,
            16384,
            32768,
            49152,
            65536,
            81920,
            98304,
            131072,
            163840,
            196608,
            215040,
            262144,
            524288,
            1048576,
        )
        if fine
        else (128, 512, 2048, 8192, 32768, 131072, 262144, 1048576)
    )
    return min(context, next(t for t in edges if stop <= t))


class Stage:
    def __init__(self, placement, start, end, d, slots, context):
        self.start, self.end = start, end
        self.graphs = {}
        self.prompt_graphs = {}
        self.prefill = 0
        self.attention_tile = None
        self.down_tile = None
        self.decode_tile = None
        self.capture_stream = torch.cuda.Stream(device=d)
        self.d = d
        self.layers = {i: PackedLayer(placement.layers[i]) for i in range(start, end)}
        self.slots = slots
        self.context = context
        self.tables = [rope_table(16384, compressed=c, device=d) for c in (False, True)]
        self.rings = {
            i: torch.zeros(slots, RING, 512, device=d, dtype=torch.float16)
            for i in self.layers
        }
        self.latents = {}
        self.carry = {}
        self.ones = torch.ones((4, 5120), device=d, dtype=torch.float32)
        self.groups = torch.arange(8, device=d, dtype=torch.int32)
        self.win_offset = torch.arange(-WINDOW + 1, 1, device=d)
        for i in self.layers:
            if not ratio(i):
                continue
            src = max(j for j in KV_SOURCES if j <= i)
            if src not in self.latents:
                self.latents[src] = torch.zeros(
                    (slots, context // ratio(i) + CHUNK + 8, 640),
                    device=d,
                    dtype=torch.float16,
                )
            if src == i and ratio(i) == 2:
                self.carry[i] = torch.zeros(
                    slots, RING, 1024, dtype=torch.float32, device=d
                )

    def compress(self, i, layer, x, slots, pos, table):
        values = layer.linear("attn_compressor_kv", x)
        if ratio(i) == 2:
            gate = layer.linear("attn_compressor_gate", x)
            bank = self.carry[i]
            bank[slots, pos % RING] = torch.cat((values, gate), -1)
            previous, prev_gate = bank[slots, (pos - 1) % RING].chunk(2, dim=1)
            values = torch.lerp(previous, values, torch.sigmoid(gate - prev_gate))
        z = norm(values, layer.w("attn_compressor_norm.weight"))
        ik = norm(layer.linear("indexer.attn_k", z), layer.w("indexer.k_norm.weight"))
        first = (pos - ratio(i) + 1).clamp_min(0)
        return torch.cat(
            (apply_rope(z, first, table), apply_rope(ik, first, table)), -1
        )

    def update(self, src, rows, slots, pos):
        # Incomplete pairs are never visible. Distinct scratch addresses avoid a
        # write/write race when a chunk contains both members of the same pair.
        cache = self.latents[src]
        r = ratio(src)
        address = pos // r
        if r == 2:
            scratch = self.context // r + torch.arange(len(pos), device=pos.device)
            address = torch.where(pos % 2 == 1, address, scratch)
        cache[slots, address] = rows

    def select(self, i, layer, x, qr, state, bank, length, multi):
        slots, pos = state["slots"], state["pos"]
        r = ratio(i)
        n = len(pos)
        end = (pos + 1) // r
        # Keep the same GEMM/softmax row widths in eager, verify and replay.
        # Padded columns never participate in the softmax.
        cols = 512
        if length <= 512:
            selected = torch.arange(cols, device=self.d)[None, :].expand(n, cols)
        else:
            q = apply_rope(
                layer.linear("indexer.attn_q_b", qr).half().view(n, 32, 128),
                pos,
                self.tables[1],
            )
            scale = layer.linear("indexer.proj", x) / 64
            # Tile queries to bound scratch even at 1M context. At long lengths
            # only the candidate source scores the complete ratio-one history.
            subset = i > 20 and "candidates" in state
            pieces = []
            blocks = []
            # Keep the gathered-candidate and short-query scratch limits.
            bits = (
                20
                if (self.prefill & WIDE_INDEX)
                and not multi
                and not subset
                and n >= 32
                and length > 32768
                and i == 20
                else 19
            )
            tile = max(1, (1 << bits) // min(length, 16384 if subset else length))
            if not subset:
                ids = torch.arange(length, device=self.d)[None, :]
                if not multi:
                    # All rows refer to one slot, including across query tiles.
                    shared = bank[slots[:1], :length, 512:].squeeze(0)
            for lo in range(0, n, tile):
                hi = min(n, lo + tile)
                sl = slice(lo, hi)
                if subset:
                    ids = (
                        state["candidates"][sl, :, None] * 8 + self.groups.long()
                    ).flatten(1)
                    keys = bank[slots[sl, None], ids, 512:]
                    score = torch.bmm(q[sl], keys.transpose(1, 2))
                elif multi:
                    keys = bank[slots[sl], :length, 512:]
                    score = torch.bmm(q[sl], keys.transpose(1, 2))
                else:
                    score = (q[sl].reshape(-1, 128) @ shared.T).view(hi - lo, 32, -1)
                score = index_reduce(score, scale[sl], getattr(self, "fused", False))
                score.masked_fill_(ids >= end[sl, None], -torch.inf)
                if i == 20 and length > 16384:
                    block = torch.nn.functional.pad(
                        score, (0, (-length) % 8), value=-torch.inf
                    )
                    block = block.view(hi - lo, -1, 8).amax(-1)
                    block.scatter_(1, (end[sl, None] - 1).clamp_min(0) // 8, torch.inf)
                    blocks.append(block.topk(2048, dim=1, sorted=False).indices)
                top = score.topk(512, dim=1, sorted=False).indices
                pieces.append(ids.gather(1, top) if subset else top)
            selected = torch.cat(pieces)
            if blocks:
                state["candidates"] = torch.cat(blocks)
        return torch.where(selected < end[:, None], selected, -1).int()

    def attention(self, i, layer, x, state, stop, multi, cache=None):
        slots, pos = state["slots"], state["pos"]
        n = len(pos)
        r = ratio(i)
        table = self.tables[int(r != 0)]
        qr = norm(layer.linear("attn_q_a", x), layer.w("attn_q_a_norm.weight"))
        query = apply_rope(layer.linear("attn_q_b", qr).view(n, 64, 512), pos, table)
        kv = norm(layer.linear("attn_kv", x), layer.w("attn_kv_a_norm.weight"))
        ring = self.rings[i]
        ring[slots, pos % RING] = apply_rope(kv, pos, table)
        win = pos[:, None] + self.win_offset
        keys = ring[slots[:, None], win % RING]
        valid = win >= 0
        if r:
            src = max(j for j in KV_SOURCES if j <= i)
            bank = self.latents[src]
            if src == i:
                state["rows"] = self.compress(i, layer, x, slots, pos, table)
            if i == src or i == self.start:
                self.update(src, state["rows"], slots, pos)
            if i in INDEX_SOURCES:
                state["sel"] = self.select(
                    i, layer, x, qr, state, bank, max(1, stop // r), multi
                )
            keys, valid = _assemble_keys(keys, valid, bank, slots, state["sel"], cache)
        scores = torch.bmm(query, keys.transpose(1, 2)).float() * (512**-0.5)
        scores.masked_fill_(~valid[:, None, :], -torch.inf)
        sinks = layer.w("attn_sinks.weight").view(1, 64, 1).expand(n, 64, 1)
        weights = torch.cat((scores, sinks), -1).softmax(-1)[:, :, :-1]
        merged = torch.bmm(weights.half(), keys)
        out = apply_rope(merged, pos, table, inverse=True).view(n * 8, 4096)
        oa, q = layer.weights["attn_output_a.weight"]
        if self.attention_tile is not None and _tile_shape(out, oa, q):
            projected = _project_groups(self.attention_tile, out, oa, q)
        elif (
            multi
            and self.decode_tile is not None
            and _tile_shape(out, oa, q, decode8=True)
        ):
            projected = _project_groups(self.decode_tile, out, oa, q)
        else:
            projected = routed(
                out, oa.view(8, 1024, -1), q, self.groups.repeat(n).view(-1, 1)
            )
        return layer.linear("attn_output_b", projected.view(n, 8192))

    def decode(self, state, stop, multi):
        """Key graphs by shape, never by actual position or slot identity."""
        n = len(state["pos"])
        short = (
            bool(self.prefill & SHORT_GRAPHS) and not multi and _short_prompt(n, stop)
        )
        if "image" in state or (
            not short
            and ((not multi and n not in (1, 3, 6)) or n not in (1, 2, 3, 4, 6, 8))
        ):
            return self.run(state, stop, multi)
        state = transfer(state, self.d)
        width = graph_width(stop, self.context, getattr(self, "fine", False))
        key = (n, width, multi)
        graphs = self.prompt_graphs if short else self.graphs
        if key not in graphs:
            if short and len(graphs) >= 3:
                return self.run(state, stop, multi)
            if len(graphs) >= 6:
                graphs.pop(next(iter(graphs)))
            capture = self.capture_stream
            current = torch.cuda.current_stream(self.d)
            capture.wait_stream(current)
            with torch.cuda.stream(capture):
                inputs = {k: t.clone() for k, t in state.items()}
                self.run(inputs, width, multi)
                self.run(inputs, width, multi)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(
                    graph, stream=capture, capture_error_mode="thread_local"
                ):
                    outputs = self.run(inputs, width, multi)
            current.wait_stream(capture)
            graphs[key] = (graph, inputs, outputs)
        graph, inputs, outputs = graphs[key]
        for k, t in inputs.items():
            t.copy_(state[k])
        trace = getattr(self, "verify_trace", None)
        if trace:
            pair = trace.start()
        graph.replay()
        if trace:
            trace.end(self.trace_phase + "_graph_" + str(self.start), pair)
        return outputs

    def run(self, state, stop, multi):
        state = transfer(state, self.d)
        n = len(state["pos"])
        if self.start == 0:
            x = state.pop("emb").float()[:, None, :].expand(-1, 4, -1).contiguous()
            pre = x.new_zeros(n, 4)
            pre[:, 0] = 1
        else:
            x = state.pop("x")
            pre = state.pop("pre")
        image = state.get("image")
        cache = (
            []
            if self.prefill & REUSE_KEYS and n >= 32 and not multi and image is None
            else None
        )
        for i, layer in self.layers.items():
            if self.use_draft and i in (37, 38, 39):
                state[f"aux{i}"] = (x.mean(1) * (2.0**-6)).half()
            if i in (1, 14):
                rows = unpack(state.pop("eg" + str(i)), 13, 256).view(n, 6144)
                kv = layer.linear("engram_kv", rows)
                x = apply_engram_gate(
                    x,
                    kv,
                    layer.w("engram_gate.weight"),
                    self.ones,
                    None if image is None else ~image,
                )
            for branch in ("attn", "ffn"):
                fn, scale, base = (
                    layer.w(f"hc_{branch}_{p}.weight") for p in ("fn", "scale", "base")
                )
                next_pre, post, comb = hc_mixes(x, fn, scale, base)
                h = collapse_hc(x, pre, layer.w(branch + "_norm.weight"))
                if branch == "attn":
                    y = self.attention(i, layer, h, state, stop, multi, cache)
                else:
                    if (
                        self.down_tile is not None
                        and n == 128
                        and not multi
                        and image is None
                        and (self.down_tile[1] or stop > 32768)
                    ):
                        y = layer.moe(h, image, down_tile=self.down_tile)
                    else:
                        y = layer.moe(h, image)
                x = expand_hc(y, x, post, comb)
                pre = next_pre
            if i in (7, 13, 19, 39):
                state.pop("rows", None)
                state.pop("sel", None)
                if i == 39:
                    state.pop("candidates", None)
        return dict(**state, x=x, pre=pre)


class Pipeline:
    def __init__(
        self,
        engine,
        slots,
        context,
        graphs=1,
        draft=0,
        fused=0,
        trace=0,
        buckets=0,
        dgraph=0,
        duplex=0,
        locality=0,
        prefill=0,
        decode8=0,
        layout=0,
    ):
        self.trace = StageTrace() if trace else None
        if prefill & ~(
            REUSE_KEYS
            | SPLIT_TAILS
            | ATTENTION_TILE
            | EXPERT_DOWN
            | EXPERT_DOWN_XXS
            | WIDE_INDEX
            | SHORT_GRAPHS
        ):
            raise ValueError("Unsupported PP8 prefill mode")
        self.prefill = prefill
        self.duplex = bool(duplex)
        self.stream = int(duplex) == 2
        self.delayed = None
        self.pool = None
        self.locality = int(locality)
        self.pick = False
        self.graphs = bool(graphs)
        if not 1 <= slots <= 16 or not 1 <= context <= 1048576:
            raise ValueError("Invalid 1214 cache allocation")
        self.engine = engine
        self.slots = slots
        self.context = context
        p = engine.placement
        if engine.adapter is not None and (layout or hasattr(p, "_original_devices")):
            from .placement_1214 import rebalance

            rebalance(engine, layout)
        self.stages = []
        for d, left, r in zip(p.devices, p.bounds, p.bounds[1:]):
            with torch.cuda.device(d):
                self.stages.append(Stage(p, left, r, d, slots, context))
        self.depth = np.zeros(slots, dtype=np.int64)
        self.draft = None
        if draft and engine.adapter is not None:
            import importlib

            from . import draft_1214

            importlib.reload(draft_1214)
            self.draft = draft_1214.Draft(engine, slots, graphs=bool(dgraph))
        for s in self.stages:
            s.use_draft = self.draft is not None
            s.fused = bool(fused)
            s.fine = bool(buckets)
            s.prefill = prefill
            # Keep the historical IQ3_S long-context path independent of IQ3_XXS.
            if (
                prefill & EXPERT_DOWN
                and s.start == 20
                and torch.cuda.get_device_capability(s.d) == (7, 0)
            ):
                s.down_tile = _load_down()
            if (
                prefill & EXPERT_DOWN_XXS
                and layout == 2
                and s.start == 31
                and s.end == 36
                and s.d.index == 5
                and torch.cuda.get_device_capability(s.d) == (7, 0)
            ):
                s.down_tile = _load_down(xxs=True)
                print("PP8_XXS_DOWN ready", s.start, s.end, s.d, flush=True)
            if prefill & ATTENTION_TILE and torch.cuda.get_device_capability(s.d) == (
                7,
                0,
            ):
                s.attention_tile = _load_attention()
            if decode8 and torch.cuda.get_device_capability(s.d) == (7, 0):
                s.decode_tile = _load_attention(decode8=True)

    def validate(self, req):
        slots = req["slots"].numpy()
        pos = req["pos"].numpy()
        if (
            slots.shape != pos.shape
            or slots.ndim != 1
            or len(pos) < 1
            or len(pos) > CHUNK
            or min(slots) < 0
            or max(slots) >= self.slots
            or min(pos) < 0
            or max(pos) >= self.context
        ):
            raise ValueError("Invalid PP batch")
        multi = len(set(slots)) != 1
        if (multi and len(set(slots)) != len(slots)) or (
            not multi and np.any(np.diff(pos) != 1)
        ):
            raise ValueError("Use one contiguous query or independent decoder rows")
        if np.any(pos != 0):
            starts = np.arange(len(pos)) if multi else [0]
            for j in starts:
                s, t = int(slots[j]), int(pos[j])
                if t and not 0 <= self.depth[s] - t <= OVERLAP:
                    raise ValueError(
                        f"Out-of-order KV append {s} {t} after {self.depth[s]}"
                    )
        if multi:
            self.depth[slots] = pos + 1
        else:
            self.depth[slots[0]] = pos[-1] + 1
        return int(pos.max()) + 1, multi

    def encode_image(self, req):
        from .vision_1214 import projector

        d = self.stages[-1].d
        with torch.cuda.device(d):
            if self.engine.vision is None:
                import json
                import os
                import pathlib

                config = json.loads(pathlib.Path("../hf/config.json").read_text())
                self.engine.vision = projector(
                    pathlib.Path(os.environ.get("ONECAT_DSV41_WEIGHTS", "../weights"))
                    / "mmproj-F16.gguf",
                    config["vision_config"],
                    d,
                )
            h, w = req["vit_grid"].flatten().tolist()
            if not (
                h > 0
                and w > 0
                and h * w <= 16384
                and req["pixel_patches"].shape == (h * w, 588)
            ):
                raise ValueError("Invalid 1214 visual grid")
            return {"span": self.engine.vision.span(req["pixel_patches"].to(d), h, w)}

    @torch.inference_mode()
    def _remote(self, req, *, prepare=False):
        return self._receive(self._send(req, prepare=prepare))

    @torch.inference_mode()
    def _send(self, req, *, prepare=False):
        t = time.perf_counter()
        a = self.engine.adapter
        peer = self.engine.peer
        windows = req.pop("windows").numpy()
        values = windows[:, 0]
        emb = torch.from_numpy(gguf_embedding(a.tensors["token_embd.weight"], values))
        if "vision" in req:
            emb[req["image"]] = req.pop("vision").float()
        state = dict(**req, emb=emb, eg1=a.engram.packed_rows(1, windows))
        if self.trace:
            self.trace.add("host_prepare", t)
        t = time.perf_counter()
        # Complete fallible host lookups before sending grouped verification.
        if prepare:
            eg14 = a.engram.packed_rows(14, windows)
        send(peer.stdin, state)
        if self.trace:
            self.trace.add("tx", t)
        if prepare:
            return eg14, t
        mid = time.perf_counter()
        eg14 = a.engram.packed_rows(14, windows)
        if self.trace:
            self.trace.add("eg14", mid)
        return eg14, t

    @torch.inference_mode()
    def _receive(self, item):
        eg14, t = item if isinstance(item, tuple) else item.result()
        mid = time.perf_counter()
        state = receive(self.engine.peer.stdout)
        if self.trace:
            self.trace.add("rx_wait", mid)
            self.trace.add("remote", t)
        if "error" in state:
            raise RuntimeError(bytes(state["error"].numpy()).decode())
        state["eg14"] = torch.from_numpy(eg14)
        return state

    @torch.inference_mode()
    def _peer_compute(self, req):
        # Bulk rows are never views of a graph's re-used output buffers.
        stop, multi = self.validate(req)
        if multi:
            raise ValueError("Expected one peer microbatch")
        for stage in self.stages:
            with torch.cuda.device(stage.d):
                if self.trace:
                    pair = self.trace.start()
                req = stage.run(req, stop, False)
                if self.trace:
                    self.trace.end("peer_compute", pair)
        return req

    def _peer_stream(self, req):
        from concurrent.futures import ThreadPoolExecutor

        if self.engine.adapter is not None:
            raise ValueError("Not a peer")
        last = int(req.pop("stream").item()) == 0
        prior = self.delayed
        if last:
            self.delayed = None
            if prior is None:
                raise ValueError("No pending peer work")
            try:
                return prior.result()
            finally:
                self.pool.shutdown()
                self.pool = None
        if self.pool is None:
            self.pool = ThreadPoolExecutor(max_workers=1)
        self.delayed = self.pool.submit(self._peer_compute, req)
        if prior is None:
            return {"ack": np.ones(1, np.int32)}
        return prior.result()

    def _send_stream(self, block, last):
        result = self._send(dict(**block, stream=np.ones(1, np.int32)))
        if last:
            send(self.engine.peer.stdin, {"stream": np.zeros(1, np.int32)})
        return result

    def _take_stream(self, first, prior, future):
        # The next frame must finish writing before the matching response
        # can be sent. Drain every submitted frame on a worker failure.
        if first:
            prior.result()
            ack = receive(self.engine.peer.stdout)
            if "ack" not in ack:
                raise RuntimeError("Missing peer acknowledgement")
        if future is not None:
            future.result()
        return self._receive(prior)

    def _project(self, state, multi, all_rows, need_logits=True):
        with torch.cuda.device(self.stages[-1].d):
            output = self.engine.placement.output
            if self.draft is not None:
                aux = torch.cat([state[f"aux{i}"] for i in (37, 38, 39)], 1)
                self.draft.ingest(aux, state["slots"], state["pos"])
            if not need_logits:
                return None
            x = collapse_hc(state["x"], state["pre"], output["output_norm.weight"][0])
            logits = dense(x if multi or all_rows else x[-1:], *output["output.weight"])
            if self.pick:
                maxima, ids = logits.max(dim=-1)
                return {"ids": ids.masked_fill(~torch.isfinite(maxima), -1)}
            return {"logits": logits.float()}

    @torch.inference_mode()
    def _stage_task(self, idx, previous, stop, final):
        # One FIFO worker per GPU. A future does not authorize the same stage
        # to overtake its earlier microbatch. Stage.run uses the GPU's default
        # stream, including the transfer of its predecessor's output.
        x = previous.result()
        s = self.stages[idx]
        with torch.cuda.device(s.d):
            if self.trace:
                pair = self.trace.start()
            x = s.run(x, stop, False)
            if self.trace:
                self.trace.end("bulk_" + str(idx), pair)
        if idx == len(self.stages) - 1:
            t = time.perf_counter()
            result = self._project(x, False, False, final)
            if self.trace:
                self.trace.add("bulk_project", t)
            return result
        return x

    @torch.inference_mode()
    def _prefill(self, req):
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor
        from contextlib import ExitStack

        width, depth = req.pop("bulk").tolist()
        lengths = req.pop("parts", None)
        n = len(req["pos"])
        if (
            self.engine.adapter is None
            or not 1 <= n <= 8192
            or width not in (64, 128, 192, 256)
            or not 1 <= depth <= 16
            or set(req) != {"pos", "slots", "windows"}
            or req["windows"].shape != (n, 4)
            or req["slots"].shape != (n,)
            or req["pos"].shape != (n,)
        ):
            raise ValueError("Invalid PP8 prefill batch")
        counts = lengths.tolist() if lengths is not None else [n]
        if (
            not 1 <= len(counts) <= self.slots
            or any(type(c) is not int or c <= 0 for c in counts)
            or sum(counts) != n
        ):
            raise ValueError("Invalid PP8 request lengths")
        jobs = []
        slots = set()
        offset = 0
        for row, count in enumerate(counts):
            limit = offset + count
            slot = int(req["slots"][offset])
            if (
                slot in slots
                or not torch.all(req["slots"][offset:limit] == slot)
                or not torch.all(torch.diff(req["pos"][offset:limit]) == 1)
            ):
                raise ValueError("Invalid PP8 prefill segment")
            slots.add(slot)
            for lo in range(offset, limit, width):
                hi = min(lo + width, limit)
                jobs.append(
                    (
                        lo - offset,
                        row,
                        hi == limit,
                        {k: t[lo:hi] for k, t in req.items()},
                    )
                )
            offset = limit
        jobs.sort(key=lambda j: (j[0], j[1]))
        if (
            getattr(self, "graphs", False)
            and self.prefill & SHORT_GRAPHS
            and 2 <= len(jobs) == len(counts)
            and all(
                _short_prompt(len(b["pos"]), int(b["pos"][-1]) + 1)
                for _, _, _, b in jobs
            )
        ):
            # Each job owns a different physical slot. Run CUDA graphs on
            # one submitter thread. No changes to row count or projection.
            prior = self.depth.copy()
            try:
                jobs = [(self.validate(b)[0], b) for _, _, _, b in jobs]
            except Exception:
                self.depth[:] = prior
                raise
            self._verify_failed = True
            result = self._run_verifiers(jobs, all_rows=False)
            self._verify_failed = False
            return result
        results = [None] * len(counts)
        pending = deque()

        def drain():
            row, final, f = pending.popleft()
            item = f.result()
            if final:
                results[row] = item

        with ExitStack() as stack:

            def worker(node):
                return stack.enter_context(
                    ThreadPoolExecutor(
                        max_workers=1,
                        initializer=_pin_worker,
                        initargs=(getattr(self, "locality", 0), node),
                    )
                )

            tx = worker(0)
            rx = worker(0) if getattr(self, "duplex", False) else None
            workers = [
                worker(int(getattr(s, "start", 0) in (20, 31, 36))) for s in self.stages
            ]
            ranges = {}
            if getattr(self, "stream", False) and depth >= 2:
                ranges = _stream_ranges(jobs, getattr(self, "prefill", 0) & SPLIT_TAILS)
            ends = [self.validate(block)[0] for _, _, _, block in jobs]
            until = 0
            for i, (_, row, final, block) in enumerate(jobs):
                if len(pending) >= depth:
                    drain()
                end = ends[i]
                if i in ranges:
                    until = ranges[i]
                    current = tx.submit(self._send_stream, block, False)
                if i < until:
                    nxt = (
                        tx.submit(self._send_stream, jobs[i + 1][-1], i + 2 == until)
                        if i + 1 < until
                        else None
                    )
                    future = rx.submit(self._take_stream, i in ranges, current, nxt)
                    current = nxt
                elif rx is None:
                    future = tx.submit(self._remote, block)
                else:
                    future = rx.submit(self._receive, tx.submit(self._send, block))
                for j, w in enumerate(workers):
                    future = w.submit(self._stage_task, j, future, end, final)
                pending.append((row, final, future))
            while pending:
                drain()
        if len(results) == 1:
            return results[0]
        key = "ids" if self.pick else "logits"
        return {key: torch.cat([r[key] for r in results])}

    def _verification_blocks(self, req, counts, tail=0):
        if not isinstance(counts, list) or any(type(c) is not int for c in counts):
            raise ValueError("Invalid PP8 verify lengths")
        n = sum(counts) + tail
        if (
            self.engine.adapter is None
            or type(tail) is not int
            or tail < 0
            or not (1 if tail else 2) <= len(counts)
            or len(counts) + tail > min(8, self.slots)
            or any(c not in (3, 6) for c in counts)
            or set(req) != {"slots", "pos", "windows"}
            or req["pos"].shape != (n,)
            or req["slots"].shape != (n,)
            or req["windows"].shape != (n, 4)
            or any(
                t.dtype != torch.int64 or t.device.type != "cpu" for t in req.values()
            )
        ):
            raise ValueError("Invalid PP8 verify frame")
        jobs = []
        seen = set()
        prior = self.depth.copy()
        offset = 0
        try:
            for count in counts:
                block = {k: t[offset : offset + count] for k, t in req.items()}
                stop, multi = self.validate(block)
                slot = int(block["slots"][0])
                if multi or slot in seen:
                    raise ValueError("Expected independent contiguous PP8 verifiers")
                seen.add(slot)
                jobs.append((stop, block))
                offset += count
            if tail:
                block = {k: t[offset:] for k, t in req.items()}
                stop, multi = self.validate(block)
                tail_slots = set(block["slots"].tolist())
                if len(tail_slots) != tail or seen & tail_slots:
                    raise ValueError("Expected disjoint PP8 decoder slots")
                jobs.append((stop, block))
        except Exception:
            self.depth[:] = prior
            raise
        return jobs

    @torch.inference_mode()
    def _verify_slots(self, req, counts):
        regular = req.pop("decode_tail", None)
        if regular is not None and (
            not self.pick
            or regular.dtype != torch.int64
            or regular.shape != (1,)
            or not 1 <= int(regular[0]) <= 7
        ):
            raise ValueError("Invalid PP8 decode tail")
        jobs = self._verification_blocks(
            req, counts, 0 if regular is None else int(regular[0])
        )
        # Once execution starts a partially written ring cannot be undone by
        # restoring the depth metadata. Only a reload creates a usable pipeline.
        self._verify_failed = True
        result = self._run_verifiers(jobs)
        self._verify_failed = False
        return result

    def _run_verifiers(self, jobs, all_rows=True):
        from concurrent.futures import ThreadPoolExecutor

        # Keep all CUDA graph launches on one thread. Each peer reply is
        # staged on the CPU before the peer graph can be replayed.
        outputs = []
        with ThreadPoolExecutor(max_workers=1) as tx:
            frames = [tx.submit(self._remote, b, prepare=True) for stop, b in jobs]
            for (stop, block), future in zip(jobs, frames, strict=True):
                # _send removes windows but never changes slot metadata.
                multi = len(block["slots"]) > 1 and int(block["slots"][0]) != int(
                    block["slots"][-1]
                )
                trace = self.trace
                if trace:
                    phase = "verify" if all_rows else "short"
                    started = time.perf_counter()
                state = future.result()
                if trace:
                    trace.add(phase + "_wait", started)
                for stage in self.stages:
                    with torch.cuda.device(stage.d):
                        if trace:
                            pair = trace.start()
                            stage.verify_trace = trace
                            stage.trace_phase = phase
                        state = (stage.decode if self.graphs else stage.run)(
                            state, stop, multi
                        )
                        if trace:
                            stage.verify_trace = None
                            trace.end(phase + "_stage_" + str(stage.start), pair)
                if trace:
                    started = time.perf_counter()
                outputs.append(self._project(state, multi, all_rows))
                if trace:
                    trace.add(phase + "_project", started)
        key = "ids" if self.pick else "logits"
        return {key: torch.cat([item[key] for item in outputs])}

    def forward(self, req):
        if getattr(self, "_verify_failed", False):
            raise RuntimeError("PP8 verification failed, reload the pipeline")
        if "stream" in req:
            return self._peer_stream(req)
        self.pick = req.pop("pick", None) is not None
        if "trace_read" in req:
            if self.trace is None:
                raise ValueError("Trace disabled")
            if self.engine.adapter is not None:
                peer = self.engine.peer
                send(peer.stdin, req)
                other = receive(peer.stdout)
                return dict(
                    **self.trace.take(), **{"wsl_" + k: v for k, v in other.items()}
                )
            return self.trace.take()
        if "verify_parts" in req:
            return self._verify_slots(req, req.pop("verify_parts").tolist())
        if "bulk" in req:
            return self._prefill(req)
        if "propose" in req:
            if self.draft is None:
                raise ValueError("DSpark is not loaded")
            return {"drafts": self.draft.propose_many(req["propose"].tolist())}
        all_rows = req.pop("verify", None) is not None
        if "pixel_patches" in req:
            return self.encode_image(req)
        stop, multi = self.validate(req)
        a = self.engine.adapter
        state = req if a is None else self._remote(req)
        for stage in self.stages:
            with torch.cuda.device(stage.d):
                if self.trace:
                    pair = self.trace.start()
                state = (stage.decode if self.graphs else stage.run)(state, stop, multi)
                if self.trace:
                    self.trace.end("single_" + str(stage.start), pair)
        if a is None:
            return state
        return self._project(state, multi, all_rows)


def gguf_embedding(t, values):
    import gguf

    if np.any(values >= len(t.data)) or np.any(values < -1):
        raise ValueError("Invalid token embedding index")
    return gguf.quants.dequantize(t.data[values.clip(min=0)], t.tensor_type)

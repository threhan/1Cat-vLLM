# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Five-position DSpark GGUF proposal with separate speculative KV rings."""

from pathlib import Path

import gguf
import torch
from torch.nn import functional as F

from vllm.model_executor.kernels.mhc.deepseek_v41 import (
    collapse_hc,
    expand_hc,
    hc_mixes,
)

from .packed_1214 import PackedLayer, dense, routed, upload
from .pipeline_1214 import RING, WINDOW, gguf_embedding, norm
from .quant_rope import apply_rope, rope_table


class Draft:
    def __init__(self, engine, slots, graphs=False):
        self.graphs = {} if graphs else None
        self.capture_streams = {}
        self.engine = engine
        physical = getattr(
            engine.placement, "_original_devices", engine.placement.devices
        )
        self.devices = [physical[idx] for idx in (3, 4, -1)]
        self.output = engine.placement.output
        self.layers = []
        self.rings = []
        self.tables = []
        self.slots = slots
        if engine.draft is None:
            paths = list(Path("../weights").glob("dspark-*-1214-Q8_0.gguf"))
            if len(paths) != 1:
                raise ValueError("Expect exactly one DSpark 1214 Q8_0 draft")
            reader = gguf.GGUFReader(paths[0], mode="r")
            for key, expected in {
                "block_count": 3,
                "block_size": 5,
                "target_layers": [37, 38, 39],
                "sample_from_anchor": True,
                "expert_used_count": 3,
                "attention.sliding_window": 128,
            }.items():
                if reader.get_field("dflash." + key).contents() != expected:
                    raise ValueError(f"Unsupported DSpark metadata {key}")
            fields = {}
            for t in sorted(reader.tensors, key=lambda t: t.data_offset):
                if t.name.startswith("blk."):
                    device = self.devices[int(t.name.split(".")[1])]
                else:
                    device = self.devices[-1]
                with torch.cuda.device(device):
                    fields[t.name] = (
                        upload(t.data, t.tensor_type, device),
                        t.tensor_type,
                    )
            if len(fields) != 78:
                raise ValueError("Unexpected DSpark weight set")
            engine.draft = fields
        self.params = engine.draft
        for i, d in enumerate(self.devices):
            prefix = f"blk.{i}."
            self.layers.append(
                PackedLayer(
                    {
                        k[len(prefix) :]: v
                        for k, v in self.params.items()
                        if k.startswith(prefix)
                    }
                )
            )
            self.rings.append(
                torch.zeros(slots, RING, 512, device=d, dtype=torch.float16)
            )
            self.tables.append(rope_table(16384, device=d))

    def ingest(self, aux, slots, pos):
        with torch.cuda.device(self.devices[-1]):
            x = dense(aux, *self.params["fc.weight"])
            h = norm(x, self.params["enc.output_norm.weight"][0])
        for d, layer, ring, table in zip(
            self.devices, self.layers, self.rings, self.tables
        ):
            with torch.cuda.device(d):
                kv = norm(
                    layer.linear("attn_kv", h.to(d)), layer.w("attn_kv_a_norm.weight")
                )
                ring[slots.to(d), pos.to(d) % RING] = apply_rope(kv, pos.to(d), table)

    def attention(self, i, layer, x, pos, slot):
        table = self.tables[i]
        qr = norm(layer.linear("attn_q_a", x), layer.w("attn_q_a_norm.weight"))
        q = apply_rope(layer.linear("attn_q_b", qr).view(5, 64, 512), pos, table)
        kv = norm(layer.linear("attn_kv", x), layer.w("attn_kv_a_norm.weight"))
        prev = pos[:1] + torch.arange(-WINDOW, 0, device=x.device)
        keys = torch.cat((self.rings[i][slot, prev % RING], apply_rope(kv, pos, table)))
        scores = (q.view(-1, 512) @ keys.T).float().view(5, 64, -1) * (512**-0.5)
        scores[:, :, :WINDOW].masked_fill_(prev < 0, -torch.inf)
        sink = layer.w("attn_sinks.weight")[None, :, None].expand(5, 64, 1)
        probs = torch.cat((scores, sink), 2).softmax(-1)[:, :, :-1]
        result = (probs.half().reshape(320, -1) @ keys).view(5, 64, 512)
        merged = apply_rope(result, pos, table, inverse=True).view(40, 4096)
        oa, qtype = layer.weights["attn_output_a.weight"]
        index = (
            torch.arange(8, dtype=torch.int32, device=x.device).repeat(5).view(-1, 1)
        )
        proj = routed(merged, oa.view(8, 1024, -1), qtype, index)
        return layer.linear("attn_output_b", proj.view(5, 8192))

    def _head(self, x, pre, previous, width):
        # The draft blocks attend to all five positions. Only the output head
        # and Markov chain may omit scores that will never reach verification.
        h = collapse_hc(x[:width], pre[:width], self.params["output_norm.weight"][0])
        logits = dense(h, *self.output["output.weight"]).float()
        result = []
        for j in range(width):
            embed = self.params["markov_w1.weight"][0].index_select(0, previous)
            bias = F.linear(embed, self.params["markov_w2.weight"][0])
            previous = (logits[j : j + 1] + bias).argmax(-1)
            result.append(previous)
        ids = torch.cat(result)
        return F.pad(ids, (0, 5 - width)) if width < 5 else ids

    def _block(self, i, x, pre, pos, slot):
        layer = self.layers[i]
        for branch in ("attn", "ffn"):
            fn, scale, base = (
                layer.w(f"hc_{branch}_{p}.weight") for p in ("fn", "scale", "base")
            )
            key, post, comb = hc_mixes(x, fn, scale, base)
            h = collapse_hc(x, pre, layer.w(branch + "_norm.weight"))
            y = (
                self.attention(i, layer, h, pos, slot)
                if branch == "attn"
                else layer.moe(h, topk=3)
            )
            x = expand_hc(y, x, post, comb)
            pre = key
        return x, pre

    def _local(self, i, x, pre, meta, width):
        # All three request-dependent values are dynamic device inputs. A
        # rank-one slot tensor avoids a synchronizing scalar read in indexing.
        slot = meta[:1]
        pos = meta[1:2] + torch.arange(5, device=x.device)
        x, pre = self._block(i, x, pre, pos, slot)
        if i == len(self.devices) - 1:
            return self._head(x, pre, meta[2:3], width)
        return x, pre

    def _replay(self, i, x, pre, meta, width, *, defer=False):
        device = self.devices[i]
        # The first two blocks have no width-dependent work or outputs.
        key = (i, width if i == len(self.devices) - 1 else 0)
        args = (x, pre, meta)
        try:
            if key not in self.graphs:
                # Inter-device and host transfers stay outside graph capture.
                inputs = tuple(t.to(device, copy=True) for t in args)
                if i not in self.capture_streams:
                    self.capture_streams[i] = torch.cuda.Stream(device=device)
                stream = self.capture_streams[i]
                current = torch.cuda.current_stream(device)
                stream.wait_stream(current)
                with torch.cuda.stream(stream):
                    for _ in range(2):
                        self._local(i, *inputs, width)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(
                        graph, stream=stream, capture_error_mode="thread_local"
                    ):
                        outputs = self._local(i, *inputs, width)
                current.wait_stream(stream)
                self.graphs[key] = (graph, inputs, outputs)
            else:
                graph, inputs, outputs = self.graphs[key]
                for dst, src in zip(inputs, args):
                    dst.copy_(src, non_blocking=defer)
            graph.replay()
            return outputs
        except Exception as exc:
            raise RuntimeError(
                f"DSpark CUDA Graph failed on {device}, block={i}, width={width}: {exc}"
            ) from exc

    def propose_many(self, rows):
        """Preserve five-row single-slot graphs and defer the CPU wait to the batch."""
        if self.graphs is None or len(rows) < 2:
            return torch.stack([self.propose(*row) for row in rows])
        if len(rows) > self.slots or len({row[0] for row in rows}) != len(rows):
            raise ValueError("Expected independent DSpark slots")
        # Outputs alias the captured head. Snapshot them on its stream
        # before its next replay can overwrite the result.
        saved = [self.propose(*row, defer=True) for row in rows]
        return torch.stack(saved).cpu()

    def propose(self, slot, start, anchor, width=5, *, defer=False):
        if width not in (2, 5) or not 0 <= slot < self.slots or start < 0:
            raise ValueError("Invalid DSpark proposal width, slot or position")
        t = self.engine.adapter.tensors["token_embd.weight"]
        if not 0 <= anchor < len(t.data):
            raise ValueError("Invalid DSpark anchor")
        ids = torch.tensor([anchor] + [128799] * 4)
        x = (
            torch.from_numpy(gguf_embedding(t, ids.numpy()))[:, None]
            .expand(-1, 4, -1)
            .contiguous()
        )
        pre = torch.zeros(5, 4)
        pre[:, 0] = 1
        if self.graphs is not None:
            meta = torch.tensor([slot, start, anchor], dtype=torch.long)
            for i, d in enumerate(self.devices):
                with torch.cuda.device(d):
                    output = self._replay(i, x, pre, meta, width, defer=defer)
                    if i == len(self.devices) - 1:
                        return output.clone() if defer else output.cpu()
                    x, pre = output
        for i, d in enumerate(self.devices):
            with torch.cuda.device(d):
                pos = torch.arange(start, start + 5, device=d)
                x, pre = self._block(i, x.to(d), pre.to(d), pos, slot)
        with torch.cuda.device(self.devices[-1]):
            return self._head(x, pre, ids[:1].to(x.device), width).cpu()

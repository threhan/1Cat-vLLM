# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load the standalone 1214 GGUF projector into the stock 1Cat V4.1 tower."""

import gguf
import torch

from .vision import V41VisionTower


def projector(path, config, device):
    reader = gguf.GGUFReader(path, mode="r")
    source = {t.name: t for t in reader.tensors}
    if len(source) != len(reader.tensors):
        raise ValueError("Duplicate vision tensors")
    with torch.device("meta"):
        tower = V41VisionTower(config, 5120)
    mapped = {}

    def put(target, *keys):
        param = tower.get_parameter(target)
        parts = []
        for key in keys:
            item = source.pop(key)
            if item.tensor_type not in (
                gguf.GGMLQuantizationType.F32,
                gguf.GGMLQuantizationType.F16,
            ):
                raise ValueError(f"Unexpected image weight {key}")
            parts.append(torch.from_numpy(item.data.copy()))
        value = torch.cat(parts) if len(parts) > 1 else parts[0]
        if target == "vision.patch_embed.proj.weight":
            value = value.flatten(1)
        if value.shape != param.shape:
            raise ValueError(f"Unexpected shape at {target}: {value.shape}")
        mapped[target] = value.to(device=device, dtype=param.dtype)

    for suffix in ("weight", "bias"):
        put(f"vision.patch_embed.proj.{suffix}", f"v.patch_embd.{suffix}")
        for i in (1, 2):
            put(f"aligner.w{i}.{suffix}", f"mm.{i}.{suffix}")
    put("image_start", "v.token_embd.img_start")
    put("image_end", "v.token_embd.img_end")
    put("image_newline", "v.image_newline")
    put("vision.norm.weight", "v.post_ln.weight")
    for i in range(tower.geometry.n_layers):
        prefix = f"vision.blocks.{i}."
        raw = f"v.blk.{i}."
        for suffix in ("weight", "bias"):
            put(prefix + "attn.wqkv." + suffix, raw + "attn_qkv." + suffix)
            put(prefix + "attn.wo." + suffix, raw + "attn_out." + suffix)
        put(prefix + "norm1.weight", raw + "ln1.weight")
        put(prefix + "norm2.weight", raw + "ln2.weight")
        put(prefix + "mlp.w1.weight", raw + "ffn_gate.weight", raw + "ffn_up.weight")
        put(prefix + "mlp.w2.weight", raw + "ffn_down.weight")
    if source:
        raise ValueError(f"Unmapped vision tensors: {sorted(source)[:5]}")
    tower.load_state_dict(mapped, strict=True, assign=True)
    return tower.eval()

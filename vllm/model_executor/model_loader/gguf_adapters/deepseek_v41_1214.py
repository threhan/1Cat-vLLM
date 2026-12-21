# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Strict 1214 layout. Raw GGUF weights stay mmap-backed until stage placement."""

from collections import Counter
from pathlib import Path

import gguf
import numpy as np

from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41TextConfig

from .deepseek_v41 import _GLOBAL, _LAYER, DeepseekV41Adapter

Q = gguf.GGMLQuantizationType
EXPERT_TYPES = frozenset({Q.IQ2_XXS, Q.IQ2_XS, Q.IQ2_S, Q.IQ3_XXS, Q.IQ3_S, Q.MXFP4})
TABLE = "per_layer_token_embd.weight"
_LAYER_1214 = {
    **_LAYER,
    "engram_kv.weight": "engram.wkv.weight",
    "engram_gate.weight": "engram.qk_weight",
    "exp_probs_b_vl.bias": "ffn.gate.bias_vl",
}


def field(reader, key):
    value = reader.get_field("deepseek41." + key)
    if value is None:
        raise ValueError(f"Missing DeepSeek 1214 field {key}")
    return value.contents()


class Engram1214:
    """Global Q5_K row addresses. An image interrupts every n-gram that crosses it."""

    def __init__(self, reader, table, vocab):
        def array(key, shape, dtype=np.int64):
            a = np.asarray(field(reader, key))
            if a.dtype.kind not in "iu" or a.size != np.prod(shape):
                raise ValueError(f"Invalid Engram metadata: {key}")
            return a.astype(dtype).reshape(shape)

        self.layers = tuple(field(reader, "ple.layers"))
        if (
            self.layers,
            field(reader, "ple.ngram_size"),
            field(reader, "ple.heads_per_ngram"),
        ) != ((1, 14), 4, 8):
            raise ValueError("Unexpected 1214 Engram geometry")
        self.token_map = array("engram.token_map", (vocab,))
        pad = field(reader, "engram.pad_token_id")
        if not 0 <= pad < vocab or self.token_map[pad] < 0 or self.token_map.min() < -1:
            raise ValueError("Invalid Engram token map")
        self.pad = self.token_map[pad]
        self.primes = array("ple.head_vocab_sizes", (2, 3, 8))
        self.offsets = array("ple.head_offsets", (2, 3, 8))
        self.mult = array("ple.layer_multipliers", (2, 4), np.uint64)
        rows = int(self.primes.sum())
        if (
            np.any(self.primes <= 1)
            or rows > np.iinfo(np.int32).max
            or not np.array_equal(
                self.offsets.ravel(), np.cumsum(self.primes) - self.primes.ravel()
            )
        ):
            raise ValueError("Bad shared Engram row offsets")
        if (
            table.tensor_type != Q.Q5_K
            or tuple(table.shape) != (256, rows)
            or table.data.shape != (rows, 176)
            or table.data.dtype != np.uint8
        ):
            raise ValueError("Expected a single packed Q5_K Engram table")
        self.data = table.data

    def indices(self, layer, windows):
        """windows [tokens, 4], newest first, -1 for absent or image tokens."""
        i = self.layers.index(layer)
        ids = np.asarray(windows)
        if ids.ndim != 2 or ids.shape[1] != 4 or ids.dtype.kind != "i":
            raise ValueError("Engram requires signed integer windows [N,4]")
        if np.any(ids >= len(self.token_map)) or np.any(ids < -1):
            raise ValueError("Invalid token id")
        mapped = self.token_map[ids.clip(min=0)]
        blocked = np.maximum.accumulate((ids < 0) | (mapped < 0), axis=1)
        cid = np.where(blocked, self.pad, mapped).astype(np.uint64)
        hashes = np.bitwise_xor.accumulate(cid * self.mult[i], axis=1)[:, 1:, None]
        # Mixed uint64 / int64 in numpy promotes to float64 and loses low bits.
        local = hashes % self.primes[i].astype(np.uint64)
        return (local.astype(np.int64) + self.offsets[i]).reshape(len(ids), 24)

    def packed_rows(self, layer, windows):
        return self.data[self.indices(layer, windows)]

    def gather(self, layer, windows):
        packed = self.packed_rows(layer, windows)
        return gguf.quants.dequantize(packed, Q.Q5_K).reshape(len(windows), 6144)


def text_config(reader, vocab):
    def get(key):
        return field(reader, key)

    return DeepseekV41TextConfig(
        hidden_size=get("embedding_length"),
        moe_intermediate_size=get("expert_feed_forward_length"),
        num_hidden_layers=get("block_count"),
        num_attention_heads=get("attention.head_count"),
        num_key_value_heads=get("attention.head_count_kv"),
        head_dim=get("attention.key_length"),
        vocab_size=vocab,
        n_routed_experts=get("expert_count"),
        num_experts_per_tok=get("expert_used_count"),
        hc_mult=get("hyper_connection.count"),
        q_lora_rank=get("attention.q_lora_rank"),
        o_lora_rank=get("attention.output_lora_rank"),
        o_groups=get("attention.output_group_count"),
        index_n_heads=get("attention.indexer.head_count"),
        index_head_dim=get("attention.indexer.key_length"),
        compress_ratios=get("attention.compress_ratios"),
        kv_source_layer_ids=get("attention.kv_source_layers"),
        index_source_layer_ids=get("attention.indexer.source_layers"),
        engram_layer_ids=get("ple.layers"),
        tie_word_embeddings=False,
    )


class DeepseekV411214Adapter(DeepseekV41Adapter):
    """Opt-in full-layer reader, independent of the older TP4 carrier format."""

    def __init__(self, directory):
        paths = sorted(Path(directory).glob("*.gguf"))
        if not paths:
            raise ValueError("Point at a single GGUF quantization directory")
        self.readers = [gguf.GGUFReader(path, mode="r") for path in paths]
        self.tensors = {}
        for i, r in enumerate(self.readers):
            if r.get_field("split.no").contents() != i or r.get_field(
                "split.count"
            ).contents() != len(paths):
                raise ValueError(f"Inconsistent GGUF shard order at {paths[i]}")
            for t in r.tensors:
                if t.name in self.tensors:
                    raise ValueError(f"Duplicate GGUF tensor {t.name}")
                self.tensors[t.name] = t
        r = self.readers[0]
        if r.get_field("general.architecture").contents() != "deepseek41":
            raise ValueError("Expected deepseek41 GGUF")
        if r.get_field("split.tensors.count").contents() != len(self.tensors):
            raise ValueError("GGUF directory does not contain the complete tensor set")
        vocab = int(self.tensors["token_embd.weight"].shape[1])
        self.engram = Engram1214(r, self.tensors[TABLE], vocab)
        super().__init__(text_config(r, vocab), tp_size=1)
        self.name_map = self.build_name_map(self.tensors)

    def expected_shapes(self):
        shapes = super().expected_shapes()
        shapes = {k: v for k, v in shapes.items() if not k.startswith("engram_")}
        shapes[TABLE] = (256, len(self.engram.data))
        for i in range(self.config.num_hidden_layers):
            prefix = f"blk.{i}."
            out = prefix + "attn_output_a.weight"
            k, n, g = shapes[out]
            shapes[out] = (k, n * g)
            shapes[prefix + "exp_probs_b_vl.bias"] = (self.config.n_routed_experts,)
            if i in self.engram.layers:
                shapes[prefix + "engram_kv.weight"] = shapes.pop(
                    prefix + "engram_wkv.weight"
                )
                shapes[prefix + "engram_gate.weight"] = shapes.pop(
                    prefix + "engram_q.weight"
                )
                del shapes[prefix + "engram_k.weight"]
        return shapes

    def build_name_map(self, tensors):
        if tensors.keys() != self.expected.keys():
            diff = sorted(tensors.keys() ^ self.expected.keys())
            raise ValueError(f"1214 tensor coverage mismatch: {diff[:8]}")
        mapping = {}
        for key, t in tensors.items():
            if tuple(t.shape) != self.expected[key]:
                raise ValueError(f"1214 tensor shape mismatch: {key}")
            if key.endswith("_exps.weight") and t.tensor_type not in EXPERT_TYPES:
                raise ValueError(f"Unsupported expert type at {key}: {t.tensor_type}")
            if (
                key.endswith(("engram_gate.weight", "exp_probs_b_vl.bias"))
                and t.tensor_type != Q.F32
            ):
                raise ValueError(f"Expected FP32 coefficient at {key}")
            if key == TABLE:
                mapping[key] = "model.engram.packed_table"
            elif key in _GLOBAL:
                mapping[key] = _GLOBAL[key]
            else:
                _, i, suffix = key.split(".", 2)
                mapping[key] = f"model.layers.{i}.{_LAYER_1214[suffix]}"
        if max(Counter(mapping.values()).values()) != 1:
            raise ValueError("Aliased 1214 weight")
        return mapping

    def weights(self, *args, **kwargs):
        raise RuntimeError(
            "1214 requires full-layer placement, not the legacy TP4 loader"
        )

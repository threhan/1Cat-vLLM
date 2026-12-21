# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stage-local projections on the existing multi-architecture 1Cat GGUF extension."""

from functools import lru_cache

import gguf
import numpy as np
import torch
from torch.nn import functional as F

import vllm._C_gguf  # noqa: F401
from vllm.model_executor.kernels.mhc.deepseek_v41 import fp32_projection

ops = torch.ops._C_gguf
Q = gguf.GGMLQuantizationType


def upload(array, kind, device):
    """Only pad the end of the storage. The row stride must stay byte-exact."""
    kind = Q(kind)
    if kind in (Q.BF16, Q.F16, Q.F32):
        return torch.from_numpy(gguf.quants.dequantize(array, kind).copy()).to(device)
    if array.dtype != np.uint8 or not array.flags.c_contiguous:
        raise ValueError("Expected a packed GGUF array")
    block, size = gguf.GGML_QUANT_SIZES[kind]
    if array.shape[-1] % size:
        raise ValueError("Partial GGUF block")
    width = array.shape[-1] // size * block
    padding = ((-width) % 512) // block * size
    storage = torch.empty(array.size + padding, dtype=torch.uint8, device=device)
    if padding:
        storage[array.size :].zero_()
    # A multi-GiB expert tensor must not be copied into a temporary host buffer.
    result = storage[: array.size].view(array.shape)
    view = array.reshape(-1)
    stride = 64 << 20
    for offset in range(0, array.size, stride):
        chunk = torch.from_numpy(view[offset : offset + stride].copy())
        storage[offset : offset + chunk.numel()].copy_(chunk)
    return result


def dense(x, w, q):
    if w.dtype == torch.float32:
        return F.linear(x.float(), w)
    if q not in (Q.Q6_K, Q.Q8_0):
        raise ValueError(f"Unsupported 1214 dense format {q}")
    x = x.contiguous()
    bits = ops.ggml_dense_upstream_capabilities(w, x, int(q), w.shape[0])
    if bits & 4:
        return ops.ggml_dense_mmvq(w, x, int(q), w.shape[0])
    if bits & 8:
        return ops.ggml_dense_mmq(w, x, int(q), w.shape[0])
    if bits & 16:
        return ops.ggml_dense_blas(w, x, int(q), w.shape[0])
    raise RuntimeError(f"No eligible GGUF kernel for {q}, {x.shape}")


def routed(x, w, q, ids):
    n, k = ids.shape
    return ops.ggml_moe_upstream(
        x.contiguous(), w, ids.contiguous(), int(q), w.shape[1], k, n
    ).view(n, k, w.shape[1])


def _tile_shape(x, w, q, *, decode8=False):
    if not (
        x.is_cuda
        and x.device == w.device
        and x.dtype == torch.half
        and w.dtype == torch.uint8
        and x.is_contiguous()
        and w.is_contiguous()
        and x.shape == (64 if decode8 else 1024, 4096)
        and q in (Q.Q8_0, Q.Q6_K)
    ):
        return False
    block, size = gguf.GGML_QUANT_SIZES[q]
    return w.shape == (8192, 4096 // block * size)


@lru_cache(maxsize=2)
def _load_attention(*, decode8=False):
    import ctypes as ct
    from pathlib import Path

    name = "pp8_decode8" if decode8 else "pp8_attention"
    path = Path(__file__).resolve().with_name(f"_{name}.so")
    if not path.is_file():
        target = "decode8" if decode8 else "prefill"
        raise RuntimeError(f"Run tools/build_pp8_tile.sh {target} or disable {name}")
    call = getattr(ct.CDLL(str(path)), name)
    call.argtypes = [ct.c_void_p] * 4 + [ct.c_int, ct.c_void_p]
    call.restype = ct.c_int
    return call, 64 if decode8 else 1024


def _project_groups(call, x, w, q):
    # Scratch is consumed and freed on the caller's current stream.
    with torch.cuda.device(x.device):
        call, n = call
        if x.shape != (n, 4096):
            raise ValueError("Wrong PP8 attention tile size")
        out = x.new_empty((n, 1, 1024))
        tmp = x.new_empty((n, 128, 36), dtype=torch.uint8)
        status = call(
            x.data_ptr(),
            w.data_ptr(),
            out.data_ptr(),
            tmp.data_ptr(),
            int(q),
            torch.cuda.current_stream(x.device).cuda_stream,
        )
        if status:
            raise RuntimeError(f"CUDA pp8_attention failed with status {status}")
        return out


def _down_shape(x, w, q, ids, *, xxs=False):
    if not (
        q == (Q.IQ3_XXS if xxs else Q.IQ3_S)
        and x.shape == (768, 2304)
        and ids.shape == (768, 1)
        and x.dtype == torch.float16
        and w.dtype == torch.uint8
        and ids.dtype == torch.int32
        and x.is_cuda
        and x.device == w.device == ids.device
        and x.is_contiguous()
        and w.is_contiguous()
        and ids.is_contiguous()
        and x.storage_offset() == w.storage_offset() == 0
    ):
        return False
    block, size = gguf.GGML_QUANT_SIZES[q]
    return w.shape == (384, 5120, 2304 // block * size)


@lru_cache(maxsize=2)
def _load_down(*, xxs=False):
    import ctypes as ct
    from pathlib import Path

    name = "pp8_xxs" if xxs else "pp8_down"
    path = (
        Path(__file__)
        .resolve()
        .with_name("_pp8_xxs_down.so" if xxs else "_pp8_down.so")
    )
    if not path.is_file():
        raise RuntimeError(
            f"Missing {path.name}. Run tools/build_pp8_tile.sh "
            f"{'xxs' if xxs else 'down'} or disable that PP8 expert tile"
        )
    call = getattr(ct.CDLL(str(path)), name)
    call.argtypes = [ct.c_void_p] * 7
    call.restype = ct.c_int
    return call, xxs


def _project_down(call, x, w, q, ids):
    # Fixed SM70 ABI. The order tensor changes only the order of CUDA
    # blocks; token, expert and top-k combination order stay unchanged.
    if call is None:
        return routed(x, w, q, ids)
    call, xxs = call
    if not _down_shape(x, w, q, ids, xxs=xxs):
        return routed(x, w, q, ids)
    with torch.cuda.device(x.device):
        order = ids.flatten().argsort().int()
        out = x.new_empty((768, 1, 5120))
        tmp = x.new_empty((768, 72, 36), dtype=torch.uint8)
        status = call(
            x.data_ptr(),
            w.data_ptr(),
            ids.data_ptr(),
            order.data_ptr(),
            out.data_ptr(),
            tmp.data_ptr(),
            torch.cuda.current_stream(x.device).cuda_stream,
        )
        if status:
            raise RuntimeError(f"CUDA pp8_down failed with status {status}")
        return out


def swiglu(gate, up):
    return F.silu(gate.float().clamp(max=10)) * up.float().clamp(-10, 10)


class PackedLayer:
    def __init__(self, weights):
        self.weights = weights

    def w(self, name):
        return self.weights[name][0]

    def linear(self, name, x):
        return dense(x, *self.weights[name + ".weight"])

    def moe(self, x, image=None, topk=6, *, down_tile=None):
        scores = F.softplus(fp32_projection(x, self.w("ffn_gate_inp.weight"))).sqrt()
        bias = self.w("exp_probs_b.bias")
        if image is not None:
            bias = torch.where(image[:, None], self.w("exp_probs_b_vl.bias"), bias)
        indices = (scores + bias).topk(topk, dim=-1).indices
        probs = scores.gather(1, indices)
        probs = probs * (1.5 / (probs.sum(-1, keepdim=True) + 1e-20))
        ids = indices.int()
        gate = routed(x, *self.weights["ffn_gate_exps.weight"], ids)
        up = routed(x, *self.weights["ffn_up_exps.weight"], ids)
        inner = swiglu(gate, up).half().flatten(0, 1)
        weights, kind = self.weights["ffn_down_exps.weight"]
        routes = ids.reshape(-1, 1)
        if down_tile is not None and image is None and topk == 6:
            down = _project_down(down_tile, inner, weights, kind, routes)
        else:
            down = routed(inner, weights, kind, routes)
        routed_sum = (down.reshape(len(x), topk, -1).float() * probs[:, :, None]).sum(1)
        shared = swiglu(
            self.linear("ffn_gate_shexp", x), self.linear("ffn_up_shexp", x)
        )
        return (
            self.linear("ffn_down_shexp", shared.half()).float() + routed_sum
        ).half()

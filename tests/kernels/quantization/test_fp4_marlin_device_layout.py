# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ModelOpt W4A16 must retain numerics across Volta, Ampere and Ada."""

import pytest
import torch

from tests.quantization.test_sm70_modelopt_nvfp4_kernel_oracle import (
    _build_layer,
    _make_modelopt_layer,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
    _permute_fp4_scales_for_device,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def test_fp4_scale_layout_matches_tensor_device():
    scales = torch.arange(256, device="cuda", dtype=torch.float32).reshape(4, 64)
    actual = _permute_fp4_scales_for_device(scales, 64, 64, 16)
    if torch.cuda.get_device_capability(scales.device) == (7, 0):
        expected = scales
    else:
        # Independent lane mapping for grouped Marlin metadata.
        expected = scales.reshape(-1, 8, 8).transpose(1, 2).reshape(4, 64)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("n,k", [(512, 1024), (1024, 512)])
@pytest.mark.parametrize("rows", [1, 8, 129])
@pytest.mark.parametrize("graph_mode", [False, True])
def test_w4a16_device_layout_preserves_reference(n, k, rows, graph_mode):
    if torch.cuda.get_device_capability() not in [(7, 0), (8, 6), (8, 9)]:
        pytest.skip("qualified here on Volta, Ampere and Ada")
    tensors = _make_modelopt_layer(n, k, seed=n + k)
    layer = _build_layer("W4A16_NVFP4", n, k, tensors, torch.device("cuda:0"))
    reference = tensors[3].cuda()
    torch.manual_seed(731)
    x = torch.randn(rows, k, device="cuda", dtype=torch.float16)
    with torch.no_grad():
        layer(x)
        if graph_mode:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output, _ = layer(x)
        for scale in [0.1, 1.0, 3.0]:
            x.normal_(0, scale)
            if graph_mode:
                graph.replay()
            else:
                output, _ = layer(x)
            expected = x.float() @ reference.T
            actual = output.float()
            assert actual.isfinite().all()
            # Match the existing independent fp32 NVFP4 oracle's tolerance.
            assert (actual - expected).norm() / expected.norm() < 0.005
            assert (
                torch.nn.functional.cosine_similarity(
                    actual.flatten(), expected.flatten(), dim=0
                )
                > 0.999
            )

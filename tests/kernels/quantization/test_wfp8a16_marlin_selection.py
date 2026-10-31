# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest

from vllm.model_executor.kernels.linear import _POSSIBLE_WFP8A16_KERNELS
from vllm.model_executor.kernels.linear.scaled_mm import marlin
from vllm.platforms import PlatformEnum


@pytest.fixture
def supported(monkeypatch):
    monkeypatch.setattr(marlin.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(marlin, "is_fp8_marlin_supported", lambda: True)
    monkeypatch.setattr(marlin.envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(marlin.envs, "VLLM_TEST_FORCE_FP8_MARLIN", False)


@pytest.mark.parametrize("capability", [70, 80, 86, 89, 90, 100, 120])
def test_weight_only_support_without_global_override(supported, capability):
    assert marlin.MarlinWFP8A16LinearKernel.is_supported(capability)[0]
    assert not marlin.envs.VLLM_TEST_FORCE_FP8_MARLIN
    if capability >= 89:
        assert not marlin.MarlinFP8ScaledMMLinearKernel.is_supported(capability)[0]


@pytest.mark.parametrize("limitation", ["platform", "hardware", "invariant", "old_cc"])
def test_support_guards_remain(supported, monkeypatch, limitation):
    cap = 89
    if limitation == "platform":
        monkeypatch.setattr(marlin.current_platform, "is_cuda", lambda: False)
    elif limitation == "hardware":
        monkeypatch.setattr(marlin, "is_fp8_marlin_supported", lambda: False)
    elif limitation == "invariant":
        monkeypatch.setattr(marlin.envs, "VLLM_BATCH_INVARIANT", True)
    else:
        cap = 61
    assert not marlin.MarlinWFP8A16LinearKernel.is_supported(cap)[0]


def test_weight_only_registry(supported):
    assert _POSSIBLE_WFP8A16_KERNELS[PlatformEnum.CUDA] == [
        marlin.MarlinWFP8A16LinearKernel
    ]

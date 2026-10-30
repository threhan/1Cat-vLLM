# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device-resident reasoning budgets for MRv2 target sampling.

Only accepted tokens advance persistent state. Each speculative target row
evaluates its own hypothetical draft prefix without changing that state.
Delimiters must each be a single token; input validation rejects other parsers.
"""

import numpy as np
import torch

from vllm.config.reasoning import ReasoningConfig
from vllm.sampling_params import SamplingParams
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.buffer_utils import StagedWriteTensor


def initial_thinking_state(
    tokens: list[int], prompt_len: int, start: int, end: int
) -> tuple[int, int]:
    """Ignore completed historical turns, retain resumed generation's budget."""
    active, consumed = 0, 0
    for index, token in enumerate(tokens):
        if token == start:
            active = 1
        elif token == end:
            active = 0
            if index < prompt_len:
                consumed = 0
        elif active:
            consumed += 1
    return active, consumed


@triton.jit
def _advance(token, active, consumed, START: tl.constexpr, END: tl.constexpr):
    consumed += (active & (token != START) & (token != END)).to(tl.int32)
    active = tl.where(token == START, 1, tl.where(token == END, 0, active))
    return active, consumed


@triton.jit
def _commit(
    state, mapping, sampled, stride, counts, START: tl.constexpr, END: tl.constexpr
):
    row = tl.program_id(0)
    slot = tl.load(mapping + row)
    if slot < 0:
        return
    base = state + slot * 3
    budget = tl.load(base)
    if budget < 0:
        return
    active = tl.load(base + 1)
    consumed = tl.load(base + 2)
    n = tl.load(counts + row)
    for i in range(n):
        token = tl.load(sampled + row * stride + i)
        active, consumed = _advance(token, active, consumed, START, END)
    tl.store(base + 1, active)
    tl.store(base + 2, consumed)


@triton.jit
def _force_end(
    logits,
    stride,
    state,
    mapping,
    inputs,
    local_pos,
    VOCAB: tl.constexpr,
    START: tl.constexpr,
    END: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(mapping + row)
    if slot < 0:
        return
    base = state + slot * 3
    budget = tl.load(base)
    if budget < 0:
        return
    active = tl.load(base + 1)
    consumed = tl.load(base + 2)
    pos = tl.load(local_pos + row)
    # Input row zero is already committed. Rows 1..pos are draft tokens.
    for i in range(1, pos + 1):
        token = tl.load(inputs + row - pos + i)
        active, consumed = _advance(token, active, consumed, START, END)
    if active & (consumed >= budget):
        offsets = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        values = tl.where(offsets == END, 0.0, -float("inf"))
        tl.store(logits + row * stride + offsets, values, offsets < VOCAB)


class ThinkingBudgetState:
    def __init__(
        self,
        max_num_reqs: int,
        device: torch.device,
        reasoning_config: ReasoningConfig | None,
    ):
        starts = (
            reasoning_config.reasoning_start_token_ids if reasoning_config else None
        )
        ends = reasoning_config.reasoning_end_token_ids if reasoning_config else None
        self.supported = bool(starts and ends and len(starts) == len(ends) == 1)
        self.start = starts[0] if starts and self.supported else -1
        self.end = ends[0] if ends and self.supported else -1
        self.enabled = np.zeros(max_num_reqs, dtype=bool)
        self.state = StagedWriteTensor((max_num_reqs, 3), torch.int32, device)
        self.state.gpu[:, 0].fill_(-1)

    def add_request(
        self, slot: int, params: SamplingParams, tokens: list[int], prompt_len: int
    ) -> None:
        budget = params.thinking_token_budget
        self.enabled[slot] = budget is not None
        if budget is None:
            self.state.stage_write(slot, 0, [-1, 0, 0])
            return
        if not self.supported:
            raise ValueError("MRv2 thinking budgets require single-token delimiters")
        active, consumed = initial_thinking_state(
            tokens, prompt_len, self.start, self.end
        )
        self.state.stage_write(slot, 0, [budget, active, consumed])

    def has_requests(self, indices: np.ndarray) -> bool:
        return bool(np.any(self.enabled[indices]))

    def apply_staged_writes(self) -> None:
        self.state.apply_write()

    def apply(
        self,
        logits: torch.Tensor,
        mapping: torch.Tensor,
        indices: np.ndarray,
        inputs: torch.Tensor,
        local_pos: torch.Tensor,
    ) -> None:
        if not self.has_requests(indices):
            return
        _force_end[(logits.shape[0], triton.cdiv(logits.shape[1], 1024))](
            logits,
            logits.stride(0),
            self.state.gpu,
            mapping,
            inputs,
            local_pos,
            logits.shape[1],
            self.start,
            self.end,
            1024,
        )

    def commit(
        self, mapping: torch.Tensor, sampled: torch.Tensor, counts: torch.Tensor
    ) -> None:
        if not np.any(self.enabled):
            return
        _commit[(mapping.numel(),)](
            self.state.gpu,
            mapping,
            sampled,
            sampled.stride(0),
            counts,
            self.start,
            self.end,
            num_warps=1,
        )

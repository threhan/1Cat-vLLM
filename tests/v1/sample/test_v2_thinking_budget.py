# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.sample.thinking_budget import (
    ThinkingBudgetState,
    initial_thinking_state,
)
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample

START, END, WORD, ANSWER = 2, 3, 4, 5


@pytest.mark.parametrize(
    "tokens,prompt_len,expected",
    [
        ([START], 1, (1, 0)),
        ([START, WORD, END, WORD, START, WORD], 6, (1, 1)),
        ([START, WORD, END], 3, (0, 0)),
        ([START, WORD, END, START, WORD], 1, (1, 2)),
        ([START, WORD, WORD], 1, (1, 2)),
    ],
)
def test_initial_state(tokens, prompt_len, expected):
    assert initial_thinking_state(tokens, prompt_len, START, END) == expected


@pytest.fixture
def state():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    return ThinkingBudgetState(
        4,
        torch.device("cuda"),
        SimpleNamespace(
            reasoning_start_token_ids=[START],
            reasoning_end_token_ids=[END],
        ),
    )


def add(state, slot, budget, tokens=None, prompt_len=None):
    tokens = [START] if tokens is None else tokens
    state.add_request(
        slot,
        SamplingParams(thinking_token_budget=budget),
        tokens,
        len(tokens) if prompt_len is None else prompt_len,
    )
    state.apply_staged_writes()


def force(state, inputs, mapping=None, positions=None):
    n = len(inputs)
    mapping = [0] * n if mapping is None else mapping
    positions = list(range(n)) if positions is None else positions
    logits = torch.zeros(n, 32, device="cuda")
    state.apply(
        logits,
        torch.tensor(mapping, device="cuda"),
        np.array(sorted(set(mapping)), dtype=np.int32),
        torch.tensor(inputs, device="cuda"),
        torch.tensor(positions, device="cuda"),
    )
    return logits


@pytest.mark.parametrize("budget", [0, 1, 2, 3, 32768])
def test_expanded_draft_boundary(state, budget):
    add(state, 0, budget)
    before = state.state.gpu.clone()
    out = force(state, [START, WORD, WORD])
    expected = torch.zeros_like(out)
    for row in range(3):
        if row >= budget:
            expected[row].fill_(-float("inf"))
            expected[row, END] = 0
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(state.state.gpu, before)


def test_rejected_suffix_and_natural_close(state):
    add(state, 0, 1)
    # Only WORD is accepted; rejected END must not close persistent state.
    state.commit(
        torch.tensor([0], device="cuda"),
        torch.tensor([[WORD, END, ANSWER]], device="cuda"),
        torch.tensor([1], device="cuda"),
    )
    out = force(state, [WORD, END, ANSWER])
    assert out[0, END] == 0 and torch.isneginf(out[0, WORD])
    assert (out[1:] == 0).all()  # end draft allows answer rows
    state.commit(
        torch.tensor([0], device="cuda"),
        torch.tensor([[END, ANSWER]], device="cuda"),
        torch.tensor([2], device="cuda"),
    )
    assert (force(state, [ANSWER]) == 0).all()
    assert state.state.gpu[0].tolist() == [1, 0, 1]


def test_slots_disabled_resumption_and_zero_prefill_commit(state):
    add(state, 0, 0)
    add(state, 1, None)
    add(state, 2, 0, [START, END])  # thinking disabled template
    add(state, 3, 1, [START, WORD], prompt_len=1)  # resumed
    out = force(state, [START, START, END, WORD], [0, 1, 2, 3], [0] * 4)
    assert torch.isneginf(out[[0, 3], WORD]).all()
    assert (out[[1, 2]] == 0).all()
    before = state.state.gpu.clone()
    state.commit(
        torch.tensor([0, -1], device="cuda"),
        torch.tensor([[END], [END]], device="cuda"),
        torch.tensor([0, 1], device="cuda"),
    )
    torch.testing.assert_close(state.state.gpu, before)
    add(state, 0, None)  # reuse cancelled budgeted slot
    assert (force(state, [START]) == 0).all()
    add(state, 0, 3)
    assert state.state.gpu[0].tolist() == [3, 1, 0]


@pytest.mark.parametrize("temperature", [0.0, 0.7])
@pytest.mark.parametrize(
    "drafts,expected",
    [
        ([START, WORD, WORD], [WORD, END]),
        ([START, WORD, END], [WORD, END, ANSWER]),
    ],
)
def test_actual_rejection_sampler(state, temperature, drafts, expected):
    add(state, 0, 1)
    inputs = torch.tensor(drafts, device="cuda", dtype=torch.int64)
    mapping = torch.tensor([0], device="cuda", dtype=torch.int32)
    expanded = torch.zeros(3, device="cuda", dtype=torch.int32)
    local_pos = torch.arange(3, device="cuda", dtype=torch.int32)
    logits = torch.full((3, 32), -float("inf"), device="cuda")
    logits[:, WORD] = 0
    logits[2, WORD] = -float("inf")
    logits[2, ANSWER] = 0
    state.apply(logits, expanded, np.array([0]), inputs, local_pos)
    sampled, counts = rejection_sample(
        logits,
        None,
        inputs,
        torch.tensor([0, 3], device="cuda", dtype=torch.int32),
        local_pos,
        mapping,
        expanded,
        local_pos,
        torch.tensor([temperature] * 4, device="cuda"),
        torch.tensor([731] * 4, device="cuda", dtype=torch.int64),
        2,
        None,
    )
    assert counts.tolist() == [len(expected)]
    assert sampled[0, : len(expected)].tolist() == expected
    state.commit(mapping, sampled, counts)
    assert state.state.gpu[0].tolist() == [1, 0, 1]


def test_graph_replay_changes_budget_and_accepted_count(state):
    add(state, 0, 3)
    mapping = torch.tensor([0], device="cuda", dtype=torch.int32)
    inputs = torch.tensor([WORD], device="cuda")
    counts = torch.tensor([1], device="cuda", dtype=torch.int32)
    positions = torch.zeros(1, device="cuda", dtype=torch.int32)
    logits = torch.zeros(1, 32, device="cuda")

    def step():
        logits.zero_()
        state.apply(logits, mapping, np.array([0]), inputs, positions)
        state.commit(mapping, inputs.view(1, 1), counts)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step()
    torch.cuda.current_stream().wait_stream(stream)
    add(state, 0, 3)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    add(state, 0, 0)
    counts.zero_()
    graph.replay()
    assert torch.isneginf(logits[0, WORD]) and logits[0, END] == 0
    assert state.state.gpu[0].tolist() == [0, 1, 0]
    add(state, 0, 32768)
    counts.fill_(1)
    graph.replay()
    assert (logits == 0).all()
    assert state.state.gpu[0].tolist() == [32768, 1, 1]

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for 1214 storage, hash and PP boundary invariants."""

from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.model_executor.model_loader.gguf_adapters.deepseek_v41_1214 import Engram1214
from vllm.models.deepseek_v41.client_1214 import token_windows
from vllm.models.deepseek_v41.stage_1214 import receive, send


def test_windows():
    assert token_windows([2, 3, 4, -1, 8], 0, 2).tolist() == [
        [2, -1, -1, -1],
        [3, 2, -1, -1],
    ]
    assert token_windows([2, 3, 4, -1, 8], 3, 2).tolist() == [
        [-1, 4, 3, 2],
        [8, -1, 4, 3],
    ]
    with pytest.raises(ValueError):
        token_windows([0], 0, 2)


def test_hash_unsigned_and_barriers():
    rng = np.random.default_rng(1214)
    table = SimpleNamespace(
        layers=(1, 14),
        token_map=np.arange(100000),
        pad=2,
        mult=rng.integers(1, 2**48, size=(2, 4), dtype=np.uint64),
        primes=np.full((2, 3, 8), 16000057, dtype=np.int64),
        offsets=np.arange(48).reshape(2, 3, 8) * 16000057,
    )
    table.token_map[13] = -1
    tokens = np.array(
        [
            [99999, 70000, 86000, 45011],
            [50, 13, 123, 123],
            [50, -1, 42, -1],
            [-1, 85, 123, 42],
            [77, 8, 0, 41],
        ],
        dtype=np.int64,
    )
    for idx, layer in enumerate(table.layers):
        rows = Engram1214.indices(table, layer, tokens)
        assert np.array_equal(rows[1], rows[2])
        for seq, row in zip(tokens, rows):
            blocked = False
            expected = []
            value = 0
            for j, token in enumerate(seq):
                blocked = blocked or token < 0 or table.token_map[token] < 0
                token = table.pad if blocked else int(table.token_map[token])
                value ^= (token * int(table.mult[idx, j])) % (1 << 64)
                if j:
                    for head in range(8):
                        expected.append(
                            value % 16000057 + int(table.offsets[idx, j - 1, head])
                        )
            assert expected == row.tolist()


def test_transport():
    buf = BytesIO()
    state = dict(
        x=torch.randn(3, 4, 5120),
        pre=torch.randn(3, 4),
        rows=torch.randn(3, 640, dtype=torch.float16),
        sel=torch.arange(20).int(),
        image=torch.tensor([True, False, False]),
    )
    send(buf, state)
    buf.seek(0)
    result = receive(buf)
    for key, expected in state.items():
        torch.testing.assert_close(result[key], expected, rtol=0, atol=0)
    with pytest.raises(EOFError):
        receive(BytesIO(buf.getvalue()[:-1]))
    with pytest.raises(ValueError):
        receive(BytesIO(b'{"x":["float32",[1000000,1024]]}\n'))


def test_slot_isolation_and_speculative_rewind():
    from vllm.models.deepseek_v41.pipeline_1214 import Pipeline

    runner = Pipeline.__new__(Pipeline)
    runner.slots = 8
    runner.context = 215040
    runner.depth = np.zeros(8, dtype=np.int64)

    def run(slots, positions):
        return runner.validate(
            {"pos": torch.tensor(positions), "slots": torch.tensor(slots)}
        )

    assert run([0] * 6, list(range(6))) == (6, False)
    assert run([0, 4], [1, 0]) == (2, True)
    assert list(runner.depth) == [2, 0, 0, 0, 1, 0, 0, 0]
    for slots, positions in [
        ([1], [1]),
        ([0], [4]),
        ([4, 4], [0, 2]),
        ([0, 4, 4], [2, 1, 2]),
        ([8], [0]),
        ([4], [215040]),
    ]:
        with pytest.raises(ValueError):
            run(slots, positions)
    assert run([0], [0]) == (1, False)
    assert runner.depth[4] == 1


def test_draft_cooldown_and_reasoning_boundaries():
    from vllm.v1.executor.deepseek_1214 import Request

    r = Request(0, 1, [2], None, None)
    r.append(128821)
    assert r.thought == 2
    for rate in [4, 2, 1, 0, 0]:
        r.record_draft(rate)
    assert r.pause_until == 0
    r.record_draft(0)
    assert r.pause_until == len(r.tokens) + 24
    assert r.draft_history == []
    r.append(128822)
    assert r.thought is None
    other = Request(3, 1, [2], None, None)
    for _ in range(12):
        other.record_draft(2)
    assert other.pause_until == 0 and len(other.draft_history) == 6
    assert r.draft_history == []


def test_deepseek_prompt_opened_reasoning_counts():
    from vllm.reasoning.deepseek_v3_reasoning_parser import DeepSeekV3ReasoningParser

    tok = SimpleNamespace(get_vocab=lambda: {"<think>": 128821, "</think>": 128822})
    parser = DeepSeekV3ReasoningParser(tok, chat_template_kwargs={"thinking": True})
    assert (parser.start_token_id, parser.end_token_id) == (128821, 128822)
    assert parser.count_reasoning_tokens([7, 8, 9, 128822, 10]) == 3
    assert parser.count_reasoning_tokens([128821, 7, 8, 128822, 10]) == 2
    plain = DeepSeekV3ReasoningParser(
        tok, chat_template_kwargs={"thinking": True, "reasoning_effort": "none"}
    )
    assert plain.start_token_id is None and plain.end_token_id is None
    assert plain.count_reasoning_tokens([7, 8, 9]) == 0

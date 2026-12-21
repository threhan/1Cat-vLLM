# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""1214 private slot prefix ownership and scheduling."""

from types import SimpleNamespace as NS

import pytest

from vllm.v1.core.sched.prefix_1214 import PrivateKV, RequestStatus, SlotCache


def make(n=6000, name="a", salt=None):
    tokens = list(range(n))
    return NS(
        request_id=name,
        resumable=False,
        num_preemptions=0,
        skip_reading_prefix_cache=False,
        sampling_params=NS(prompt_logprobs=None),
        num_tokens=n,
        prompt_token_ids=tokens,
        all_token_ids=tokens,
        status=RequestStatus.FINISHED_STOPPED,
        num_computed_tokens=n - 1,
        num_in_flight_tokens=0,
        cache_salt=salt,
        lora_request=None,
        prompt_embeds=None,
        mm_features=[],
    )


def fill(c, r):
    c.claim(r, *c.find(r))
    c.release(r)


def test_tail_and_rewind():
    c = SlotCache(2, 5)
    fill(c, make())
    assert c.find(make()) == (0, 5984)
    assert c.find(make(7800)) == (0, 5984)
    r = make()
    r.prompt_token_ids[4037] = 77
    assert c.find(r) == (0, 4032)
    r.prompt_token_ids[1904] = 77
    assert c.find(r) == (None, 0)
    assert c.find(make(1)) == (None, 0)
    r = make()
    r.mm_features = [NS(mm_position=NS(offset=4223))]
    assert c.find(r) == (0, 4208)
    c.reset()
    assert c.find(r) == (None, 0)


def test_salt_and_live_slots():
    c = SlotCache(2, 5)
    fill(c, make(salt="s"))
    assert c.find(make()) == (None, 0)
    a = make(salt="s")
    c.claim(a, *c.find(a))
    b = make(name="b", salt="s")
    assert c.find(b) == (None, 0)
    c.claim(b, *c.find(b))
    assert len({row[0] for row in c.active.values()}) == 2
    with pytest.raises(RuntimeError):
        c.claim(make(name="c"), None, 0)
    c.release(a)
    assert c.find(make(salt="s")) == (0, 5984)


@pytest.mark.parametrize(
    "field,value",
    [
        ("num_in_flight_tokens", 1),
        ("status", RequestStatus.FINISHED_ABORTED),
        ("status", RequestStatus.FINISHED_ERROR),
        ("skip_reading_prefix_cache", True),
        ("num_preemptions", 1),
        ("prompt_embeds", True),
        ("resumable", True),
        ("lora_request", True),
    ],
)
def test_unsafe_finish(field, value):
    c = SlotCache(1, 5)
    r = make()
    setattr(r, field, value)
    fill(c, r)
    assert c.find(make()) == (None, 0)


def test_cap_and_image_boundary():
    c = SlotCache(1, 5)
    r = make(215040)
    r.mm_features = [NS(mm_position=NS(offset=212013))]
    fill(c, r)
    assert c.find(make(215040)) == (0, 212000)
    fill(c, make(212006))
    assert c.find(make(210002)) == (None, 0)
    assert c.find(make(212002)) == (0, 212000)
    r = make(212010)
    r.sampling_params.prompt_logprobs = 1
    assert c.find(r) == (None, 0)


def test_no_lease_if_pool_denies():
    inner = NS(
        get_computed_blocks=lambda r: ((), 0),
        allocate_slots=lambda *a, **k: None,
        log_stats=False,
    )
    kv = PrivateKV(inner, 1, 5)
    fill(kv.rows, make())
    r = make()
    _, hit = kv.get_computed_blocks(r)
    assert kv.allocate_slots(r, 16, num_new_computed_tokens=hit) is None
    assert kv.rows.find(r) == (0, 5984)
    inner.allocate_slots = lambda *a, **k: [1]
    kv.allocate_slots(r, 16, num_new_computed_tokens=hit)
    assert kv.rows.find(make()) == (None, 0)


def test_dynamic_backoff_and_probe():
    from vllm.v1.executor.deepseek_1214 import Request

    r = Request(0, 1, [7], None, None)
    for n in (5, 4, 5, 3, 5):
        r.record_draft(n, 5, True)
    assert r.width == 5 and not r.pause_until
    for _ in range(4):
        r.record_draft(2, 5, True)
    assert r.width == 2 and r.short_rounds == 0
    for n in (2, 1, 2, 2):
        r.record_draft(n, 2, True)
    assert r.width == 5 and r.short_rounds == 4
    for n in (1, 2, 0, 3):
        r.record_draft(n, 5, True)
    assert r.width == 5 and r.pause_until == 65 and r.pauses == 1
    r.tokens.extend([1] * 64)
    for _ in range(4):
        r.record_draft(0, 5, True)
    assert r.pause_until == 193 and r.pauses == 2
    with pytest.raises(ValueError):
        r.record_draft(3, 2, True)


def test_pipeline_bounds_and_order():
    import numpy as np
    import torch

    from vllm.models.deepseek_v41.pipeline_1214 import Pipeline

    p = Pipeline.__new__(Pipeline)
    p.engine = NS(adapter=True)
    p.slots = 8
    p.depth = np.zeros(8, dtype=np.int64)
    p.context = 215040
    p.stages = [0, 1, 2]
    trace = [[] for i in range(4)]

    def remote(req):
        trace[0].append(int(req["pos"][0]))
        return req["pos"]

    def stage(i, prior, stop, final):
        v = prior.result()
        trace[i + 1].append(int(v[0]))
        assert v[-1] + 1 == stop
        return v

    p._remote = remote
    p._stage_task = stage

    def batch(n=400):
        return {
            "windows": torch.zeros(n, 4, dtype=torch.long),
            "slots": torch.zeros(n, dtype=torch.long),
            "pos": torch.arange(n),
            "bulk": torch.tensor([128, 8]),
        }

    result = p.forward(batch())
    assert trace == [[0, 128, 256, 384]] * 4 and result.tolist() == list(
        range(384, 400)
    )
    assert p.depth[0] == 400
    for field, value in [
        ("pos", torch.zeros(400)),
        ("slots", torch.arange(400)),
        ("image", torch.tensor(1)),
        ("bulk", torch.tensor([128, 0])),
        ("bulk", torch.tensor([512, 8])),
        ("bulk", torch.tensor([64, 17])),
    ]:
        with pytest.raises(ValueError):
            p.forward({**batch(), field: value})
    with pytest.raises(ValueError):
        p.forward(batch(8193))


def test_index_reduce_cpu():
    import torch

    from vllm.models.deepseek_v41.pipeline_1214 import index_reduce

    scores = torch.linspace(-1, 2, 32 * 4097).reshape(1, 32, 4097).half()
    scale = torch.linspace(-0.2, 0.1, 32).view(1, -1)
    target = (scores.float().relu() * scale[:, :, None]).sum(1)
    assert torch.equal(index_reduce(scores, scale), target)


def test_old_speculative_high_water_mark():
    c = SlotCache(1, 5)
    fill(c, make(6001))
    r = make(2010)
    assert c.find(r) == (0, 2000)
    fill(c, r)
    assert c.find(make(1900)) == (None, 0)
    assert c.find(make(2008)) == (0, 2000)

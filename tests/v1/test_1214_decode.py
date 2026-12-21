# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mixed verification and prefix reuse on PP8."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from tests.v1.test_1214_sample import executor, request, step
from tests.v1.test_opt_1214 import fill, make
from vllm.v1.core.sched.prefix_1214 import SlotCache
from vllm.v1.executor.deepseek_1214 import token_windows


@pytest.mark.parametrize("pos", [0, 1, 2, 3, 4, 200000])
def test_lookbehind(pos):
    e = executor(request())
    r = e.requests["0"]
    r.tokens = list(range(pos + 1))
    proof = step({"0": 3}, {"0": [7, 8]})
    proof.scheduled_cached_reqs.num_computed_tokens = [pos]
    e._execute(proof)
    assert np.array_equal(
        e.calls[0]["windows"], token_windows(r.tokens + [7, 8], pos, 3)
    )


@pytest.mark.parametrize(
    "n", [17, 18, 19, 31, 32, 33, 127, 128, 129, 142, 8192, 89023, 215040]
)
def test_tail(n):
    cache = SlotCache(1, 5, exact=True)
    fill(cache, make(n))
    assert cache.find(make(n)) == (0, n - 1)
    changed = make(n)
    changed.prompt_token_ids[n - 2] = -6
    assert cache.find(changed) == ((0, n - 2) if n > 17 else (None, 0))
    changed = make(n)
    changed.prompt_token_ids[15] = 20
    assert cache.find(changed) == (None, 0)
    assert cache.find(make(n, salt="other")) == (None, 0)
    changed = make(n)
    changed.mm_features = [NS(mm_position=NS(offset=n - 1))]
    assert cache.find(changed) == (0, ((n - 1) // 16) * 16)


def test_rewind_and_unseen_tail():
    cache = SlotCache(1, 5, exact=True)
    r = make()
    r.num_computed_tokens = 5897
    fill(cache, r)
    assert cache.find(make()) == (0, 5897)
    assert cache.find(make(1807)) == (0, 1806)
    assert cache.find(make(1806)) == (None, 0)
    r = make(5900)
    cache.claim(r, *cache.find(r))
    assert cache.find(r) == (None, 0)
    r.num_in_flight_tokens = 1
    cache.release(r)
    assert cache.find(r) == (None, 0)


@pytest.mark.parametrize("meta", [None, (2, 141), (1, 140), (1, 141)])
def test_lease(meta):
    e = executor()
    e.free = {1}
    data = NS(
        prompt_token_ids=list(range(142)),
        num_computed_tokens=141,
        pp8_slot=1,
        pp8_exact_hit=meta,
        mm_features=[],
        sampling_params=NS(seed=None),
        req_id="test",
    )
    if meta != (1, 141):
        with pytest.raises(ValueError):
            e._add(data)
        assert e.free == {1}
    else:
        e._add(data)
        assert e.requests["test"].reused == 141

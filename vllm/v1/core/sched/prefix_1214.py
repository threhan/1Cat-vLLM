# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exclusive prefix leases for the single-process 1214 PP8 executor."""

import logging
import os
from dataclasses import dataclass

import numpy as np

from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import RequestStatus

logger = logging.getLogger(__name__)

# A hit must leave enough history for every target and draft attention ring,
# including speculative writes beyond the last accepted position.
REWIND = 4096
ALIGN = 16


@dataclass
class Saved:
    tokens: np.ndarray
    salt: str | None
    high: int


class SlotCache:
    """Single owner per physical row. Idle rows are evicted in LRU order."""

    def __init__(self, slots, lookahead, *, exact=False):
        self.exact = exact
        self.idle: dict[int, Saved | None] = dict.fromkeys(range(slots))
        self.active: dict[str, tuple[int, int, int]] = {}
        self.lookahead = lookahead

    @staticmethod
    def eligible(r):
        return (
            not r.skip_reading_prefix_cache
            and not r.resumable
            and not r.num_preemptions
            and r.prompt_embeds is None
            and r.lora_request is None
            and r.prompt_token_ids is not None
            and getattr(r.sampling_params, "prompt_logprobs", None) is None
        )

    @staticmethod
    def text_end(r):
        # A matching placeholder ID alone does not prove identical pixels.
        return min((f.mm_position.offset for f in r.mm_features), default=r.num_tokens)

    def find(self, r):
        if not self.eligible(r) or not self.idle:
            return None, 0
        limit = min(self.text_end(r), len(r.prompt_token_ids) - 1)
        if limit < ALIGN:
            return None, 0
        prompt = np.asarray(r.prompt_token_ids, dtype=np.int64)
        choice = None
        keep = 0
        for slot, e in self.idle.items():
            if e is None or e.salt != r.cache_salt:
                continue
            n = min(limit, len(e.tokens))
            if n <= keep or e.high - n > REWIND:
                continue
            mismatch = prompt[:n] != e.tokens[:n]
            if mismatch.any():
                n = int(mismatch.argmax())
            # Physical KV belongs exclusively to this slot. The V1 page
            # reservation stays block based. Only text may use a partial page,
            # and we must still compute at least the final prompt token.
            if not self.exact or r.mm_features or n < ALIGN:
                n = n // ALIGN * ALIGN
            if n > keep and e.high - n <= REWIND:
                choice, keep = slot, n
        return choice, keep

    def claim(self, r, slot, hit):
        if r.request_id in self.active or not self.idle:
            raise RuntimeError("No exclusive PP8 row")
        if slot is None:
            slot = next(
                (s for s, v in self.idle.items() if v is None), next(iter(self.idle))
            )
        e = self.idle.pop(slot)
        self.active[r.request_id] = (slot, hit, e.high if hit else 0)
        logger.info(
            "PP8_ADMIT id=%s slot=%d prompt=%d reused=%d fresh=%d",
            r.request_id,
            slot,
            r.num_tokens,
            hit,
            r.num_tokens - hit,
        )

    def release(self, r):
        item = self.active.pop(r.request_id, None)
        if item is None:
            return
        slot, _, old_high = item
        saved = None
        if (
            self.eligible(r)
            and not r.num_in_flight_tokens
            and r.status
            in (RequestStatus.FINISHED_STOPPED, RequestStatus.FINISHED_LENGTH_CAPPED)
        ):
            valid = min(self.text_end(r), r.num_computed_tokens, r.num_tokens)
            high = max(old_high, r.num_computed_tokens + self.lookahead)
            if valid >= ALIGN and high - valid <= REWIND:
                saved = Saved(
                    np.array(r.all_token_ids[:valid], dtype=np.int64, copy=True),
                    r.cache_salt,
                    high,
                )
        self.idle[slot] = saved

    def reset(self):
        self.idle = dict.fromkeys(self.idle)


class PrivateKV:
    """V1 owns logical page reservations. No page is shared across slots."""

    def __init__(self, manager, slots, lookahead, *, exact=False):
        self.inner = manager
        self.rows = SlotCache(slots, lookahead, exact=exact)
        self.pending = {}

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def get_computed_blocks(self, request):
        blocks, _ = self.inner.get_computed_blocks(request)
        slot, hit = self.rows.find(request)
        self.pending[request.request_id] = (slot, hit)
        return blocks, hit

    def allocate_slots(self, request, *args, **kwargs):
        r = self.inner.allocate_slots(request, *args, **kwargs)
        key = request.request_id
        if r is not None and key not in self.rows.active:
            slot, hit = self.pending.pop(key, (None, 0))
            if hit != kwargs.get("num_new_computed_tokens", 0):
                raise RuntimeError("Missed slot admission")
            self.rows.claim(request, slot, hit)
            if self.inner.log_stats:
                self.inner.prefix_cache_stats.record(
                    num_tokens=request.num_tokens,
                    num_hits=hit,
                    preempted=request.num_preemptions > 0,
                )
        return r

    def free(self, request):
        self.pending.pop(request.request_id, None)
        self.rows.release(request)
        return self.inner.free(request)

    def reset_prefix_cache(self):
        self.rows.reset()
        self.pending.clear()
        return self.inner.reset_prefix_cache()


class Prefix1214Scheduler(Scheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if (
            self.cache_config.enable_prefix_caching
            or self.connector is not None
            or self.scheduler_config.async_scheduling
            or self.cache_config.block_size != ALIGN
            or self.vllm_config.model_config.hf_config.model_type != "deepseek_v41"
            or self.parallel_config.world_size != 1
            or self.num_spec_tokens > 5
        ):
            raise ValueError("Private 1214 cache needs sync V1, BS16 and private KV")
        self.kv_cache_manager = PrivateKV(
            self.kv_cache_manager,
            self.scheduler_config.max_num_seqs,
            self.num_spec_tokens,
            exact=os.environ.get("ONECAT_1214_EXACT_PREFIX", "0") == "1",
        )

    def schedule(self):
        step = super().schedule()
        for r in step.scheduled_new_reqs:
            slot, hit, _ = self.kv_cache_manager.rows.active[r.req_id]
            if r.num_computed_tokens != hit:
                raise RuntimeError("PP8 cache mismatch")
            # Scheduler and local executor share the same Python object.
            r.pp8_slot = slot
            if hit % ALIGN:
                if not self.kv_cache_manager.rows.exact:
                    raise RuntimeError("Unaligned PP8 hit without exact prefix mode")
                r.pp8_exact_hit = (slot, hit)
        return step

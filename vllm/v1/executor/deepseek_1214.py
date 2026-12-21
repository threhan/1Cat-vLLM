# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in 1Cat V1 executor for the mixed GPU, full-layer 1214 pipeline.

The V1 scheduler owns request lifetime and logical admission blocks. Physical
KV lives on the stage GPUs, one slot per active request. Slot ownership must
not be shared via paged prefix caching. Unconstrained greedy requests can
receive exact argmax IDs instead of full vocabulary rows.
"""

import logging
import math
import os
import time
from concurrent.futures import Future
from dataclasses import dataclass, field

import numpy as np
import torch

from vllm.models.deepseek_v41.client_1214 import Client, token_windows
from vllm.v1.executor.abstract import Executor
from vllm.v1.kv_cache_interface import FullAttentionSpec
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput
from vllm.v1.sample.logits_processor import LogitsProcessors
from vllm.v1.sample.metadata import SamplingMetadata
from vllm.v1.sample.sampler import Sampler

logger = logging.getLogger(__name__)


def _warm_lengths(raw, limit):
    sizes = tuple(int(s) for s in raw.split(","))
    if (
        len(sizes) > 3
        or len(sizes) != len(set(sizes))
        or any(not 9 <= n <= min(limit, 48) for n in sizes)
    ):
        raise ValueError(
            "Expected up to three distinct PP8 prompt lengths from 9 to 48"
        )
    return sizes


@dataclass
class Request:
    slot: int
    prompt: int
    tokens: list
    params: object
    generator: torch.Generator | None
    images: dict = field(default_factory=dict)
    thought: int | None = None
    draft_history: list[int] = field(default_factory=list)
    pause_until: int = 0
    # None = untested, empty tuple = passed, nonempty = pending probe.
    multi_probe: tuple[int, ...] | None = None
    multi_blocked: bool = False
    reused: int = 0
    admitted: float = field(default_factory=time.monotonic)
    first: float = 0
    proposed: int = 0
    accepted: int = 0

    width: int = 5
    short_rounds: int = 0
    long_rounds: int = 0
    pauses: int = 0
    target_s: float = 0
    sample_s: float = 0
    draft_s: float = 0
    id_rows: int = 0
    logits_rows: int = 0

    def can_pick(self) -> bool:
        """Only when no later sampler or grammar needs the full vocabulary."""
        p = self.params
        return (
            p.temperature == 0
            and not p.frequency_penalty
            and not p.presence_penalty
            and p.repetition_penalty == 1
            and not p.bad_words_token_ids
            and not getattr(p, "bad_words", None)
            and not p.min_tokens
            and p.allowed_token_ids is None
            and not p.logit_bias
            and p.structured_outputs is None
            and p.logprobs is None
            and getattr(p, "prompt_logprobs", None) is None
            and getattr(p, "logprob_token_ids", None) is None
            and not getattr(p, "extra_args", None)
            and not getattr(p, "logits_processors", None)
            and not getattr(p, "min_p", 0)
            and getattr(p, "top_p", 1) == 1
            and getattr(p, "top_k", 0) in (-1, 0)
            and p.thinking_token_budget is None
        )

    def end_thought(self) -> bool:
        budget = self.params.thinking_token_budget
        return self.thought is not None and len(self.tokens) - self.thought >= min(
            98304, 98304 if budget is None else budget
        )

    def log_trace(self):
        # Batched RPCs count as elapsed time for each participating request.
        # Their timings cannot be summed across requests to estimate GPU time.
        logger.info(
            "PP8_TIMING slot=%d rpc_ms=%.3f target_ms=%.3f sample_ms=%.3f "
            "draft_ms=%.3f id_rows=%d logits_rows=%d",
            self.slot,
            (self.target_s + self.draft_s) * 1000,
            self.target_s * 1000,
            self.sample_s * 1000,
            self.draft_s * 1000,
            self.id_rows,
            self.logits_rows,
        )

    def record_draft(self, accepted, width=5, dynamic=False):
        if not 0 <= accepted <= width:
            raise ValueError("Invalid DSpark acceptance count")
        self.short_rounds += int(width == 2)
        self.long_rounds += int(width == 5)
        if dynamic:
            # Keep DSpark's full noncausal input. Only truncate the list
            # offered for verification. Use separate hysteresis for recovery.
            if width != self.width:
                self.draft_history.clear()
                return
            hist = self.draft_history
            hist.append(accepted)
            if len(hist) < 4:
                return
            score = sum(hist[-4:])
            if score <= (7 if width == 5 else 4):
                self.pauses += 1
                self.pause_until = len(self.tokens) + min(192, 64 * self.pauses)
                self.width = 5
            elif width == 5 and score <= 10 and max(hist[-4:]) <= 3:
                self.width = 2
            elif width == 2 and score >= 7:
                self.width = 5
            else:
                hist.pop(0)
                return
            hist.clear()
            return
        # High-entropy completions may cost more to verify than to decode.
        # Retry after a short cooldown when the rolling acceptance drops.
        self.draft_history.append(accepted)
        if len(self.draft_history) > 6:
            self.draft_history.pop(0)
        if len(self.draft_history) == 6 and sum(self.draft_history) < 8:
            self.pauses += 1
            self.pause_until = len(self.tokens) + 24
            self.draft_history.clear()

    def check_probe(self, token):
        if self.multi_probe:
            if token != self.multi_probe[0]:
                self.multi_blocked = True
                self.multi_probe = None
            else:
                self.multi_probe = self.multi_probe[1:]

    def append(self, token):
        if token == 128821:
            self.thought = len(self.tokens) + 1
        elif token == 128822:
            self.thought = None
        self.tokens.append(token)


class Deepseek1214Executor(Executor):
    def _init_executor(self):
        s = self.scheduler_config
        if (
            self.parallel_config.world_size != 1
            or self.cache_config.enable_prefix_caching
            or s.async_scheduling
            or self.model_config.hf_config.model_type != "deepseek_v41"
        ):
            raise ValueError(
                "1214 uses a single scheduler, native PP8 and private KV slots"
            )
        self.draft = self.speculative_config is not None
        if self.draft and (
            self.speculative_config.method != "dspark"
            or self.speculative_config.num_speculative_tokens != 5
        ):
            raise ValueError("1214 requires DSpark with 5 draft tokens")
        self.dynamic = os.environ.get("ONECAT_1214_DYNAMIC", "0") == "1"
        self.groups = os.environ.get("ONECAT_1214_GROUPS", "0") == "1"
        self.pick = os.environ.get("ONECAT_1214_PICK", "0") == "1"
        self.multi_draft = os.environ.get("ONECAT_1214_MULTI_DSPARK", "0") == "1"
        self.selective = os.environ.get("ONECAT_1214_SELECTIVE", "0") == "1"
        self.join_decode = os.environ.get("ONECAT_1214_JOIN_DECODE", "0") == "1"
        self.short = os.environ.get("ONECAT_1214_SHORT", "0") == "1"
        self.trace = os.environ.get("ONECAT_1214_TRACE", "0") == "1"
        self.chunk = int(os.environ.get("ONECAT_1214_CHUNK", "128"))
        self.depth = int(os.environ.get("ONECAT_1214_DEPTH", "8"))
        if self.chunk not in (64, 128, 192, 256) or not 1 <= self.depth <= 16:
            raise ValueError("Unsupported 1214 prefill plan")
        self.draft_ids = None
        self.slots = s.max_num_seqs
        self.limit = self.model_config.max_model_len
        self.requests = {}
        self.free = set(range(self.slots))
        self.pending = None
        self.dev = torch.device("cuda:0")
        self.sampler = Sampler()
        self.runner = Client(
            os.environ["ONECAT_DSV41_SOCKET"],
            self.slots,
            self.limit,
            draft=self.draft,
            fused=os.environ.get("ONECAT_1214_FUSED", "0") == "1",
        )

        warm = os.environ.get("ONECAT_1214_WARM_PROMPTS", "")
        if warm:
            sizes = _warm_lengths(warm, self.limit)
            if not int(os.environ.get("ONECAT_1214_PREFILL", "0")) & 2048:
                raise ValueError("PP8 short warmup requires short graphs")
            # Before admission all physical rows are idle. The first real
            # request starts at position zero and cannot lease these tokens.
            t = time.monotonic()
            for n in sizes:
                result = self.runner.call(
                    windows=token_windows([1024] * n, 0, n),
                    slots=np.zeros(n, dtype=np.int64),
                    pos=np.arange(n, dtype=np.int64),
                    pick=np.ones(1, np.int32),
                )
                if result["ids"].shape != (1,) or int(result["ids"][0]) < 0:
                    raise RuntimeError("PP8 short warmup failed")
            logger.info("PP8_WARM prompts=%s seconds=%.3f", sizes, time.monotonic() - t)

    def get_kv_cache_specs(self):
        # Each logical page models the largest 640-half compact bank on
        # a stage. Window rings and the second ratio-2 bank are preallocated.
        self.spec = FullAttentionSpec(
            block_size=self.cache_config.block_size,
            num_kv_heads=1,
            head_size=320,
            dtype=torch.float16,
        )
        return [{"stage_slots": self.spec}]

    def determine_available_memory(self):
        blocks = math.ceil(self.limit / self.spec.block_size) * self.slots + 1
        return [blocks * self.spec.page_size_bytes]

    def initialize_from_config(self, kv_cache_configs):
        if len(kv_cache_configs) != 1:
            raise ValueError("Expected one logical 1214 cache")

    def check_health(self):
        if self.runner.sock.fileno() < 0:
            raise RuntimeError("Closed 1214 runner")

    def shutdown(self):
        if getattr(self, "runner", None) is not None:
            self.runner.close()
            self.runner = None

    def collective_rpc(
        self, method, timeout=None, args=(), kwargs=None, non_block=False, **extra
    ):
        if method == "take_draft_token_ids":
            value, self.draft_ids = self.draft_ids, None
        elif method == "get_sm70_acceleration_report":
            value = {
                "executor": "Deepseek1214Executor",
                "pipeline_stages": 8,
                "weights": "GGUF",
                "kv_dtype": "float16",
            }
        elif method == "get_supported_tasks":
            value = ("generate",)
        elif method in (
            "reset_mm_cache",
            "reset_encoder_cache",
            "get_kv_connector_handshake_metadata",
            "execute_dummy_batch",
        ):
            value = None
        elif method == "execute_model":
            self._execute(args[0])
            value = None
        elif method == "sample_tokens":
            value = self._sample(args[0])
        else:
            raise NotImplementedError(f"1214 executor RPC: {method}")
        if not non_block:
            return [value]
        fut = Future()
        fut.set_result(value)
        return [fut]

    def _add(self, data):
        hit = data.num_computed_tokens
        slot = getattr(data, "pp8_slot", None)
        if (
            data.prompt_token_ids is None
            or not 0 <= hit < len(data.prompt_token_ids)
            or (hit and slot is None)
            or (
                hit % 16
                and (
                    hit < 16
                    or data.mm_features
                    or getattr(data, "pp8_exact_hit", None) != (slot, hit)
                )
            )
        ):
            raise ValueError("Unsafe PP8 prefix metadata")
        if slot is None:
            slot = min(self.free)
        if slot not in self.free:
            raise RuntimeError("Overlapping PP8 slot lease")
        self.free.remove(slot)
        ids = list(data.prompt_token_ids)
        params = data.sampling_params
        gen = None
        if params.seed is not None:
            gen = torch.Generator(device=self.dev).manual_seed(params.seed)
        req = Request(slot, len(ids), ids, params, gen, reused=hit)
        if ids and ids[-1] == 128821:
            req.thought = len(ids)
        for f in data.mm_features:
            if f.modality != "image" or f.data is None:
                raise ValueError("1214 requires image patches")
            started = time.monotonic() if self.trace else 0
            span = self.runner.call(
                pixel_patches=f.data["pixel_patches"].data,
                vit_grid=f.data["vit_grid"].data,
            )["span"]
            if self.trace:
                req.target_s += time.monotonic() - started
            offset = f.mm_position.offset
            if span.shape != (f.mm_position.length, 5120):
                raise ValueError("Visual placeholder length does not match span")
            req.images[offset] = span
            ids[offset : offset + len(span)] = [-1] * len(span)
        self.requests[data.req_id] = req

    def _query(self, items, proposals=None, *, allow_pick=True):
        slots = []
        positions = []
        windows = []
        spans = []
        grouped = bool(proposals) and len(items) > 1
        for name, left, n in items:
            req = self.requests[name]
            slots.extend([req.slot] * n)
            positions.extend(range(left, left + n))
            token_ids = req.tokens
            if proposals:
                # Only the anchor and its three predecessors feed the engrams.
                start = max(0, left - 3)
                draft = proposals.get(name, []) if grouped else proposals
                if n != 1 + len(draft):
                    raise ValueError("Inconsistent PP8 verification count")
                token_ids = token_ids[start:] + draft
                windows.append(token_windows(token_ids, left - start, n))
            else:
                windows.append(token_windows(token_ids, left, n))
            for start, features in sorted(req.images.items()):
                lo = max(start, left)
                hi = min(start + len(features), left + n)
                if hi > lo:
                    spans.append(features[lo - start : hi - start])
        context = np.concatenate(windows)
        data = dict(windows=context, slots=np.array(slots), pos=np.array(positions))
        if grouped:
            widths = [n for _, _, n in items]
            tail = widths.count(1)
            if tail:
                if (
                    not getattr(self, "join_decode", False)
                    or tail == len(widths)
                    or widths[-tail:] != [1] * tail
                ):
                    raise ValueError("Invalid decoder suffix")
                data["decode_tail"] = np.array([tail], dtype=np.int64)
                widths = widths[:-tail]
            data["verify_parts"] = np.array(widths, dtype=np.int64)
        elif proposals:
            data["verify"] = np.ones(1, np.int32)
        if spans:
            data.update(image=context[:, 0] < 0, vision=torch.cat(spans))
        if (
            not proposals
            and not spans
            and len(items) == 1
            and len(positions) > self.chunk
        ):
            data["bulk"] = np.array([self.chunk, self.depth], dtype=np.int64)
        if not grouped and len(items) > 1 and any(n > 1 for _, _, n in items):
            if spans or proposals:
                raise ValueError("Unsupported grouped batch")
            data["bulk"] = np.array([self.chunk, self.depth], dtype=np.int64)
            data["parts"] = np.array([n for _, _, n in items], dtype=np.int64)
        pick = (
            self.pick
            and allow_pick
            and all(self.requests[key].can_pick() for key, _, _ in items)
        )
        if grouped and (spans or not pick):
            raise ValueError("Invalid PP8 verification group")
        if pick:
            data["pick"] = np.ones(1, np.int32)
        started = time.monotonic() if self.trace else 0
        result = self.runner.call(**data)
        rows = len(positions) if proposals else len(items)
        if self.trace:
            elapsed = time.monotonic() - started
            for key, _, n in items:
                r = self.requests[key]
                r.target_s += elapsed
                if "ids" in result:
                    r.id_rows += n if proposals else 1
                else:
                    r.logits_rows += n if proposals else 1
        if "ids" in result:
            ids = result["ids"]
            if not pick or ids.shape != (rows,) or ids.dtype != torch.int64:
                raise ValueError("Invalid PP8 greedy response")
            return ids
        if grouped:
            raise ValueError("Missing PP8 grouped greedy result")
        return result["logits"]

    def _execute(self, step):
        for key in step.finished_req_ids:
            req = self.requests.pop(key, None)
            if req is not None:
                self.free.add(req.slot)
                elapsed = time.monotonic() - req.admitted
                if self.trace:
                    req.log_trace()
                logger.info(
                    "PP8_RELEASE slot=%d prompt=%d cached=%d output=%d "
                    "proposed=%d "
                    "accepted=%d rounds5=%d rounds2=%d pauses=%d observed_s=%.3f",
                    req.slot,
                    req.prompt,
                    req.reused,
                    len(req.tokens) - req.prompt,
                    req.proposed,
                    req.accepted,
                    req.long_rounds,
                    req.short_rounds,
                    req.pauses,
                    elapsed,
                )
        for new in step.scheduled_new_reqs:
            self._add(new)
        cached = step.scheduled_cached_reqs
        positions = dict(zip(cached.req_ids, cached.num_computed_tokens))
        positions.update(
            (r.req_id, r.num_computed_tokens) for r in step.scheduled_new_reqs
        )
        batches = []
        decode = []
        verify = {}
        for key, n in step.num_scheduled_tokens.items():
            left = positions.get(key, 0)
            req = self.requests[key]
            drafts = step.scheduled_spec_decode_tokens.get(key)
            if drafts:
                if left != len(req.tokens) - 1 or n != 1 + len(drafts):
                    raise ValueError("Inconsistent DSpark scheduling")
                verify[key] = list(drafts)
                batches.append([(key, left, n)])
                continue
            if not (n > 0 and left + n <= len(req.tokens)):
                raise ValueError("1214 scheduler history mismatch")
            if n == 1 and left >= req.prompt - 1:
                decode.append((key, left, n))
            else:
                # Keep image replacement on the original stage path.
                stride = 128 if req.images else 8192
                for i in range(0, n, stride):
                    batches.append([(key, left + i, min(stride, n - i))])
        if (
            getattr(self, "groups", False)
            and len(batches) > 1
            and not verify
            and all(
                len(b) == 1 and not self.requests[b[0][0]].images and b[0][2] > 1
                for b in batches
            )
            and sum(b[0][2] for b in batches) <= 8192
        ):
            batches = [[b[0] for b in batches]]
        if decode:
            batches.append(decode)
        names = list(step.num_scheduled_tokens)
        logits = {}
        # Grammar masks arrive only at sample time. If a structured request
        # or a logprob request shares this step, keep the V1 full-row path
        # for every batch (logprobs are assembled across the entire step).
        allow_pick = (
            self.pick
            and not getattr(step, "has_structured_output_requests", False)
            and not getattr(step, "pending_structured_output_tokens", False)
            and all(self.requests[k].can_pick() for k in names)
        )
        if (
            getattr(self, "multi_draft", False)
            and allow_pick
            and 2 <= len(verify) <= 8
            and all(
                len(v) in (2, 5) and not self.requests[k].images
                for k, v in verify.items()
            )
        ):
            # Split per-slot verification from ordinary decode, never pass a
            # single proposal list to more than one request.
            selected = [b[0] for b in batches if b[0][0] in verify]
            batches = [selected] + [b for b in batches if b[0][0] not in verify]
        # Preserve the shape of the ordinary decode group, even at width one.
        # Only a pure verify + decode step is eligible. Projection order and
        # per-request output lengths remain those of the original two calls.
        if (
            getattr(self, "join_decode", False)
            and getattr(self, "multi_draft", False)
            and allow_pick
            and verify
            and decode
            and len(batches) == 2
            and len(names) == len(verify) + len(decode) <= 8
            and len(batches[0]) == len(verify)
            and batches[-1] is decode
            and all(len(v) in (2, 5) for v in verify.values())
            and all(not self.requests[k].images for k in names)
        ):
            batches = [batches[0] + decode]
        if self.trace and (verify or len(names) > 1):
            logger.info(
                "PP8_BATCH active=%d verify=%d rpc=%d slots=%s lengths=%s",
                len(names),
                len(verify),
                len(batches),
                [[self.requests[key].slot for key, _, _ in group] for group in batches],
                [[n for _, _, n in group] for group in batches],
            )
        for batch in batches:
            if len(batch) > 1 and batch[0][0] in verify:
                result = self._query(batch, verify, allow_pick=allow_pick)
                for (key, _, _), part in zip(
                    batch, result.split([n for _, _, n in batch]), strict=True
                ):
                    logits[key] = part
                continue
            proposed = verify.get(batch[0][0])
            result = self._query(batch, proposed, allow_pick=allow_pick)
            if proposed:
                logits[batch[0][0]] = result
                continue
            for row, (key, left, n) in enumerate(batch):
                r = self.requests[key]
                if n > 128 and left + n < r.prompt:
                    elapsed = time.monotonic() - r.admitted
                    logger.info(
                        "PP8_PREFILL slot=%d done=%d total=%d cached=%d "
                        "elapsed_s=%.2f fresh_tps=%.2f",
                        r.slot,
                        left + n,
                        r.prompt,
                        r.reused,
                        elapsed,
                        (left + n - r.reused) / max(elapsed, 0.001),
                    )
                if left + n == len(r.tokens):
                    logits[key] = result[row : row + 1]
        self.pending = (names, logits, verify)

    def _draw(self, r, logits, mask, max_probs):
        p = r.params
        if logits.ndim == 0:
            if mask is not None or max_probs is not None or not r.can_pick():
                raise ValueError("Unsafe PP8 greedy response")
            # Re-evaluate at every accepted draft row. A preceding row may
            # itself have opened a thought or crossed the hard budget.
            if r.end_thought():
                return 128822, None
            value = int(logits)
            if value < 0:
                raise ValueError("No finite token candidates")
            return value, None
        outputs = r.tokens[r.prompt :]
        if mask is not None:
            keep = np.unpackbits(mask.view(np.uint8), bitorder="little")[: len(logits)]
            logits.masked_fill_(~torch.from_numpy(keep.astype(bool)), -torch.inf)
        if p.allowed_token_ids is not None:
            selected = logits[p.allowed_token_ids]
            logits.fill_(-torch.inf)
            logits[p.allowed_token_ids] = selected
        if p.logit_bias:
            for k, bias in p.logit_bias.items():
                logits[int(k)] += bias
        if len(outputs) < p.min_tokens:
            logits[list(p.all_stop_token_ids)] = -torch.inf
        if r.end_thought():
            logits.fill_(-torch.inf)
            logits[128822] = 0
        if not torch.isfinite(logits).any() or torch.isnan(logits).any():
            raise ValueError("No finite token candidates")
        if p.temperature == 0 and not any(
            (
                p.frequency_penalty,
                p.presence_penalty,
                p.repetition_penalty != 1,
                p.bad_words_token_ids,
                max_probs is not None,
            )
        ):
            return int(logits.argmax()), None

        def scalar(x, dtype=torch.float32):
            return torch.tensor([x], device=self.dev, dtype=dtype)

        if p.min_p > 0 and p.temperature > 0:
            logits.masked_fill_(logits < logits.max() + math.log(p.min_p), -torch.inf)
        penalties = bool(
            p.frequency_penalty or p.presence_penalty or p.repetition_penalty != 1
        )
        prompt = None
        if penalties:
            prompt = torch.tensor(
                [[t for t in r.tokens[: r.prompt] if t >= 0]],
                dtype=torch.long,
                device=self.dev,
            )
        meta = SamplingMetadata(
            temperature=scalar(p.temperature),
            all_greedy=p.temperature == 0,
            all_random=p.temperature > 0,
            top_p=scalar(p.top_p) if p.top_p < 1 else None,
            top_k=scalar(p.top_k, torch.int32) if p.top_k > 0 else None,
            generators={0: r.generator} if r.generator is not None else {},
            max_num_logprobs=max_probs,
            no_penalties=not penalties,
            prompt_token_ids=prompt,
            frequency_penalties=scalar(p.frequency_penalty),
            presence_penalties=scalar(p.presence_penalty),
            repetition_penalties=scalar(p.repetition_penalty),
            output_token_ids=[outputs],
            allowed_token_ids_mask=None,
            bad_words_token_ids={0: p.bad_words_token_ids}
            if p.bad_words_token_ids
            else {},
            logitsprocs=LogitsProcessors(),
        )
        out = self.sampler(logits[None].to(self.dev), meta)
        return int(out.sampled_token_ids[0, 0]), out.logprobs_tensors

    def _multi_targets(self, names, targets):
        """Return ordered proposal slots and the subset reserved for probing."""
        selective = getattr(self, "selective", False)
        if not selective and len(targets) != len(names):
            return [], set()
        probes = set()
        selected = []
        for key in targets:
            r = self.requests[key]
            # An empty tuple proves the three shadow tokens already matched.
            # None still requires a probe, unless a prior mismatch blocked it.
            if r.multi_blocked or r.multi_probe:
                if not selective:
                    return [], set()
                continue
            if r.multi_probe is None:
                remaining = r.params.max_tokens
                if remaining is not None:
                    remaining -= len(r.tokens) - r.prompt
                if (
                    r.width != 5
                    or (remaining is not None and remaining < 24)
                    or self.limit - len(r.tokens) < 24
                ):
                    if not selective:
                        return [], set()
                    continue
                probes.add(key)
            selected.append(key)
        if probes and not selective:
            # The original policy probes newcomers before resuming the group.
            selected = [k for k in selected if k in probes]
        return selected, probes

    def _sample(self, grammar):
        names, logits, verify = self.pending
        self.pending = None
        masks = (
            {}
            if grammar is None
            else dict(
                zip(grammar.structured_output_request_ids, grammar.grammar_bitmask)
            )
        )
        sampled = []
        info = []
        sizes = [self.requests[k].params.logprobs for k in logits]
        max_probs = max((n for n in sizes if n is not None), default=None)
        cumulative = [0]
        targets = []
        multi = (
            getattr(self, "multi_draft", False)
            and self.pick
            and 2 <= len(names) <= 8
            and len(logits) == len(names)
            and not masks
            and all(
                self.requests[k].can_pick() and not self.requests[k].images
                for k in names
            )
        )
        for key in names:
            if key not in logits:
                sampled.append([])
            else:
                req = self.requests[key]
                started = time.monotonic() if self.trace else 0
                accepted = []
                proposals = verify.get(key, [])
                # Sample the target at every visited prefix. Discard everything
                # after the first mismatch, including speculative ring entries.
                for n, row in enumerate(logits[key]):
                    token, logs = self._draw(req, row, masks.get(key), max_probs)
                    req.check_probe(token)
                    req.append(token)
                    accepted.append(token)
                    if logs is not None:
                        info.append(logs)
                    if (
                        n == len(proposals)
                        or token != proposals[n]
                        or token in req.params.all_stop_token_ids
                    ):
                        break
                if proposals:
                    req.record_draft(len(accepted) - 1, len(proposals), self.dynamic)
                    req.proposed += len(proposals)
                    req.accepted += len(accepted) - 1
                if self.trace:
                    req.sample_s += time.monotonic() - started
                if not req.first:
                    req.first = time.monotonic()
                    logger.info(
                        "PP8_FIRST slot=%d prompt=%d cached=%d fresh=%d prefill_s=%.4f",
                        req.slot,
                        req.prompt,
                        req.reused,
                        req.prompt - req.reused,
                        req.first - req.admitted,
                    )
                sampled.append(accepted)
                p = req.params
                if (
                    self.draft
                    and len(req.tokens) >= req.pause_until
                    and (len(names) == 1 or multi)
                    and p.structured_outputs is None
                    and p.logprobs is None
                    and key not in masks
                    and token not in p.all_stop_token_ids
                    and len(req.tokens) + 5 < self.limit
                    and (
                        p.max_tokens is None
                        or len(req.tokens) - req.prompt + 5 < p.max_tokens
                    )
                ):
                    targets.append(key)
            cumulative.append(cumulative[-1] + len(sampled[-1]))
        probes = set()
        if multi:
            targets, probes = self._multi_targets(names, targets)
            if self.trace:
                logger.info(
                    "PP8_SELECT active=%d shadow=%d dispatch=%d blocked=%d",
                    len(names),
                    len(probes),
                    len(targets) - len(probes),
                    sum(self.requests[k].multi_blocked for k in names),
                )
        ready = []
        if targets:
            rows = [
                [
                    self.requests[k].slot,
                    len(self.requests[k].tokens) - 1,
                    self.requests[k].tokens[-1],
                ]
                for k in targets
            ]
            if self.short:
                for row, key in zip(rows, targets):
                    row.append(self.requests[key].width)
            started = time.monotonic() if self.trace else 0
            draft = self.runner.call(propose=np.array(rows, dtype=np.int64))
            if self.trace:
                elapsed = time.monotonic() - started
                for key in targets:
                    self.requests[key].draft_s += elapsed
            if (
                draft["drafts"].shape != (len(targets), 5)
                or draft["drafts"].dtype != torch.int64
            ):
                raise ValueError("Invalid PP8 draft rows")
            # One proposal RPC can contain both shadow and verified slots.
            # Filter keys and rows together so a shadow cannot shift another
            # request's draft, even when the scheduler reorders the slots.
            for key, row in zip(targets, draft["drafts"].tolist(), strict=True):
                if key in probes:
                    self.requests[key].multi_probe = tuple(row[:3])
                else:
                    ready.append((key, row[: self.requests[key].width]))
        if ready:
            self.draft_ids = DraftTokenIds(
                req_ids=[key for key, _ in ready],
                draft_token_ids=[row for _, row in ready],
            )
        else:
            self.draft_ids = None
        output = ModelRunnerOutput(
            req_ids=names,
            req_id_to_index={k: i for i, k in enumerate(names)},
            sampled_token_ids=sampled,
        )
        if info:
            from vllm.v1.outputs import LogprobsTensors

            output.logprobs = LogprobsTensors(
                *[torch.cat([entry[i] for entry in info]) for i in range(3)]
            ).tolists(cumulative)
        return output

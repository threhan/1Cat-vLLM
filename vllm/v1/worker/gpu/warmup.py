# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import time
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from vllm import PoolingParams, SamplingParams
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.sched.output import (
    CachedRequestData,
    GrammarOutput,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    CrossAttentionSpec,
    KpoolTailSpec,
    KVCacheSpec,
    MambaSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.request import Request
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

logger = init_logger(__name__)


def _kernel_prefill_warmup_token_counts(
    model_runner: GPUModelRunner,
    default_prompt_len: int,
) -> tuple[int, ...]:
    """Collect per-request prefill sizes advertised by active kernel owners."""
    max_tokens = min(
        model_runner.scheduler_config.max_num_batched_tokens,
        model_runner.max_model_len,
    )
    token_counts = {default_prompt_len}
    static_context = model_runner.compilation_config.static_forward_context
    for layer in static_context.values():
        for token_count in getattr(layer, "kernel_warmup_prefill_token_counts", ()):
            if (
                isinstance(token_count, int)
                and not isinstance(token_count, bool)
                and default_prompt_len < token_count <= max_tokens
            ):
                token_counts.add(token_count)
    return tuple(sorted(token_counts))


def _reserved_block_count(
    num_tokens: int,
    kv_cache_spec: KVCacheSpec,
    *,
    num_lookahead_tokens: int,
    max_model_len: int,
    max_encoder_len: int,
    dcp_size: int = 1,
) -> int:
    """Match the scheduler's block reservation in hand-built warmup batches."""
    if isinstance(kv_cache_spec, UniformTypeKVCacheSpecs):
        specs = tuple(kv_cache_spec.kv_cache_specs.values())
        assert specs
        kv_cache_spec = specs[0]
    # The scheduler keeps one block per request for both ring buffers
    # (KpoolTailManager for the kpool tail). Sized by tokens, a small kpool
    # tail ring (8 slots for GLM-5.3 at num_speculative_tokens <= 4) took 129
    # blocks of a 130-block pool and pushed later groups past its end.
    if isinstance(kv_cache_spec, (CircularBufferSpec, KpoolTailSpec)):
        return 1
    block_size = kv_cache_spec.global_block_size(dcp_size)
    if isinstance(kv_cache_spec, CrossAttentionSpec):
        return cdiv(max_encoder_len, block_size)
    num_speculative_blocks = 0
    if isinstance(kv_cache_spec, MambaSpec):
        num_speculative_blocks = kv_cache_spec.num_speculative_blocks
        if kv_cache_spec.mamba_cache_mode == "align":
            return cdiv(num_tokens, block_size) + num_speculative_blocks
    num_tokens = min(num_tokens + num_lookahead_tokens, max_model_len)
    return cdiv(num_tokens, block_size) + num_speculative_blocks


def _warmup_block_counter(
    model_runner: GPUModelRunner,
) -> Callable[[int, KVCacheSpec], int]:
    dcp_size = getattr(model_runner, "dcp_size", 1)

    def block_count(num_tokens: int, kv_cache_spec: KVCacheSpec) -> int:
        return _reserved_block_count(
            num_tokens,
            kv_cache_spec,
            num_lookahead_tokens=model_runner.vllm_config.num_lookahead_tokens,
            max_model_len=model_runner.max_model_len,
            max_encoder_len=getattr(model_runner.model_state, "max_encoder_len", 0),
            dcp_size=dcp_size,
        )

    return block_count


def _mtp_tail_warmup_profiles(
    max_num_reqs: int, num_spec_steps: int
) -> tuple[tuple[int, ...], ...]:
    """Bounded single/double-tail shapes; request order is canonicalized by V2."""
    if not 1 <= num_spec_steps <= 4:
        raise ValueError("MTP tail warmup supports 1 to 4 speculative tokens")
    max_num_reqs = min(max_num_reqs, 8)
    normal_query_len = num_spec_steps + 1
    profiles = []
    for num_reqs in range(1, max_num_reqs + 1):
        for tail_len in range(1, normal_query_len):
            profiles.append((tail_len,) + (normal_query_len,) * (num_reqs - 1))
        if num_reqs >= 2:
            for first in range(1, normal_query_len):
                for second in range(first, normal_query_len):
                    profiles.append(
                        (first, second) + (normal_query_len,) * (num_reqs - 2)
                    )
    return tuple(profiles)


def _warmup_mtp_tail_shapes(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
) -> None:
    """Compile truncated verification shapes against the allocated, real KV cache.

    Opt-in because the bounded profile set can add minutes to a cold startup.
    Only the target runner participates; draft/PLE workers must not enter a
    target PP-group collective. Errors propagate and fail startup: trying to
    continue or drain an incomplete distributed forward could deadlock.
    """
    config = model_runner.vllm_config
    additional_config = config.additional_config
    if (
        not isinstance(additional_config, dict)
        or not additional_config.get("mtp_tail_warmup", False)
        or getattr(config, "is_speculative_draft", False)
    ):
        return
    if model_runner.is_pooling_model:
        raise ValueError("MTP tail warmup requires a generative target runner")
    spec_config = model_runner.speculative_config
    if spec_config is None or spec_config.method != "mtp":
        raise ValueError("MTP tail warmup requires method='mtp'")
    num_spec_steps = model_runner.num_speculative_steps
    # Validate before entering any collective. The target config is common to
    # all PP ranks; capacity below is deliberately reduced across local KV specs.
    _mtp_tail_warmup_profiles(0, num_spec_steps)
    normal_query_len = num_spec_steps + 1
    prompt_len = normal_query_len + 1
    if model_runner.max_model_len < prompt_len + normal_query_len:
        return

    from vllm.distributed.parallel_state import get_pp_group

    pp = get_pp_group()
    feedback_depth = config.max_concurrent_batches if pp.world_size > 1 else 1
    kv_cache_groups = model_runner.kv_cache_config.kv_cache_groups
    kv_cache_specs = [group.kv_cache_spec for group in kv_cache_groups]
    block_count = _warmup_block_counter(model_runner)
    prefill_counts = [block_count(prompt_len, spec) for spec in kv_cache_specs]
    decode_counts = [
        block_count(prompt_len + normal_query_len, spec) for spec in kv_cache_specs
    ]
    decode_deltas = [d - p for d, p in zip(decode_counts, prefill_counts)]
    max_blocks_per_req = sum(decode_counts)
    capacity = min(
        8,
        model_runner.scheduler_config.max_num_seqs,
        model_runner.scheduler_config.max_num_batched_tokens // prompt_len,
    )
    if max_blocks_per_req:
        capacity = min(
            capacity,
            (model_runner.kv_cache_config.num_blocks - 1) // max_blocks_per_req,
        )
    kv_config = model_runner.kv_cache_config
    state_blocks = getattr(kv_config, "device_state_blocks", 0) or 0
    state_group_ids = frozenset(getattr(kv_config, "device_state_group_ids", ()) or ())
    if state_blocks:
        state_per_req = sum(
            n for g, n in enumerate(decode_counts) if g in state_group_ids
        )
        history_per_req = sum(
            n for g, n in enumerate(decode_counts) if g not in state_group_ids
        )
        if state_per_req:
            capacity = min(capacity, (state_blocks - 1) // state_per_req)
        if history_per_req:
            capacity = min(
                capacity, (kv_config.num_blocks - state_blocks) // history_per_req
            )
    # PP stages can have different projected KV groups. Every rank must execute
    # the same profiles/call sequence, including under a small KV budget.
    if pp.world_size > 1:
        capacity_tensor = torch.tensor(capacity, dtype=torch.int64, device="cpu")
        torch.distributed.all_reduce(
            capacity_tensor, op=torch.distributed.ReduceOp.MIN, group=pp.cpu_group
        )
        capacity = int(capacity_tensor.item())
    profiles = _mtp_tail_warmup_profiles(capacity, num_spec_steps)
    if not profiles:
        if pp.is_first_rank:
            logger.warning("MTP tail warmup skipped: insufficient batch/KV capacity")
        return

    def drain(num_slots: int) -> None:
        # Real empty executes advance PP feedback and apply deferred Mamba
        # commits. Never increment a CPU step counter or resize the PP ring.
        for _ in range(num_slots):
            worker_execute_model(SchedulerOutput.make_empty())

    # Earlier warmup profiles may have freed requests with pending PP packets.
    # Consume them under the existing generation mask before reusing blocks.
    drain(feedback_depth)
    torch.accelerator.synchronize()
    started = time.perf_counter()
    if pp.is_first_rank:
        logger.info(
            "MTP tail warmup starting: profiles=%d capacity=%d feedback_depth=%d",
            len(profiles),
            capacity,
            feedback_depth,
        )
    prompt_token_ids = list(range(prompt_len))
    sampling_params = SamplingParams.for_sampler_warmup()
    sampling_params.max_tokens = 2 * normal_query_len + 2
    sampling_params.ignore_eos = True

    for profile_idx, query_lengths in enumerate(profiles):
        num_reqs = len(query_lengths)
        req_ids = [f"_warmup_mtp_tail_{profile_idx}_{i}_" for i in range(num_reqs)]
        next_block_id = max(1, state_blocks)
        next_state_id = 1  # Block zero belongs to padding/null slots.

        def alloc_blocks(num_blocks: int, group_id: int) -> list[int]:
            nonlocal next_block_id, next_state_id
            if state_blocks and group_id in state_group_ids:
                block_ids = list(range(next_state_id, next_state_id + num_blocks))
                next_state_id += num_blocks
                assert next_state_id <= state_blocks
                return block_ids
            block_ids = list(range(next_block_id, next_block_id + num_blocks))
            next_block_id += num_blocks
            assert next_block_id <= kv_config.num_blocks
            return block_ids

        prefill = SchedulerOutput.make_empty()
        prefill.scheduled_new_reqs = [
            NewRequestData.from_request(
                Request(req_id, prompt_token_ids, sampling_params, None),
                block_ids=tuple(
                    alloc_blocks(n, g) for g, n in enumerate(prefill_counts)
                ),
                prefill_token_ids=prompt_token_ids,
            )
            for req_id in req_ids
        ]
        prefill.num_scheduled_tokens = dict.fromkeys(req_ids, prompt_len)
        prefill.total_num_scheduled_tokens = num_reqs * prompt_len
        prefill.num_common_prefix_blocks = [0] * len(kv_cache_groups)
        worker_execute_model(prefill)
        worker_sample_tokens(None)

        # The decode must see the prefill's sampled token and MTP proposal on
        # every rank. D-1 intervening slots put its execute at prefill_step + D.
        drain(feedback_depth - 1)
        cached = CachedRequestData.make_empty()
        cached.req_ids = req_ids
        cached.num_computed_tokens = [prompt_len] * num_reqs
        cached.num_output_tokens = [1] * num_reqs
        cached.new_block_ids = [
            tuple(alloc_blocks(n, g) for g, n in enumerate(decode_deltas))
            if any(decode_deltas)
            else None
            for _ in req_ids
        ]
        decode = SchedulerOutput.make_empty()
        decode.scheduled_cached_reqs = cached
        decode.num_scheduled_tokens = dict(zip(req_ids, query_lengths))
        decode.scheduled_spec_decode_tokens = {
            req_id: [0] * (query_len - 1)
            for req_id, query_len in zip(req_ids, query_lengths)
            if query_len > 1
        }
        decode.total_num_scheduled_tokens = sum(query_lengths)
        decode.num_common_prefix_blocks = [0] * len(kv_cache_groups)
        worker_execute_model(decode)
        worker_sample_tokens(None)

        # Keep each request's index/generation and block ownership alive until
        # delayed feedback/state commits finish. Reclaim through the normal
        # runner path, which also removes sampler/model/PLE request state.
        drain(feedback_depth)
        cleanup = SchedulerOutput.make_empty()
        cleanup.finished_req_ids = set(req_ids)
        if getattr(kv_config, "needs_kv_cache_zeroing", False):
            cleanup.new_block_ids_to_zero = list(range(1, next_state_id)) + list(
                range(max(1, state_blocks), next_block_id)
            )
        worker_execute_model(cleanup)
        torch.accelerator.synchronize()
        if pp.is_first_rank:
            logger.info(
                "MTP tail warmup complete: profile=%d/%d query_lengths=%s "
                "elapsed=%.2fs",
                profile_idx + 1,
                len(profiles),
                query_lengths,
                time.perf_counter() - started,
            )


def _warmup_cycle(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
    tag: str,
    num_reqs: int,
    prompt_len: int,
    sampling_params: SamplingParams | None,
    pooling_params: PoolingParams | None,
    block_count: Callable[[int, KVCacheSpec], int],
    kv_cache_specs: list[KVCacheSpec],
    *,
    with_grammar: bool,
    admit_prefill: bool = False,
) -> None:
    """Prefill ``num_reqs`` requests, run one decode step, then finish them.

    With ``admit_prefill`` the decode step also prefills one new request, the
    mixed step a request arriving beside running ones produces.
    """
    num_spec_steps = model_runner.num_speculative_steps
    num_kv_cache_groups = len(kv_cache_specs)
    prompt_token_ids = list(range(prompt_len))
    decode_len = prompt_len + 1 + num_spec_steps
    prefill_block_counts = [block_count(prompt_len, spec) for spec in kv_cache_specs]
    decode_block_counts = [block_count(decode_len, spec) for spec in kv_cache_specs]
    decode_block_deltas = [
        d - p for d, p in zip(decode_block_counts, prefill_block_counts)
    ]
    req_ids = [f"_warmup_{tag}_{i}_" for i in range(num_reqs)]
    # A bounded state pool backs state groups with only IDs below
    # ``device_state_blocks``; history groups use the IDs above it (#1490).
    kv_cache_config = model_runner.kv_cache_config
    state_blocks = getattr(kv_cache_config, "device_state_blocks", 0) or 0
    state_group_ids = frozenset(
        getattr(kv_cache_config, "device_state_group_ids", ()) or ()
    )
    next_block_id = max(1, state_blocks)
    next_state_id = 0

    def _alloc_blocks(num_blocks: int, group_id: int) -> list[int]:
        nonlocal next_block_id, next_state_id
        if state_blocks and group_id in state_group_ids:
            # Warmup contents are discarded, so state IDs may repeat once the
            # range is used up; they must only stay inside the state tensors.
            ids = [
                1 + (next_state_id + i) % (state_blocks - 1) for i in range(num_blocks)
            ]
            next_state_id += num_blocks
            return ids
        ids = list(range(next_block_id, next_block_id := next_block_id + num_blocks))
        # Out-of-pool IDs index past the end of the KV tensors and surface as
        # an illegal memory access on some pipeline stage, not as an error.
        assert next_block_id <= kv_cache_config.num_blocks, (
            f"warmup needs block id {next_block_id - 1}, the KV pool has "
            f"{kv_cache_config.num_blocks} blocks"
        )
        return ids

    def _new_requests(ids: list[str]) -> list[NewRequestData]:
        return [
            NewRequestData.from_request(
                Request(req_id, prompt_token_ids, sampling_params, pooling_params),
                block_ids=tuple(
                    _alloc_blocks(n, g) for g, n in enumerate(prefill_block_counts)
                ),
                prefill_token_ids=prompt_token_ids,
            )
            for req_id in ids
        ]

    prefill_output = SchedulerOutput.make_empty()
    prefill_output.scheduled_new_reqs = _new_requests(req_ids)
    prefill_output.num_scheduled_tokens = {rid: prompt_len for rid in req_ids}
    prefill_output.total_num_scheduled_tokens = prompt_len * num_reqs
    prefill_output.num_common_prefix_blocks = [0] * num_kv_cache_groups
    worker_execute_model(prefill_output)

    finished = set(req_ids)
    if not model_runner.is_pooling_model:
        grammar_output = None
        if with_grammar and model_runner.is_last_pp_rank:
            # Exercise the structured-output bitmask once; extra
            # operator profiles only need the model path.
            vocab_size = model_runner.model_config.get_vocab_size()
            bitmask_width = (vocab_size + 31) // 32
            grammar_bitmask = np.full(
                (len(req_ids), bitmask_width),
                fill_value=-1,
                dtype=np.int32,
            )
            grammar_output = GrammarOutput(
                structured_output_request_ids=req_ids,
                grammar_bitmask=grammar_bitmask,
            )
        worker_sample_tokens(grammar_output)

        cached_req_data = CachedRequestData.make_empty()
        cached_req_data.req_ids = list(req_ids)
        cached_req_data.num_computed_tokens = [prompt_len] * num_reqs
        cached_req_data.num_output_tokens = [1] * num_reqs
        new_block = any(decode_block_deltas)
        cached_req_data.new_block_ids = [
            (
                tuple(_alloc_blocks(n, g) for g, n in enumerate(decode_block_deltas))
                if new_block
                else None
            )
            for _ in range(num_reqs)
        ]

        decode_output = SchedulerOutput.make_empty()
        decode_output.scheduled_cached_reqs = cached_req_data
        decode_output.num_scheduled_tokens = {
            req_id: 1 + num_spec_steps for req_id in req_ids
        }
        if num_spec_steps > 0:
            decode_output.scheduled_spec_decode_tokens = {
                req_id: [0] * num_spec_steps for req_id in req_ids
            }
        if admit_prefill:
            arriving = f"_warmup_{tag}_new_"
            decode_output.scheduled_new_reqs = _new_requests([arriving])
            decode_output.num_scheduled_tokens[arriving] = prompt_len
            finished.add(arriving)
        decode_output.total_num_scheduled_tokens = sum(
            decode_output.num_scheduled_tokens.values()
        )
        decode_output.num_common_prefix_blocks = [0] * num_kv_cache_groups

        worker_execute_model(decode_output)
        worker_sample_tokens(None)

    cleanup_output = SchedulerOutput.make_empty()
    cleanup_output.finished_req_ids = finished
    if getattr(kv_cache_config, "needs_kv_cache_zeroing", False):
        touched_end = min(next_block_id, kv_cache_config.num_blocks)
        state_end = min(state_blocks, 1 + next_state_id) if next_state_id > 0 else 1
        dirty_ids = list(range(1, state_end)) + list(
            range(max(1, state_blocks), touched_end)
        )
        if dirty_ids:
            cleanup_output.new_block_ids_to_zero = dirty_ids
    worker_execute_model(cleanup_output)


@torch.inference_mode()
def warmup_kernels(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
) -> None:
    """Run two execute_model + sample_tokens iterations to JIT compile
    triton kernels. We must call the provided worker's execute_model for
    pipeline parallel coordination.

    The first iteration simulates a prefill with requests of
    2 + num_spec_steps prompt tokens each. The second iteration simulates
    a decode step with all requests generating 1 + num_spec_steps tokens.
    """
    num_spec_steps = model_runner.num_speculative_steps
    # Use 1 + num_spec_steps + 1 tokens so the prefill batch's per-request
    # query length exceeds decode_query_len (= 1 + num_spec_steps), preventing
    # it from being misclassified as a uniform decode batch.
    default_prompt_len = 2 + num_spec_steps
    prompt_lengths = _kernel_prefill_warmup_token_counts(
        model_runner, default_prompt_len
    )
    if not model_runner.is_pooling_model:
        # A full prefill chunk: long-row kernel variants and Triton's
        # divisible-by-16 specializations that the short prompts never reach.
        full_chunk = min(
            model_runner.scheduler_config.max_num_batched_tokens,
            model_runner.max_model_len - 1 - num_spec_steps,
        )
        extra_lengths = [full_chunk]
        if (
            num_spec_steps > 0
            and default_prompt_len < 16
            and model_runner.max_model_len - 1 - num_spec_steps >= 16
        ):
            extra_lengths.append(16)
        prompt_lengths = tuple(
            sorted(
                {
                    *prompt_lengths,
                    *(n for n in extra_lengths if n > default_prompt_len),
                }
            )
        )

    kv_cache_groups = model_runner.kv_cache_config.kv_cache_groups
    block_count = _warmup_block_counter(model_runner)
    kv_cache_specs = [group.kv_cache_spec for group in kv_cache_groups]

    # SamplingParams exercising all sampling features.
    if model_runner.is_pooling_model:
        sampling_params = profile_sampling_params = None
        pooling_params = PoolingParams()
    else:
        sampling_params = SamplingParams.for_sampler_warmup()
        # The larger prefill profiles (kernel-advertised sizes, a full chunk)
        # warm the model's kernels; the default batch already exercises prompt
        # logprobs. There they would build FP32 logits for every prompt token
        # (605 MiB for a 1024-token chunk of a 154,880-token vocabulary), which
        # the allocator keeps reserved on the last pipeline rank.
        profile_sampling_params = SamplingParams.for_sampler_warmup(
            prompt_logprobs=None
        )
        pooling_params = None

    # Disable KV connector for all warmup runs. Kernel-advertised profiles run
    # with one request so adding an operator does not silently multiply startup
    # work by max_num_seqs.
    model_runner.kv_connector.set_disabled(True)
    kv_cache_config = model_runner.kv_cache_config
    state_blocks = getattr(kv_cache_config, "device_state_blocks", 0) or 0
    state_group_ids = frozenset(
        getattr(kv_cache_config, "device_state_group_ids", ()) or ()
    )
    avail_history_blocks = max(1, kv_cache_config.num_blocks - max(1, state_blocks))
    try:
        num_reqs = 0
        default_history_blocks_per_req = 1
        for profile_idx, prompt_len in enumerate(prompt_lengths):
            history_blocks_per_req = sum(
                block_count(prompt_len + 1 + num_spec_steps, spec)
                for gid, spec in enumerate(kv_cache_specs)
                if not (state_blocks and gid in state_group_ids)
            )
            max_blocks_per_req = max(1, history_blocks_per_req)
            profile_reqs = min(
                model_runner.scheduler_config.max_num_seqs,
                model_runner.scheduler_config.max_num_batched_tokens
                // max(prompt_len, 1 + num_spec_steps),
                # Reserve block 0 / device state pool and ensure enough history blocks.
                max(
                    1,
                    avail_history_blocks // max_blocks_per_req,
                ),
            )
            if profile_idx:
                profile_reqs = min(profile_reqs, 1)
            else:
                num_reqs = profile_reqs
                default_history_blocks_per_req = max_blocks_per_req
            if profile_reqs <= 0:
                continue
            _warmup_cycle(
                model_runner,
                worker_execute_model,
                worker_sample_tokens,
                f"{profile_idx}",
                profile_reqs,
                prompt_len,
                profile_sampling_params if profile_idx else sampling_params,
                pooling_params,
                block_count,
                kv_cache_specs,
                with_grammar=profile_idx == 0,
            )
        if not model_runner.is_pooling_model:
            # Several kernels specialize on the request count, and a step that
            # admits a prefill beside decoding requests takes its own route.
            # Without this, the first batch at each concurrency compiles them
            # while serving it (about 1 s of TTFT per new shape).
            for count in range(num_reqs - 1, 0, -1):
                for mixed in (False, True):
                    if (
                        mixed
                        and (count + 1) * default_history_blocks_per_req
                        > avail_history_blocks
                    ):
                        continue
                    _warmup_cycle(
                        model_runner,
                        worker_execute_model,
                        worker_sample_tokens,
                        f"c{count}{'m' if mixed else 'd'}",
                        count,
                        default_prompt_len,
                        profile_sampling_params,
                        pooling_params,
                        block_count,
                        kv_cache_specs,
                        with_grammar=False,
                        admit_prefill=mixed,
                    )
            # Pre-compile greedy verification/argmax and top-p-only sampling
            # (top_k=0, top_p<1) Triton specializations so the first real user
            # request never incurs a multi-second JIT latency spike.
            extra_sampler_profiles: list[tuple[str, int, SamplingParams]] = [
                ("greedy1", 1, SamplingParams(temperature=0.0)),
                ("topp1", 1, SamplingParams(temperature=0.6, top_p=0.95, top_k=0)),
            ]
            if num_reqs >= 2:
                extra_sampler_profiles.append(
                    (
                        "topp2",
                        2,
                        SamplingParams(temperature=0.6, top_p=0.95, top_k=0),
                    )
                )
            for tag, count, sp in extra_sampler_profiles:
                if count * default_history_blocks_per_req > avail_history_blocks:
                    continue
                _warmup_cycle(
                    model_runner,
                    worker_execute_model,
                    worker_sample_tokens,
                    tag,
                    count,
                    default_prompt_len,
                    sp,
                    pooling_params,
                    block_count,
                    kv_cache_specs,
                    with_grammar=False,
                    admit_prefill=False,
                )
        _warmup_mtp_tail_shapes(
            model_runner, worker_execute_model, worker_sample_tokens
        )
    finally:
        model_runner.kv_connector.set_disabled(False)
    torch.accelerator.synchronize()
    if torch.accelerator.is_available():
        torch.accelerator.empty_cache()

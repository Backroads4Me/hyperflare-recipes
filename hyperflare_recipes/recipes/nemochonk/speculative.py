# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""NemoChonk prefill, decode, and single-layer MTP speculative execution graphs.

Maps Helios ``BatchInputs`` and ``PreparedBatch`` metadata onto NemoChonk's
caller-owned ``StepMetadata`` buffers, runs ``PreparedNemoChonkDecoder`` and
``PreparedNemoChonkMtp``, and commits accepted Gated DeltaProduct (GDP)
recurrent and convolution states after speculative verification.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.draft_sampling import PreparedDraftDistribution
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.paged_batch import Metadata, PreparedBatch
from hyperflare_recipes.components.speculation import (
    DRAFT_RNG_DOMAIN,
    PreparedSpeculativeCommit,
    PreparedSpeculativeDistributions,
    PreparedStochasticVerification,
    SpeculativeRngState,
)
from ignition.components.sampling import PreparedSampling
from ignition.components.state import gather_rows, save_hidden
from ignition.preparation.triton import launch_triton, prepare_triton

try:
    from ignition.components.grammar_delivery import (
        publish_single_token_grammar_proposals as _publish_single_token_grammar_proposals,
    )
except ModuleNotFoundError:
    _publish_single_token_grammar_proposals = None

from .config import PAGE_TOKENS
from .decoder import DecoderScratch, PreparedNemoChonkDecoder, StepMetadata
from .mtp import MtpScratch, PreparedNemoChonkMtp
from .pool import ContinuationPool
from .weights import ModelWeights

_COMMIT_BLOCK_BYTES = 4096
_MAX_GRID_Y = 65_535


def gdp_state_span_bytes(pool: ContinuationPool) -> int:
    """Return the contiguous byte extent ``[0, gdp_bytes)`` covering all GDP regions.

    ``continuation_layout`` places every ``layer{i}.recurrent`` and
    ``layer{i}.convolution`` region at the beginning of each continuation row,
    ahead of attention partial pages, draft trailing pages, ``last_hidden``,
    and ``consumed_tokens``.
    """
    gdp_regions = [
        region
        for region in pool.layout.regions
        if region.name.endswith((".recurrent", ".convolution"))
    ]
    if not gdp_regions:
        return 0
    gdp_end = max(region.offset + region.nbytes for region in gdp_regions)
    for region in pool.layout.regions:
        if not region.name.endswith((".recurrent", ".convolution")) and region.offset < gdp_end:
            raise ValueError(
                f"non-GDP continuation region {region.name!r} overlaps GDP span [0, {gdp_end})"
            )
    return gdp_end


@triton.jit
def _commit_gdp_state_rows_kernel(
    Backing,
    StateRows,
    Slots,
    Counts,
    ROW_BYTES: tl.constexpr,
    GDP_BYTES: tl.constexpr,
    CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Copy accepted GDP step state ``request_state_rows[slot, c - 1]`` into live row ``[slot, 0]``.

    Rows with ``count <= 1`` skip the copy because step 0 writes directly into
    the live continuation row during verification.
    """
    row = tl.program_id(0).to(tl.int64)
    count = tl.load(Counts + row).to(tl.int64)
    if count <= 1:
        return
    slot = tl.load(Slots + row).to(tl.int64)
    if slot < 0 or slot >= CAPACITY:
        return
    dst_row = tl.load(StateRows + slot * 8).to(tl.int64)
    src_row = tl.load(StateRows + slot * 8 + (count - 1)).to(tl.int64)
    if dst_row <= 0 or src_row <= 0 or dst_row == src_row:
        return
    step = tl.num_programs(1) * BLOCK
    for offset in range(tl.program_id(1) * BLOCK, GDP_BYTES, step):
        cols = offset + tl.arange(0, BLOCK)
        mask = cols < GDP_BYTES
        val = tl.load(Backing + src_row * ROW_BYTES + cols, mask=mask, other=0)
        tl.store(Backing + dst_row * ROW_BYTES + cols, val, mask=mask)


class PreparedGdpStateCommit:
    """Zero-allocation CUDA-graph commit of accepted GDP recurrent and conv1d states."""

    def __init__(self, pool: ContinuationPool, state_rows: torch.Tensor, batch: int) -> None:
        self.backing = pool.reserved_backing
        self.state_rows = state_rows
        self.row_bytes = pool.layout.row_bytes
        self.gdp_bytes = gdp_state_span_bytes(pool)
        self.capacity = state_rows.shape[0]
        self.batch = batch
        self._kernel = None
        if self.gdp_bytes > 0:
            device = self.backing.device
            dummy_slots = torch.zeros(batch, dtype=torch.int64, device=device)
            dummy_counts = torch.zeros(batch, dtype=torch.int32, device=device)
            tiles = triton.cdiv(self.gdp_bytes, _COMMIT_BLOCK_BYTES)
            self.grid = (batch, min(tiles, _MAX_GRID_Y), 1)
            self._compiled = prepare_triton(
                _commit_gdp_state_rows_kernel,
                (
                    self.backing,
                    self.state_rows,
                    dummy_slots,
                    dummy_counts,
                    self.row_bytes,
                    self.gdp_bytes,
                    self.capacity,
                    _COMMIT_BLOCK_BYTES,
                ),
                self.grid,
                num_warps=4,
            ).compiled

    def __call__(self, slots: torch.Tensor, counts: torch.Tensor) -> None:
        if self.gdp_bytes == 0:
            return
        launch_triton(
            _commit_gdp_state_rows_kernel,
            self._compiled,
            (
                self.backing,
                self.state_rows,
                slots,
                counts,
                self.row_bytes,
                self.gdp_bytes,
                self.capacity,
                _COMMIT_BLOCK_BYTES,
            ),
            self.grid,
            num_warps=4,
        )


def compute_slot_mapping(
    block_table: torch.Tensor,
    requests: torch.Tensor,
    positions: torch.Tensor,
    *,
    page_tokens: int = PAGE_TOKENS,
) -> torch.Tensor:
    """Compute physical KV/index slot indices ``page * page_tokens + offset`` (``-1`` for padding)."""
    blocks = block_table.shape[1]
    valid_req = (requests >= 0) & (requests < block_table.shape[0])
    valid_pos = (positions >= 0) & (positions < blocks * page_tokens)
    live = valid_req & valid_pos
    safe_req = requests.long().clamp(0, max(0, block_table.shape[0] - 1))
    safe_pos = positions.long().clamp(0, max(0, blocks * page_tokens - 1))
    logical_page = safe_pos // page_tokens
    phys_page = block_table[safe_req, logical_page].to(torch.int64)
    slot = phys_page * page_tokens + (safe_pos % page_tokens)
    return torch.where(live & (phys_page >= 0), slot, -1).to(torch.int32)


def allocate_step_metadata(
    rows: int,
    batch: int,
    blocks: int,
    device: torch.device,
    *,
    is_prefill: bool,
    steps_per_req: int = 1,
) -> StepMetadata:
    """Allocate caller-owned CUDA ``StepMetadata`` buffers for one prepared decoder graph."""
    if is_prefill:
        gdp_cu_seqlens = torch.zeros(batch + 1, dtype=torch.int32, device=device)
        gdp_has_initial_state = torch.zeros(batch, dtype=torch.bool, device=device)
        gdp_init_indices = torch.zeros(batch, dtype=torch.int32, device=device)
        gdp_out_indices = None
        gdp_step_indices = None
    else:
        gdp_cu_seqlens = None
        gdp_has_initial_state = None
        gdp_init_indices = torch.full((batch,), -1, dtype=torch.int32, device=device)
        if steps_per_req > 1:
            gdp_out_indices = None
            gdp_step_indices = torch.full(
                (batch, steps_per_req), -1, dtype=torch.int32, device=device
            )
        else:
            gdp_out_indices = torch.full((batch,), -1, dtype=torch.int32, device=device)
            gdp_step_indices = None
    return StepMetadata(
        slot_mapping=torch.full((rows,), -1, dtype=torch.int32, device=device),
        block_table=torch.full((batch, blocks), -1, dtype=torch.int32, device=device),
        requests=torch.full((rows,), -1, dtype=torch.int32, device=device),
        positions=torch.full((rows,), -1, dtype=torch.int32, device=device),
        seq_lens=torch.zeros(batch, dtype=torch.int32, device=device),
        gdp_init_indices=gdp_init_indices,
        gdp_out_indices=gdp_out_indices,
        gdp_step_indices=gdp_step_indices,
        gdp_cu_seqlens=gdp_cu_seqlens,
        gdp_has_initial_state=gdp_has_initial_state,
        is_padding=torch.ones(rows, dtype=torch.bool, device=device),
    )


def populate_step_metadata_from_batch(
    step: StepMetadata,
    batch_meta: Metadata,
    *,
    is_prefill: bool,
    page_tokens: int = PAGE_TOKENS,
) -> None:
    """Update bound ``StepMetadata`` buffers in-place from a ``PreparedBatch`` ``Metadata``."""
    step.block_table.copy_(batch_meta.page_table)
    pos_i32 = batch_meta.positions.to(torch.int32)
    live = batch_meta.positions >= 0
    req_i32 = torch.where(live, batch_meta.requests.to(torch.int32), -1)
    step.positions.copy_(pos_i32)
    step.requests.copy_(req_i32)
    step.is_padding.copy_(~live)
    step.slot_mapping.copy_(
        compute_slot_mapping(batch_meta.page_table, req_i32, pos_i32, page_tokens=page_tokens)
    )
    active_seq = batch_meta.lengths > 0
    seq_lens = torch.where(active_seq, batch_meta.starts + batch_meta.lengths, 0).to(torch.int32)
    step.seq_lens.copy_(seq_lens)
    state_i32 = batch_meta.state_rows.to(torch.int32)
    if is_prefill:
        # Prefill uses null row 0 for inactive chunks so cuDNN never indexes a negative slot,
        # while cu_seqlens=[0, 0] suppresses conv1d and recurrent state updates.
        step.gdp_init_indices.copy_(torch.where(active_seq, state_i32, 0))
        step.gdp_cu_seqlens.copy_(batch_meta.query_start_loc)
        step.gdp_has_initial_state.copy_(batch_meta.starts > 0)
    else:
        init_idx = torch.where(active_seq, state_i32, -1)
        step.gdp_init_indices.copy_(init_idx)
        if step.gdp_out_indices is not None:
            step.gdp_out_indices.copy_(init_idx)


def _lookup_embeddings(tok_embeddings: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
    """Gather token embeddings from GPU or Grace mapped-host ``tok_embeddings``."""
    safe_ids = token_ids.long().clamp(0, tok_embeddings.shape[0] - 1)
    return tok_embeddings.index_select(0, safe_ids)


class _PreparedMtpStepBuffers:
    """Caller-owned CUDA metadata buffers bound into one ``PreparedNemoChonkMtp`` instance."""

    def __init__(self, rows: int, batch: int, blocks: int, device: torch.device) -> None:
        self.slot_mapping = torch.full((rows,), -1, dtype=torch.int32, device=device)
        self.block_table = torch.full((batch, blocks), -1, dtype=torch.int32, device=device)
        self.requests = torch.full((rows,), -1, dtype=torch.int32, device=device)
        self.positions = torch.full((rows,), -1, dtype=torch.int32, device=device)
        self.seq_lens = torch.zeros(batch, dtype=torch.int32, device=device)
        self.is_padding = torch.ones(rows, dtype=torch.bool, device=device)


class PreparedNemoChonkPrefillAbsorb:
    """Absorb prompt ``(token_{p+1}, h_p)`` pairs into NemoChonk's MTP draft KV and index caches."""

    def __init__(
        self,
        weights: ModelWeights,
        pool: ContinuationPool,
        decoder_scratch: DecoderScratch,
        mtp_scratch: MtpScratch,
        draft_tables: torch.Tensor,
        *,
        capacity: int,
        max_seq_len: int,
        use_inline_csf: bool = True,
        use_fused_finalize: bool = True,
    ) -> None:
        device = pool.backing.device
        blocks = draft_tables.shape[1]
        self.weights = weights
        self.draft_tables = draft_tables
        self.capacity = capacity
        self.meta = _PreparedMtpStepBuffers(capacity, 1, blocks, device)
        self.mtp = PreparedNemoChonkMtp(
            weights,
            pool,
            decoder_scratch,
            mtp_scratch,
            slot_mapping=self.meta.slot_mapping,
            block_table=self.meta.block_table,
            requests=self.meta.requests,
            positions=self.meta.positions,
            seq_lens=self.meta.seq_lens,
            is_padding=self.meta.is_padding,
            next_n=capacity,
            max_seq_len=max_seq_len,
            use_inline_csf=use_inline_csf,
            use_fused_finalize=use_fused_finalize,
        )

    def __call__(
        self,
        slot: torch.Tensor,
        before: torch.Tensor,
        previous: torch.Tensor,
        batch_meta: Metadata,
        trunk_hidden: torch.Tensor,
    ) -> None:
        device = slot.device
        length = batch_meta.lengths[0].long()
        skip = (before[0] == 0).long()
        draft_length = (length - skip).clamp_min(0)
        start_pos = (before[0] - 1).clamp_min(0)
        rows = torch.arange(self.capacity, device=device)
        active = rows < draft_length
        indices = (rows + skip).clamp_max(self.capacity - 1)
        token_ids = torch.where(active, batch_meta.token_ids[indices], 0)
        hidden = trunk_hidden[(indices - 1).clamp_min(0)]
        hidden = torch.where(((rows == 0) & (before[0] > 0))[:, None], previous, hidden)
        hidden = hidden.masked_fill(~active[:, None], 0)

        pages = self.draft_tables[slot]
        pos = torch.where(active, start_pos + rows, -1).to(torch.int32)
        req = torch.where(active, 0, -1).to(torch.int32)
        seq_len = torch.where(draft_length > 0, start_pos + draft_length, 0).to(torch.int32)

        self.meta.block_table.copy_(pages)
        self.meta.positions.copy_(pos)
        self.meta.requests.copy_(req)
        self.meta.is_padding.copy_(~active)
        self.meta.seq_lens.copy_(seq_len.reshape(1))
        self.meta.slot_mapping.copy_(
            compute_slot_mapping(pages, req, pos, page_tokens=PAGE_TOKENS)
        )
        embeddings = _lookup_embeddings(self.weights.tok_embeddings, token_ids)
        self.mtp(embeddings, hidden, cache_only=True)


class PreparedNemoChonkGeneration:
    """Single-GPU NemoChonk prefill, terminal prefill, scored prefill, or decode forward."""

    def __init__(
        self,
        weights: ModelWeights,
        pool: ContinuationPool,
        decoder: PreparedNemoChonkDecoder,
        step_metadata: StepMetadata,
        batch: PreparedBatch,
        completion,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        *,
        session,
        name: str,
        sample: bool = True,
        scoring=None,
        absorb: PreparedNemoChonkPrefillAbsorb | None = None,
    ) -> None:
        self.weights = weights
        self.pool = pool
        self.decoder = decoder
        self.step_metadata = step_metadata
        self.batch = batch
        self.sequence = sequence
        self._rows = batch.rows
        self.is_prefill = batch.mode == "prefill"
        self.sample = bool(sample)
        self.absorb = absorb

        device = pool.backing.device
        vocab = weights.config.vocab_size
        logits_dtype = torch.float32 if weights.config.unemb_logits_in_fp32 else torch.bfloat16

        self.scoring = None
        if scoring is not None:
            self.scoring = scoring.prepare(
                decoder.scratch.final_hidden,
                weights.output_weight,
                vocabulary=vocab,
                session=session,
                coordinator=None,
                name=f"{name}.scoring",
                logits_dtype=logits_dtype,
            )

        sample_hidden = torch.empty((batch.rows, weights.config.dim), dtype=torch.bfloat16, device=device)
        sample_logits = torch.empty((batch.rows, vocab), dtype=logits_dtype, device=device)
        self.head = None
        if self.sample:
            self.head = UnquantizedProjection(
                sample_hidden,
                weights.output_weight,
                sample_logits,
                session=session,
                name=f"{name}.head",
            ).functional(session=session)

        b = batch.inputs
        sampling_kwargs: dict[str, object] = {"sample_enabled": b.sample_enabled[: batch.rows]}
        if _publish_single_token_grammar_proposals is not None:
            sampling_kwargs["grammar_delivery"] = None if self.sample else False
        self.completion = PreparedSampling(
            sample_logits,
            batch.requests,
            b.row_slot_ids[: batch.rows],
            b.row_generations[: batch.rows],
            b.live_rows,
            completion,
            frame,
            sequence,
            **sampling_kwargs,
        )
        self.completion.prepare()
        self.completion.functional(session=session)
        self.batch.functional()

    def __call__(self) -> None:
        b = self.batch.inputs
        r = self.batch.requests
        before = previous = slot = None
        if self.absorb is not None:
            slot = b.row_slot_ids[:1].long().clamp(0, r.capacity - 1)
            before = r.consumed_tokens[slot].clone()
            previous = torch.empty((1, self.weights.config.dim), dtype=torch.bfloat16, device=slot.device)
            gather_rows(self.pool.last_hidden, b.request_state_rows[slot, 0], previous)

        validation, present = self.batch.validate()
        if self.absorb is not None:
            assert slot is not None and before is not None
            lengths = b.query_lengths[:1].long().clamp_min(0)
            draft_end = (before + lengths - 1).clamp_min(0)
            blocks = self.absorb.draft_tables.shape[1]
            block_ids = torch.arange(blocks, device=slot.device)
            draft_pages = self.absorb.draft_tables[slot]
            required = block_ids < (draft_end[:, None] + PAGE_TOKENS - 1) // PAGE_TOKENS
            draft_bad = (
                required
                & ((draft_pages < 0) | (draft_pages >= self.pool.memory_capacity[1]))
            ).any(1)
            slot_ids = torch.arange(r.capacity, device=slot.device)
            bad_slot = (slot_ids == b.row_slot_ids[0].long()) & draft_bad[0]
            validation[0, : r.capacity].add_(bad_slot)
        metadata = self.batch.begin(validation, present=present)
        if self.sample and _publish_single_token_grammar_proposals is not None:
            _publish_single_token_grammar_proposals(
                r,
                b.row_slot_ids[: self._rows],
                b.row_generations[: self._rows],
                b.live_rows,
                self.sequence,
            )
        populate_step_metadata_from_batch(
            self.step_metadata,
            metadata,
            is_prefill=self.is_prefill,
            page_tokens=PAGE_TOKENS,
        )
        embeddings = _lookup_embeddings(self.weights.tok_embeddings, metadata.token_ids)
        final_hidden = self.decoder.forward_embeddings(embeddings)

        if self.scoring is not None:
            self.scoring(final_hidden)

        sample_hidden = final_hidden.index_select(0, metadata.sample_indices)
        # Always persist the endpoint trunk hidden state so chunked prefill retains
        # h_{consumed - 1} across non-terminal chunks for MTP absorption.
        save_hidden(
            sample_hidden,
            self.pool.last_hidden,
            metadata.state_rows,
            metadata.lengths > 0,
        )
        self.batch.finish(metadata)

        if self.sample:
            assert self.head is not None
            logits = self.head(sample_hidden)
            self.completion.run(logits)
        else:
            self.completion.record_completion()

        if self.absorb is not None:
            assert slot is not None and before is not None and previous is not None
            self.absorb(slot, before, previous, metadata, final_hidden)


class SpeculativePreparation:
    """Shared state and scratch ownership across NemoChonk MTP speculative rounds."""

    def __init__(
        self,
        weights: ModelWeights,
        pool: ContinuationPool,
        requests,
        inputs,
        *,
        session,
        completion,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        max_seq_len: int,
        stream_overlap: bool = True,
        use_inline_csf: bool = True,
        use_fused_finalize: bool = True,
        gemm_workspace: torch.Tensor | None = None,
        side_gemm_workspace: torch.Tensor | None = None,
        idx_logits: torch.Tensor | None = None,
        idx_topk_workspace: torch.Tensor | None = None,
        moe_scratch: object | None = None,
    ) -> None:
        device = pool.backing.device
        self.weights = weights
        self.pool = pool
        self.requests = requests
        self.inputs = inputs
        self.session = session
        self.completion = completion
        self.frame = frame
        self.sequence = sequence
        self.max_seq_len = max_seq_len
        self.stream_overlap = stream_overlap
        self.use_inline_csf = use_inline_csf
        self.use_fused_finalize = use_fused_finalize
        self._gemm_workspace = gemm_workspace
        self._side_gemm_workspace = side_gemm_workspace
        self._idx_logits = idx_logits
        self._idx_topk_workspace = idx_topk_workspace
        self._moe_scratch = moe_scratch

        self.rng = SpeculativeRngState.allocate(device, capacity=requests.capacity)
        self.draft_tables = torch.full_like(inputs.page_tables, -1)
        self.draft_generation = torch.zeros_like(requests.generation)
        self.draft_offset = torch.zeros_like(requests.generation)

        self._decoder_scratches: dict[tuple[int, int], DecoderScratch] = {}
        self._mtp_scratches: dict[int, MtpScratch] = {}
        self._decoders: list[PreparedNemoChonkDecoder] = []

    def decoder_scratch(self, batch: int, steps: int) -> DecoderScratch:
        key = (batch, steps)
        scratch = self._decoder_scratches.get(key)
        if scratch is None:
            scratch = DecoderScratch.allocate(
                self.weights.config,
                batch * steps,
                self.pool.backing.device,
                decode_batch=batch,
                decode_steps=steps,
                is_prefill=False,
                gemm_workspace=self._gemm_workspace,
                side_gemm_workspace=self._side_gemm_workspace,
                idx_logits=self._idx_logits,
                idx_topk_workspace=self._idx_topk_workspace,
                moe_scratch=self._moe_scratch,
            )
            self._decoder_scratches[key] = scratch
        return scratch

    def mtp_scratch(self, rows: int) -> MtpScratch:
        scratch = self._mtp_scratches.get(rows)
        if scratch is None:
            scratch = MtpScratch.allocate(rows, self.weights.config.dim, self.pool.backing.device)
            self._mtp_scratches[rows] = scratch
        return scratch

    @property
    def all_scratches(self) -> tuple[object, ...]:
        return (*self._decoder_scratches.values(), *self._mtp_scratches.values())


class PreparedNemoChonkRound:
    """Single-GPU NemoChonk MTP speculative round: propose, verify, commit GDP, and absorb."""

    def __init__(self, owner: SpeculativePreparation, batch: int, width: int, name: str) -> None:
        self.owner = owner
        self.batch = batch
        self.width = width
        self.name = name

        o = owner
        cfg = o.weights.config
        device = o.pool.backing.device
        blocks = o.inputs.page_tables.shape[1]
        vocab = cfg.vocab_size
        logits_dtype = torch.float32 if cfg.unemb_logits_in_fp32 else torch.bfloat16

        self.sampling_layouts = {
            "target": PreparedSpeculativeDistributions.scratch_layout(batch, width, vocab),
            "verify": PreparedStochasticVerification.scratch_layout(batch, width, vocab),
        }
        if width > 1:
            self.sampling_layouts["proposal"] = PreparedDraftDistribution.scratch_layout(
                batch, 1, vocab
            )

        from hyperflare_recipes.components.parallel import TensorParallelShard

        self.validator = PreparedBatch(
            o.inputs,
            o.requests,
            Metadata.allocate(batch, batch, blocks, device),
            mode="decode",
            shard=TensorParallelShard(0, 1),
            pool=o.pool,
            page_tokens=PAGE_TOKENS,
        )
        self.validator.functional()

        self.target_meta = allocate_step_metadata(
            batch * width,
            batch,
            blocks,
            device,
            is_prefill=False,
            steps_per_req=width,
        )
        target_scratch = o.decoder_scratch(batch, width)
        self.target_decoder = PreparedNemoChonkDecoder(
            o.weights,
            o.pool,
            target_scratch,
            self.target_meta,
            is_prefill=False,
            batch_size=batch,
            steps_per_req=width,
            max_seq_len=o.max_seq_len,
            stream_overlap=o.stream_overlap,
            use_inline_csf=o.use_inline_csf,
            use_fused_finalize=o.use_fused_finalize,
        )
        o._decoders.append(self.target_decoder)

        target_logits_ex = torch.empty((batch * width, vocab), dtype=logits_dtype, device=device)
        self.target_head = UnquantizedProjection(
            target_scratch.final_hidden,
            o.weights.output_weight,
            target_logits_ex,
            session=o.session,
            name=f"{name}.target_head",
        ).functional(session=o.session)

        self.gdp_commit = (
            PreparedGdpStateCommit(o.pool, o.inputs.request_state_rows, batch) if width > 1 else None
        )

        # Autoregressive single-step MTP drafter (used when width > 1)
        self.draft_meta: _PreparedMtpStepBuffers | None = None
        self.draft_mtp: PreparedNemoChonkMtp | None = None
        self.draft_head = None
        draft_logits_ex = None
        if width > 1:
            self.draft_meta = _PreparedMtpStepBuffers(batch, batch, blocks, device)
            draft_ds = o.decoder_scratch(batch, 1)
            draft_ms = o.mtp_scratch(batch)
            self.draft_mtp = PreparedNemoChonkMtp(
                o.weights,
                o.pool,
                draft_ds,
                draft_ms,
                slot_mapping=self.draft_meta.slot_mapping,
                block_table=self.draft_meta.block_table,
                requests=self.draft_meta.requests,
                positions=self.draft_meta.positions,
                seq_lens=self.draft_meta.seq_lens,
                is_padding=self.draft_meta.is_padding,
                next_n=1,
                max_seq_len=o.max_seq_len,
                use_inline_csf=o.use_inline_csf,
                use_fused_finalize=o.use_fused_finalize,
            )
            draft_logits_ex = torch.empty((batch, vocab), dtype=logits_dtype, device=device)
            self.draft_head = UnquantizedProjection(
                draft_ms.h_out,
                o.weights.output_weight,
                draft_logits_ex,
                session=o.session,
                name=f"{name}.draft_head",
            ).functional(session=o.session)

        # Post-commit MTP cache absorption over true trunk hidden states
        self.absorb_meta = _PreparedMtpStepBuffers(batch * width, batch, blocks, device)
        absorb_ds = o.decoder_scratch(batch, width)
        absorb_ms = o.mtp_scratch(batch * width)
        self.absorb_mtp = PreparedNemoChonkMtp(
            o.weights,
            o.pool,
            absorb_ds,
            absorb_ms,
            slot_mapping=self.absorb_meta.slot_mapping,
            block_table=self.absorb_meta.block_table,
            requests=self.absorb_meta.requests,
            positions=self.absorb_meta.positions,
            seq_lens=self.absorb_meta.seq_lens,
            is_padding=self.absorb_meta.is_padding,
            next_n=width,
            max_seq_len=o.max_seq_len,
            use_inline_csf=o.use_inline_csf,
            use_fused_finalize=o.use_fused_finalize,
        )

        # Speculative sampling / verification / commit preparation
        sampling_scratch = self._sampling_scratch(device)
        args = (
            o.requests,
            o.inputs.row_slot_ids[:batch],
            o.inputs.row_generations[:batch],
            o.inputs.live_rows,
        )
        limits = o.inputs.query_lengths[:batch]
        drafts_ex = torch.zeros((batch, width - 1), dtype=torch.int64, device=device)
        candidates_ex = torch.zeros((batch, width), dtype=torch.int64, device=device)
        probs_ex = torch.zeros((batch, width - 1, vocab), dtype=torch.float32, device=device)
        valid_ex = torch.zeros((batch, width - 1), dtype=torch.bool, device=device)
        seed_ex = torch.zeros(batch, dtype=torch.int64, device=device)
        offset_ex = torch.zeros(batch, dtype=torch.int64, device=device)
        sampled_ex = torch.zeros(batch, dtype=torch.int64, device=device)
        row_offsets_ex = (
            torch.arange(batch, dtype=torch.int32, device=device) * width
            if getattr(o.requests, "grammar_delivery", None) is not None
            else None
        )

        target_dist = PreparedSpeculativeDistributions(
            target_logits_ex.view(batch, width, vocab),
            *args,
            drafts_ex,
            token_limits=limits,
            row_offsets=row_offsets_ex,
            workspace=sampling_scratch["target"],
        )
        proposals = tuple(
            PreparedDraftDistribution(
                draft_logits_ex.view(batch, 1, vocab),
                *args,
                drafts_ex,
                prefix_offset=i,
                seed=seed_ex,
                offset=offset_ex,
                sampled=sampled_ex,
                workspace=sampling_scratch["proposal"],
            )
            for i in range(width - 1)
        )
        target_dist.prepare()
        for proposal in proposals:
            proposal.prepare()
        verify = PreparedStochasticVerification(
            probs_ex,
            drafts_ex,
            target_dist.probabilities,
            *args,
            rng=o.rng,
            draft_valid=valid_ex,
            target_valid=target_dist.valid,
            token_limits=limits,
            workspace=sampling_scratch["verify"],
        )
        verify.prepare()
        commit = PreparedSpeculativeCommit(
            o.requests,
            verify.output,
            candidates_ex,
            *args[1:],
            o.completion,
            o.frame,
            o.sequence,
            logits=target_logits_ex.view(batch, width, vocab),
            rng=o.rng,
            draft_context_lag=1,
            token_limits=limits,
        )
        commit.prepare()

        target_dist.functional(session=o.session)
        for proposal in proposals:
            proposal.functional(session=o.session)
        verify.functional(session=o.session)
        commit.functional(session=o.session)

        self.operations = (target_dist, proposals, verify, commit)

    def _sampling_scratch(self, device: torch.device) -> dict[str, dict[str, torch.Tensor]]:
        return {
            role: {
                name: torch.empty(shape, dtype=dtype, device=device)
                for name, (shape, dtype) in layout.items()
            }
            for role, layout in self.sampling_layouts.items()
        }

    def __call__(self) -> None:
        o, b, w = self.owner, self.batch, self.width
        target_dist, proposals, verify, commit = self.operations
        device = o.inputs.token_ids.device
        dim = o.weights.config.dim
        vocab = o.weights.config.vocab_size

        scratch = self._sampling_scratch(device)
        slots = o.inputs.row_slot_ids[:b].long()
        safe = slots.clamp(0, o.requests.capacity - 1)
        limits = o.inputs.query_lengths[:b]

        # Validate per-row limits, KV page coverage, draft page coverage, and verification state rows.
        validation, present = self.validator.validate()
        consumed = o.requests.consumed_tokens[safe]
        end = consumed + limits.long()
        blocks = o.inputs.page_tables.shape[1]
        block_ids = torch.arange(blocks, device=device)
        pages = o.inputs.page_tables[safe]
        required = block_ids < (end[:, None] + PAGE_TOKENS - 1) // PAGE_TOKENS
        bad = (
            (limits < 1)
            | (limits > w)
            | (consumed < 1)
            | (end > blocks * PAGE_TOKENS)
            | (required & ((pages < 0) | (pages >= o.pool.memory_capacity[1]))).any(1)
        )
        draft_pages = o.draft_tables[safe]
        draft_end = (end - 1).clamp_min(0)
        draft_required = block_ids < (draft_end[:, None] + PAGE_TOKENS - 1) // PAGE_TOKENS
        bad |= (
            draft_required
            & ((draft_pages < 0) | (draft_pages >= o.pool.memory_capacity[1]))
        ).any(1)

        step_cols = torch.arange(w, device=device)
        state_rows_bw = o.inputs.request_state_rows[safe, :w]
        in_limit = step_cols[None, :] < limits[:, None]
        bad |= (
            in_limit
            & ((state_rows_bw <= 0) | (state_rows_bw >= o.pool.memory_capacity[0]))
        ).any(1)
        if w > 1:
            submitted = (
                (torch.arange(b, device=device) < o.inputs.live_rows)
                & (slots >= 0)
                & (slots < o.requests.capacity)
            )
            flat_live = (submitted[:, None] & in_limit).reshape(-1)
            flat_states = state_rows_bw.reshape(-1)
            dup_state = (
                (flat_states[:, None] == flat_states[None, :])
                & flat_live[:, None]
                & flat_live[None, :]
            ).sum(1) > 1
            bad |= dup_state.view(b, w).any(1)

        slot_ids = torch.arange(o.requests.capacity, device=device)
        bad_slots = ((slot_ids[:, None] == slots[None, :]) & bad[None, :]).any(1)
        validation[0, : o.requests.capacity].add_(bad_slots)

        validated = self.validator.begin(validation, present=present)
        active = validated.lengths > 0
        before = o.requests.consumed_tokens[safe]
        pending = o.requests.pending_token[safe]
        previous = torch.empty((b, dim), dtype=torch.bfloat16, device=device)
        gather_rows(o.pool.last_hidden, o.inputs.request_state_rows[safe, 0], previous)

        # Autoregressive MTP draft proposals (steps 0 .. w - 2)
        base_offset = torch.where(
            o.draft_generation[safe] == o.requests.generation[safe],
            o.draft_offset[safe],
            0,
        )
        seed = o.requests.seed.view(torch.int64)[safe] ^ DRAFT_RNG_DOMAIN
        drafts = torch.zeros((b, w - 1), dtype=torch.int64, device=device)
        probabilities = torch.zeros((b, w - 1, vocab), dtype=torch.float32, device=device)
        valid = torch.zeros((b, w - 1), dtype=torch.bool, device=device)

        if w > 1:
            assert (
                self.draft_meta is not None
                and self.draft_mtp is not None
                and self.draft_head is not None
            )
            sampled = torch.zeros(b, dtype=torch.int64, device=device)
            row_arange = torch.arange(b, dtype=torch.int32, device=device)
            draft_hidden = previous
            self.draft_meta.block_table.copy_(draft_pages)
            for i in range(w - 1):
                token = pending if i == 0 else drafts[:, i - 1]
                proposing = active & (i < limits - 1)
                pos = torch.where(proposing, before - 1 + i, -1).to(torch.int32)
                req = torch.where(proposing, row_arange, -1)
                seq_len = torch.where(proposing, before + i, 0).to(torch.int32)

                self.draft_meta.positions.copy_(pos)
                self.draft_meta.requests.copy_(req)
                self.draft_meta.is_padding.copy_(~proposing)
                self.draft_meta.seq_lens.copy_(seq_len)
                self.draft_meta.slot_mapping.copy_(
                    compute_slot_mapping(draft_pages, req, pos, page_tokens=PAGE_TOKENS)
                )
                emb = _lookup_embeddings(o.weights.tok_embeddings, torch.where(proposing, token, 0))
                draft_hidden = self.draft_mtp(emb, draft_hidden, cache_only=False)
                draft_logits = self.draft_head(draft_hidden).view(b, 1, vocab)
                proposals[i].run(
                    scratch["proposal"],
                    draft_logits,
                    candidates=drafts,
                    seed=seed,
                    offset=base_offset + 4 * i,
                    sampled=sampled,
                )
                probabilities[:, i].copy_(scratch["proposal"]["probabilities"][:, 0])
                drafts[:, i].copy_(sampled)
                valid[:, i].copy_(scratch["proposal"]["valid"][:, 0] & proposing)

            match = active[None, :] & (slots[None, :] == slot_ids[:, None])
            matched = match.any(1)
            base = torch.where(match, base_offset[None, :], 0).sum(1)
            o.draft_offset.copy_(torch.where(matched, base + 4 * (w - 1), o.draft_offset))
            o.draft_generation.copy_(torch.where(matched, o.requests.generation, o.draft_generation))

        candidates = torch.cat((pending[:, None], drafts), dim=1)

        # Target verification over rectangular [b, w] layout
        row_active = active[:, None] & (step_cols[None, :] < limits[:, None])
        row_ids = torch.arange(b, dtype=torch.int32, device=device)[:, None].expand(b, w)
        target_pos = torch.where(row_active, before[:, None] + step_cols[None, :], -1).to(
            torch.int32
        )
        target_req = torch.where(row_active, row_ids, -1)
        target_seq_lens = torch.where(active, before + limits.long(), 0).to(torch.int32)

        self.target_meta.block_table.copy_(pages)
        self.target_meta.positions.copy_(target_pos.reshape(b * w))
        self.target_meta.requests.copy_(target_req.reshape(b * w))
        self.target_meta.is_padding.copy_(~row_active.reshape(b * w))
        self.target_meta.seq_lens.copy_(target_seq_lens)
        self.target_meta.slot_mapping.copy_(
            compute_slot_mapping(
                pages,
                target_req.reshape(b * w),
                target_pos.reshape(b * w),
                page_tokens=PAGE_TOKENS,
            )
        )
        init_idx = torch.where(active, state_rows_bw[:, 0], -1).to(torch.int32)
        self.target_meta.gdp_init_indices.copy_(init_idx)
        if self.target_meta.gdp_step_indices is not None:
            step_idx = torch.where(row_active, state_rows_bw, -1).to(torch.int32)
            self.target_meta.gdp_step_indices.copy_(step_idx)
        elif self.target_meta.gdp_out_indices is not None:
            self.target_meta.gdp_out_indices.copy_(init_idx)

        gd = getattr(target_dist, "grammar_delivery", None)
        cu_i32 = None
        if gd is not None:
            from ignition.components.grammar_delivery import publish_grammar_proposals

            row_counts = torch.where(active, limits, 0).to(torch.int32)
            ends = row_counts.cumsum(0, dtype=torch.int32)
            cu_i32 = torch.cat((torch.zeros(1, dtype=torch.int32, device=device), ends[:-1]))
            publish_grammar_proposals(
                o.inputs.row_slot_ids[:b],
                o.inputs.row_generations[:b],
                cu_i32,
                row_counts,
                o.inputs.live_rows,
                ends[-1:],
                drafts,
                o.requests.generation,
                o.requests.status,
                gd.last_commit_seq,
                gd.last_emitted_count,
                gd.last_emitted_tokens,
                gd.mailbox.device_view,
                o.sequence,
            )

        target_tokens = torch.where(row_active, candidates, 0).reshape(b * w)
        target_emb = _lookup_embeddings(o.weights.tok_embeddings, target_tokens)
        hidden_flat = self.target_decoder.forward_embeddings(target_emb)
        logits_flat = self.target_head(hidden_flat)

        hidden = hidden_flat.view(b, w, dim)
        logits = logits_flat.view(b, w, vocab)

        target_dist.run(
            scratch["target"],
            logits,
            candidates=drafts,
            **({"row_offsets": cu_i32} if gd is not None else {}),
        )
        acceptance = verify.run(
            scratch["verify"],
            probabilities,
            scratch["target"]["probabilities"],
            scratch["target"]["valid"],
            drafts=drafts,
            draft_valid=valid,
        )
        committed = commit(logits, acceptance=acceptance, inputs=candidates)

        # Commit accepted GDP state and endpoint trunk hidden state into live row 0.
        counts = committed.emitted_count
        if self.gdp_commit is not None:
            self.gdp_commit(safe, counts)
        row_arange_l = torch.arange(b, device=device)
        selected_hidden = hidden[row_arange_l, (counts - 1).clamp_min(0).long()]
        live_rows = torch.where(counts > 0, state_rows_bw[:, 0], 0).long()
        save_hidden(selected_hidden, o.pool.last_hidden, live_rows, (counts > 0).int())

        # Absorb accepted (candidate_j, trunk_hidden_{j-1}) pairs into MTP draft KV and index caches.
        context = torch.cat((previous[:, None], hidden[:, :-1]), dim=1)
        abs_active = active[:, None] & (step_cols[None, :] < counts[:, None])
        abs_pos = torch.where(abs_active, before[:, None] - 1 + step_cols[None, :], -1).to(
            torch.int32
        )
        abs_req = torch.where(abs_active, row_ids, -1)
        abs_seq_lens = torch.where(counts > 0, before - 1 + counts.long(), 0).to(torch.int32)

        self.absorb_meta.block_table.copy_(draft_pages)
        self.absorb_meta.positions.copy_(abs_pos.reshape(b * w))
        self.absorb_meta.requests.copy_(abs_req.reshape(b * w))
        self.absorb_meta.is_padding.copy_(~abs_active.reshape(b * w))
        self.absorb_meta.seq_lens.copy_(abs_seq_lens)
        self.absorb_meta.slot_mapping.copy_(
            compute_slot_mapping(
                draft_pages,
                abs_req.reshape(b * w),
                abs_pos.reshape(b * w),
                page_tokens=PAGE_TOKENS,
            )
        )
        abs_tokens = torch.where(abs_active, candidates, 0).reshape(b * w)
        abs_emb = _lookup_embeddings(o.weights.tok_embeddings, abs_tokens)
        abs_hidden = context.reshape(b * w, dim).masked_fill(~abs_active.reshape(b * w, 1), 0)
        self.absorb_mtp(abs_emb, abs_hidden, cache_only=True)

# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM103 FP8 Sparse MQA attention and FP8 DSA indexer for NemoChonk (Mistral 5).

NemoChonk's ``*`` attention layers use NoPE Multi-Query Attention (``n_kv_heads = 1``,
``head_dim = 256``, ``16`` query heads for Nano / ``32`` for Flash) with DeepSeek-style
Sparse Attention (``topk = 2048``) selected by a per-layer FP8 indexer
(``head_dim = 128``, ``4`` heads for Nano / ``8`` for Flash).

KV cache rows use Mistral's 528-byte ``fp8_ds_mla`` layout:
    ``[K e4m3 (256 B) | V e4m3 (256 B) | 4 x FP32 power-of-two scales (16 B)]``
with one upward power-of-two scale per 128 values.

Index cache pages use FlashInfer's planar 132-byte/token page layout for
``flashinfer.attn_scores.fp8_paged_mqa_logits``: within each ``page_size``-token page,
all ``page_size * 128`` FP8 key bytes come first, followed by ``page_size`` FP32
per-token scales.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from ignition.preparation.triton import launch_triton, warmup_triton

FP8_MQA_ROW_BYTES = 528
INDEX_RECORD_BYTES = 132
_HEAD_DIM = 256
_GROUP = 128
_INDEX_DIM = 128
_BLOCK_N = 32
_SPLIT_ROWS = 128


def mqa_splits_for(rows: int) -> int:
    """Split-K programs per query row for decode-sized batches on SM103."""
    if not 0 < rows <= _SPLIT_ROWS:
        return 1
    return max(2, 256 // triton.next_power_of_2(max(rows, 4)))


def _mqa_block_n_for(rows: int) -> int:
    return _BLOCK_N


@triton.jit
def _write_fp8_mqa_kv_kernel(
    key_ptr,
    value_ptr,
    key_stride,
    value_stride,
    cache_ptr,
    page_stride,
    slot_mapping_ptr,
    page_size,
    amax_floor,
    HEAD_DIM: tl.constexpr,
    GROUP: tl.constexpr,
    ROW_BYTES: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    slot = tl.load(slot_mapping_ptr + token).to(tl.int64)
    if slot < 0:
        return
    row_ptr = cache_ptr + (slot // page_size) * page_stride + (slot % page_size) * ROW_BYTES
    scales_ptr = (row_ptr + 2 * HEAD_DIM).to(tl.pointer_type(tl.float32))
    cols = tl.arange(0, GROUP)
    for part in tl.static_range(2):
        src = (key_ptr + token * key_stride) if part == 0 else (value_ptr + token * value_stride)
        for group in tl.static_range(HEAD_DIM // GROUP):
            x = tl.load(src + group * GROUP + cols).to(tl.float32)
            amax = tl.maximum(tl.max(tl.abs(x), axis=0), amax_floor)
            scale = amax / 448.0
            scale = ((scale.to(tl.uint32, bitcast=True) + 0x7FFFFF) & 0x7F800000).to(
                tl.float32, bitcast=True
            )
            inv_scale = tl.where(scale == 0.0, 0.0, 1.0 / scale)
            quant = tl.maximum(tl.minimum(x * inv_scale, 448.0), -448.0).to(tl.float8e4nv)
            tl.store(
                row_ptr + part * HEAD_DIM + group * GROUP + cols,
                quant.to(tl.uint8, bitcast=True),
            )
            tl.store(scales_ptr + part * (HEAD_DIM // GROUP) + group, scale)


@triton.jit
def _fp8_sparse_mqa_kernel(
    Query,
    KvCache,
    Selected,
    BlockTable,
    Requests,
    Positions,
    Output,
    query_row_stride,
    kv_page_stride,
    selected_row_stride,
    table_row_stride,
    output_row_stride,
    SCALE_LOG2: tl.constexpr,
    WIDTH: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    Q_HEADS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ROW_BYTES: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    request = tl.load(Requests + row).to(tl.int64)
    query_position = tl.load(Positions + row)
    heads = tl.arange(0, BLOCK_M)
    half_dims = tl.arange(0, 128)
    columns = tl.arange(0, BLOCK_N)
    h_mask = heads < Q_HEADS

    q_base = Query + row * query_row_stride + heads[:, None] * 256
    q0_f = tl.load(q_base + half_dims[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
    q1_f = tl.load(q_base + 128 + half_dims[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
    # Quantize Q halves once per head so QK runs native FP8xFP8 tensor-core MMA
    # and per-key scales factor out of the inner dimension without K dequantization.
    sq0 = tl.maximum(tl.max(tl.abs(q0_f), axis=1), 1.0e-12) * (1.0 / 448.0)
    sq1 = tl.maximum(tl.max(tl.abs(q1_f), axis=1), 1.0e-12) * (1.0 / 448.0)
    q0_fp8 = tl.maximum(tl.minimum(q0_f / sq0[:, None], 448.0), -448.0).to(tl.float8e4nv)
    q1_fp8 = tl.maximum(tl.minimum(q1_f / sq1[:, None], 448.0), -448.0).to(tl.float8e4nv)

    maximum = tl.full((BLOCK_M,), -1.0e20, tl.float32)
    normalizer = tl.zeros((BLOCK_M,), tl.float32)
    acc0 = tl.zeros((BLOCK_M, 128), tl.float32)
    acc1 = tl.zeros((BLOCK_M, 128), tl.float32)

    for tile in range(0, tl.cdiv(WIDTH, BLOCK_N)):
        col = tile * BLOCK_N + columns
        pos = tl.load(
            Selected + row * selected_row_stride + col,
            mask=(col < WIDTH) & (request >= 0),
            other=-1,
        )
        safe = tl.maximum(pos, 0)
        logical_page = safe // PAGE_SIZE
        valid = (pos >= 0) & (pos <= query_position) & (logical_page < TABLE_WIDTH)
        page = tl.load(
            BlockTable + request * table_row_stride + tl.minimum(logical_page, TABLE_WIDTH - 1),
            mask=valid,
            other=-1,
        ).to(tl.int64)
        valid &= page >= 0
        page = tl.maximum(page, 0)
        offset = (safe % PAGE_SIZE).to(tl.int64)
        row_ptrs = KvCache + page * kv_page_stride + offset * ROW_BYTES

        # Load 4 per-128 power-of-two scales: [sk0, sk1, sv0, sv1].
        sc_base = (row_ptrs + 512).to(tl.pointer_type(tl.float32))
        sk0 = tl.load(sc_base + 0, mask=valid, other=0.0)
        sk1 = tl.load(sc_base + 1, mask=valid, other=0.0)
        sv0 = tl.load(sc_base + 2, mask=valid, other=0.0)
        sv1 = tl.load(sc_base + 3, mask=valid, other=0.0)

        k0_fp8 = tl.load(
            row_ptrs[None, :] + half_dims[:, None], mask=valid[None, :], other=0
        ).to(tl.float8e4nv, bitcast=True)
        k1_fp8 = tl.load(
            row_ptrs[None, :] + 128 + half_dims[:, None], mask=valid[None, :], other=0
        ).to(tl.float8e4nv, bitcast=True)

        scores = (
            tl.dot(q0_fp8, k0_fp8) * (sq0[:, None] * sk0[None, :])
            + tl.dot(q1_fp8, k1_fp8) * (sq1[:, None] * sk1[None, :])
        ) * SCALE_LOG2
        scores = tl.where(valid[None, :], scores, -1.0e20)

        following = tl.maximum(maximum, tl.max(scores, axis=1))
        alpha = tl.math.exp2(maximum - following)
        probs = tl.where(valid[None, :], tl.math.exp2(scores - following[:, None]), 0.0)

        # Fold per-key V scales into probs so PV runs native FP8xFP8 tensor-core MMA.
        p0 = probs * sv0[None, :]
        p1 = probs * sv1[None, :]
        sp0 = tl.maximum(tl.max(p0, axis=1), 1.0e-12) * (1.0 / 448.0)
        sp1 = tl.maximum(tl.max(p1, axis=1), 1.0e-12) * (1.0 / 448.0)
        p0_fp8 = tl.minimum(p0 / sp0[:, None], 448.0).to(tl.float8e4nv)
        p1_fp8 = tl.minimum(p1 / sp1[:, None], 448.0).to(tl.float8e4nv)

        v0_fp8 = tl.load(
            row_ptrs[:, None] + 256 + half_dims[None, :], mask=valid[:, None], other=0
        ).to(tl.float8e4nv, bitcast=True)
        v1_fp8 = tl.load(
            row_ptrs[:, None] + 384 + half_dims[None, :], mask=valid[:, None], other=0
        ).to(tl.float8e4nv, bitcast=True)

        acc0 = acc0 * alpha[:, None] + tl.dot(p0_fp8, v0_fp8) * sp0[:, None]
        acc1 = acc1 * alpha[:, None] + tl.dot(p1_fp8, v1_fp8) * sp1[:, None]
        normalizer = normalizer * alpha + tl.sum(probs, axis=1)
        maximum = following

    inv_norm = tl.where(normalizer > 0.0, 1.0 / tl.maximum(normalizer, 1.0e-20), 0.0)
    out_base = Output + row * output_row_stride + heads[:, None] * 256
    tl.store(
        out_base + half_dims[None, :],
        (acc0 * inv_norm[:, None]).to(Output.dtype.element_ty),
        mask=h_mask[:, None],
    )
    tl.store(
        out_base + 128 + half_dims[None, :],
        (acc1 * inv_norm[:, None]).to(Output.dtype.element_ty),
        mask=h_mask[:, None],
    )


@triton.jit
def _fp8_sparse_mqa_split_kernel(
    Query,
    KvCache,
    Selected,
    BlockTable,
    Requests,
    Positions,
    PartialOut,
    PartialLse,
    query_row_stride,
    kv_page_stride,
    selected_row_stride,
    table_row_stride,
    SCALE_LOG2: tl.constexpr,
    WIDTH: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    Q_HEADS: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLITS: tl.constexpr,
    ROW_BYTES: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1).to(tl.int64)
    request = tl.load(Requests + row).to(tl.int64)
    query_position = tl.load(Positions + row)
    heads = tl.arange(0, BLOCK_M)
    half_dims = tl.arange(0, 128)
    columns = tl.arange(0, BLOCK_N)
    h_mask = heads < Q_HEADS

    q_base = Query + row * query_row_stride + heads[:, None] * 256
    q0 = tl.load(q_base + half_dims[None, :], mask=h_mask[:, None], other=0.0)
    q1 = tl.load(q_base + 128 + half_dims[None, :], mask=h_mask[:, None], other=0.0)

    maximum = tl.full((BLOCK_M,), -1.0e20, tl.float32)
    normalizer = tl.zeros((BLOCK_M,), tl.float32)
    acc0 = tl.zeros((BLOCK_M, 128), tl.float32)
    acc1 = tl.zeros((BLOCK_M, 128), tl.float32)

    for tile in range(split, tl.cdiv(WIDTH, BLOCK_N), SPLITS):
        col = tile * BLOCK_N + columns
        pos = tl.load(
            Selected + row * selected_row_stride + col,
            mask=(col < WIDTH) & (request >= 0),
            other=-1,
        )
        safe = tl.maximum(pos, 0)
        logical_page = safe // PAGE_SIZE
        valid = (pos >= 0) & (pos <= query_position) & (logical_page < TABLE_WIDTH)
        page = tl.load(
            BlockTable + request * table_row_stride + tl.minimum(logical_page, TABLE_WIDTH - 1),
            mask=valid,
            other=-1,
        ).to(tl.int64)
        valid &= page >= 0
        page = tl.maximum(page, 0)
        offset = (safe % PAGE_SIZE).to(tl.int64)
        row_ptrs = KvCache + page * kv_page_stride + offset * ROW_BYTES

        sc_base = (row_ptrs + 512).to(tl.pointer_type(tl.float32))
        sk0 = tl.load(sc_base + 0, mask=valid, other=0.0).to(tl.bfloat16)
        sk1 = tl.load(sc_base + 1, mask=valid, other=0.0).to(tl.bfloat16)
        sv0 = tl.load(sc_base + 2, mask=valid, other=0.0).to(tl.bfloat16)
        sv1 = tl.load(sc_base + 3, mask=valid, other=0.0).to(tl.bfloat16)

        k0_u8 = tl.load(row_ptrs[None, :] + half_dims[:, None], mask=valid[None, :], other=0)
        k1_u8 = tl.load(row_ptrs[None, :] + 128 + half_dims[:, None], mask=valid[None, :], other=0)
        k0 = k0_u8.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16) * sk0[None, :]
        k1 = k1_u8.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16) * sk1[None, :]

        scores = (tl.dot(q0, k0) + tl.dot(q1, k1)) * SCALE_LOG2
        scores = tl.where(valid[None, :], scores, -1.0e20)

        following = tl.maximum(maximum, tl.max(scores, axis=1))
        alpha = tl.math.exp2(maximum - following)
        probs = tl.where(valid[None, :], tl.math.exp2(scores - following[:, None]), 0.0).to(
            tl.bfloat16
        )

        v0_u8 = tl.load(row_ptrs[:, None] + 256 + half_dims[None, :], mask=valid[:, None], other=0)
        v1_u8 = tl.load(row_ptrs[:, None] + 384 + half_dims[None, :], mask=valid[:, None], other=0)
        v0 = v0_u8.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16) * sv0[:, None]
        v1 = v1_u8.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16) * sv1[:, None]

        acc0 = acc0 * alpha[:, None] + tl.dot(probs, v0)
        acc1 = acc1 * alpha[:, None] + tl.dot(probs, v1)
        normalizer = normalizer * alpha + tl.sum(probs.to(tl.float32), axis=1)
        maximum = following

    attended = normalizer > 0.0
    lse = tl.where(
        attended, maximum + tl.math.log2(tl.maximum(normalizer, 1.0e-20)), -float("inf")
    )
    inv_norm = tl.where(attended, 1.0 / tl.maximum(normalizer, 1.0e-20), 0.0)
    partial = split * ROWS + row
    p_base = PartialOut + (partial * Q_HEADS + heads[:, None]) * 256
    tl.store(p_base + half_dims[None, :], acc0 * inv_norm[:, None], mask=h_mask[:, None])
    tl.store(p_base + 128 + half_dims[None, :], acc1 * inv_norm[:, None], mask=h_mask[:, None])
    tl.store(PartialLse + partial * Q_HEADS + heads, lse, mask=h_mask)


@triton.jit
def _merge_mqa_splits_kernel(
    PartialOut,
    PartialLse,
    Output,
    output_row_stride,
    Q_HEADS: tl.constexpr,
    ROWS: tl.constexpr,
    SPLITS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    splits = tl.arange(0, SPLITS)
    dims = tl.arange(0, 256)
    partials = splits * ROWS + row
    lse = tl.load(PartialLse + partials * Q_HEADS + head)
    top = tl.max(lse, axis=0)
    weights = tl.where(top > -float("inf"), tl.math.exp2(lse - top), 0.0)
    denom = tl.sum(weights, axis=0)
    vals = tl.load(PartialOut + (partials[:, None] * Q_HEADS + head) * 256 + dims[None, :])
    merged = tl.sum(vals * weights[:, None], axis=0)
    merged = tl.where(denom > 0.0, merged / denom, 0.0)
    tl.store(
        Output + row * output_row_stride + head * 256 + dims,
        merged.to(Output.dtype.element_ty),
    )


@triton.jit
def _indexer_qk_quant_write_kernel(
    q_ptr,
    w_ptr,
    k_ptr,
    q_fp8_ptr,
    w_out_ptr,
    kv_fused_ptr,
    slot_mapping_ptr,
    seq_lens_ptr,
    positions_ptr,
    requests_ptr,
    row_lengths_ptr,
    q_row_stride,
    w_row_stride,
    k_row_stride,
    page_stride,
    max_seq_len,
    weights_scale,
    q_amax_floor,
    k_amax_floor,
    NEXT_N: tl.constexpr,
    N_HEADS: tl.constexpr,
    N_HEADS_PAD: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    USE_POSITIONS: tl.constexpr,
):
    """Fused DSA indexer prep: Q quantize + weight scale + row_lengths + K planar page write."""
    row = tl.program_id(0).to(tl.int64)
    role = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, HEAD_DIM)

    # Last program along axis 1 quantizes K and writes the planar 132-byte index record.
    if role == N_HEADS_PAD:
        slot = tl.load(slot_mapping_ptr + row).to(tl.int64)
        if slot < 0:
            return
        k = tl.load(k_ptr + row * k_row_stride + cols).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(k), axis=0), k_amax_floor)
        scale = amax / 448.0
        scale = ((scale.to(tl.uint32, bitcast=True) + 0x7FFFFF) & 0x7F800000).to(
            tl.float32, bitcast=True
        )
        inv_scale = tl.where(scale == 0.0, 0.0, 1.0 / scale)
        k_fp8 = tl.maximum(tl.minimum(k * inv_scale, 448.0), -448.0).to(tl.float8e4nv)
        page = slot // PAGE_SIZE
        offset = slot % PAGE_SIZE
        page_base = kv_fused_ptr + page * page_stride
        tl.store(page_base + offset * HEAD_DIM + cols, k_fp8.to(tl.uint8, bitcast=True))
        scales_base = (page_base + PAGE_SIZE * HEAD_DIM).to(tl.pointer_type(tl.float32))
        tl.store(scales_base + offset, scale)
        return

    if role == 0:
        if USE_POSITIONS:
            req_id = tl.load(requests_ptr + row)
            pos = tl.load(positions_ptr + row)
            vis = tl.where(req_id >= 0, tl.minimum(pos + 1, max_seq_len), 0)
        else:
            req = row // NEXT_N
            slot_in_req = row % NEXT_N
            vis = tl.load(seq_lens_ptr + req) - (NEXT_N - 1 - slot_in_req)
        tl.store(row_lengths_ptr + row, tl.maximum(vis, 0))
    if role >= N_HEADS:
        tl.store(
            q_fp8_ptr + (row * N_HEADS_PAD + role) * HEAD_DIM + cols,
            tl.zeros((HEAD_DIM,), dtype=tl.float8e4nv),
        )
        tl.store(w_out_ptr + row * N_HEADS_PAD + role, 0.0)
        return
    q = tl.load(q_ptr + row * q_row_stride + role * HEAD_DIM + cols).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(q), axis=0), q_amax_floor)
    scale = amax / 448.0
    scale = ((scale.to(tl.uint32, bitcast=True) + 0x7FFFFF) & 0x7F800000).to(
        tl.float32, bitcast=True
    )
    inv_scale = tl.where(scale == 0.0, 0.0, 1.0 / scale)
    q_fp8 = tl.maximum(tl.minimum(q * inv_scale, 448.0), -448.0).to(tl.float8e4nv)
    tl.store(q_fp8_ptr + (row * N_HEADS_PAD + role) * HEAD_DIM + cols, q_fp8)
    w = tl.load(w_ptr + row * w_row_stride + role).to(tl.float32)
    tl.store(w_out_ptr + row * N_HEADS_PAD + role, w * scale * weights_scale)


@triton.jit
def _indexer_k_quant_write_planar_kernel(
    k_ptr,
    k_row_stride,
    kv_fused_ptr,
    page_stride,
    slot_mapping_ptr,
    amax_floor,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    slot = tl.load(slot_mapping_ptr + token).to(tl.int64)
    if slot < 0:
        return
    cols = tl.arange(0, HEAD_DIM)
    k = tl.load(k_ptr + token * k_row_stride + cols).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(k), axis=0), amax_floor)
    scale = amax / 448.0
    scale = ((scale.to(tl.uint32, bitcast=True) + 0x7FFFFF) & 0x7F800000).to(
        tl.float32, bitcast=True
    )
    inv_scale = tl.where(scale == 0.0, 0.0, 1.0 / scale)
    k_fp8 = tl.maximum(tl.minimum(k * inv_scale, 448.0), -448.0).to(tl.float8e4nv)
    page = slot // PAGE_SIZE
    offset = slot % PAGE_SIZE
    page_base = kv_fused_ptr + page * page_stride
    tl.store(page_base + offset * HEAD_DIM + cols, k_fp8.to(tl.uint8, bitcast=True))
    scales_base = (page_base + PAGE_SIZE * HEAD_DIM).to(tl.pointer_type(tl.float32))
    tl.store(scales_base + offset, scale)


class PreparedFp8MqaKvWrite:
    """Prepared Triton writer for 528-byte ``fp8_ds_mla`` paged KV cache rows."""

    def __init__(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        *,
        scale_floor: float = 0.0,
    ) -> None:
        if key.ndim != 2 or key.shape[1] != _HEAD_DIM or value.shape != key.shape:
            raise ValueError(f"Expected key and value [tokens, {_HEAD_DIM}]")
        if kv_cache.ndim != 3 or kv_cache.dtype != torch.uint8 or kv_cache.shape[2] != FP8_MQA_ROW_BYTES:
            raise ValueError(f"Expected uint8 kv_cache [pages, page_size, {FP8_MQA_ROW_BYTES}]")
        if slot_mapping.shape != (key.shape[0],) or slot_mapping.dtype != torch.int32:
            raise ValueError("Expected int32 slot_mapping [tokens]")

        self.grid = (key.shape[0], 1, 1)
        self.options = {"HEAD_DIM": _HEAD_DIM, "GROUP": _GROUP, "ROW_BYTES": FP8_MQA_ROW_BYTES}
        self._args = (
            key,
            value,
            key.stride(0),
            value.stride(0),
            kv_cache,
            kv_cache.stride(0),
            slot_mapping,
            kv_cache.shape[1],
            float(448.0 * scale_floor),
        )
        self.compiled = warmup_triton(
            _write_fp8_mqa_kv_kernel,
            self._args,
            self.grid,
            num_warps=1,
            **self.options,
        )

    def __call__(self) -> None:
        launch_triton(
            _write_fp8_mqa_kv_kernel,
            self.compiled,
            self._args,
            self.grid,
            num_warps=1,
            **self.options,
        )


class PreparedFp8SparseMqa:
    """Prepared SM103 FP8 Sparse MQA attention over 528-byte ``fp8_ds_mla`` pages.

    Attends BF16 queries ``[rows, q_heads, 256]`` over per-row selected positions
    ``[rows, topk]`` (``int32``, ``-1``-padded) with causal masking against
    ``positions`` and inactive-row masking when ``requests < 0``. Uses split-K for
    ``rows <= 128`` and single-pass tiles for prefill batches.
    """

    def __init__(
        self,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        selected: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
        positions: torch.Tensor,
        output: torch.Tensor,
        *,
        partial: torch.Tensor | None = None,
        partial_lse: torch.Tensor | None = None,
    ) -> None:
        rows, q_heads, dim = query.shape
        if dim != _HEAD_DIM or query.dtype != torch.bfloat16 or output.shape != query.shape:
            raise ValueError(f"Expected BF16 query and output [rows, q_heads, {_HEAD_DIM}]")
        if kv_cache.ndim != 3 or kv_cache.dtype != torch.uint8 or kv_cache.shape[2] != FP8_MQA_ROW_BYTES:
            raise ValueError(f"Expected uint8 kv_cache [pages, page_size, {FP8_MQA_ROW_BYTES}]")
        if selected.shape[0] != rows or selected.dtype != torch.int32 or block_table.dtype != torch.int32:
            raise ValueError("Expected int32 selected [rows, topk] and block_table [reqs, width]")
        if requests.shape != (rows,) or positions.shape != (rows,):
            raise ValueError("Expected requests and positions [rows]")

        page_size = kv_cache.shape[1]
        self.splits = mqa_splits_for(rows)
        scale_log2 = (1.0 / math.sqrt(dim)) * 1.4426950408889634
        base_opts = {
            "SCALE_LOG2": scale_log2,
            "WIDTH": selected.shape[1],
            "PAGE_SIZE": page_size,
            "TABLE_WIDTH": block_table.shape[1],
            "Q_HEADS": q_heads,
            "BLOCK_M": max(16, triton.next_power_of_2(q_heads)),
            "BLOCK_N": _mqa_block_n_for(rows),
            "ROW_BYTES": FP8_MQA_ROW_BYTES,
        }
        if self.splits > 1:
            if partial is None:
                partial = torch.empty((self.splits * rows, q_heads, dim), dtype=torch.float32, device=query.device)
            if partial_lse is None:
                partial_lse = torch.empty((self.splits * rows, q_heads), dtype=torch.float32, device=query.device)
            self.partial = partial
            self.partial_lse = partial_lse
            self.split_grid = (rows, self.splits, 1)
            self.split_opts = {**base_opts, "ROWS": rows, "SPLITS": self.splits}
            self.split_args = (
                query,
                kv_cache,
                selected,
                block_table,
                requests,
                positions,
                partial,
                partial_lse,
                query.stride(0),
                kv_cache.stride(0),
                selected.stride(0),
                block_table.stride(0),
            )
            self.split_compiled = warmup_triton(
                _fp8_sparse_mqa_split_kernel,
                self.split_args,
                self.split_grid,
                num_warps=4,
                num_stages=2,
                **self.split_opts,
            )
            self.merge_grid = (rows, q_heads, 1)
            self.merge_opts = {"Q_HEADS": q_heads, "ROWS": rows, "SPLITS": self.splits}
            self.merge_args = (partial, partial_lse, output, output.stride(0))
            self.merge_compiled = warmup_triton(
                _merge_mqa_splits_kernel,
                self.merge_args,
                self.merge_grid,
                num_warps=2,
                num_stages=1,
                **self.merge_opts,
            )
        else:
            self.grid = (rows, 1, 1)
            self.opts = base_opts
            self.args = (
                query,
                kv_cache,
                selected,
                block_table,
                requests,
                positions,
                output,
                query.stride(0),
                kv_cache.stride(0),
                selected.stride(0),
                block_table.stride(0),
                output.stride(0),
            )
            self.compiled = warmup_triton(
                _fp8_sparse_mqa_kernel,
                self.args,
                self.grid,
                num_warps=4,
                num_stages=2,
                **self.opts,
            )

    def __call__(self) -> None:
        if self.splits > 1:
            launch_triton(
                _fp8_sparse_mqa_split_kernel,
                self.split_compiled,
                self.split_args,
                self.split_grid,
                num_warps=4,
                num_stages=2,
                **self.split_opts,
            )
            launch_triton(
                _merge_mqa_splits_kernel,
                self.merge_compiled,
                self.merge_args,
                self.merge_grid,
                num_warps=2,
                num_stages=1,
                **self.merge_opts,
            )
        else:
            launch_triton(
                _fp8_sparse_mqa_kernel,
                self.compiled,
                self.args,
                self.grid,
                num_warps=4,
                num_stages=2,
                **self.opts,
            )


class Sm103NemochonkIndexer:
    """Prepared SM103 FP8 DSA indexer using FlashInfer's parametric ``fp8_paged_mqa_logits``.

    Handles both Nano (4 indexer heads, padded to 8 when ``tile_n == 1`` to satisfy
    Blackwell UMMA's ``tile_n * num_heads % 8 == 0`` constraint) and Flash (8 heads,
    native for all ``tile_n >= 1``). For single-sequence prefill chunks (``batch_size == 1``)
    where ``next_n * n_heads > 256`` or ``next_n * max_seq_len * 4 > max_logits_bytes``,
    automatically tiles ``next_n`` over a compact shared ``logits_scratch`` buffer so
    1M-context prefill runs with bounded workspace and zero per-layer logits blowup.
    """

    @staticmethod
    def tile_rows_for(
        batch_size: int,
        next_n: int,
        n_heads: int,
        max_seq_len: int,
        *,
        max_logits_bytes: int = 64 * 1024 * 1024,
    ) -> tuple[int, int]:
        """Return ``(tile_n, n_heads_pad)`` satisfying FlashInfer UMMA and logits workspace limits."""
        # Start with minimum 4-aligned head count.
        base_pad = ((n_heads + 3) // 4) * 4
        if batch_size == 1:
            # FlashInfer enforces tile_n * n_heads_pad <= 256 and total elements < 2**31.
            max_by_umma = max(1, 256 // base_pad)
            max_by_mem = max(1, max_logits_bytes // max(1, max_seq_len * 4))
            cap = min(next_n, max_by_umma, max_by_mem)
            # Pick the largest power-of-2 or even tile <= cap that keeps (tile_n * n_heads_pad) % 8 == 0.
            tile_n = cap
            while tile_n > 1 and (next_n % tile_n != 0) and tile_n > 16:
                tile_n -= 1
            if tile_n < 1:
                tile_n = 1
        else:
            tile_n = next_n

        n_heads_pad = base_pad
        while (n_heads_pad % 4 != 0) or ((tile_n * n_heads_pad) % 8 != 0):
            n_heads_pad += 4
        if batch_size == 1 and tile_n * n_heads_pad > 256:
            tile_n = max(1, 256 // n_heads_pad)
        # Also verify tail tile satisfies (tail * n_heads_pad) % 8 == 0 when next_n % tile_n != 0.
        tail = next_n % tile_n
        if tail > 0:
            while (n_heads_pad % 4 != 0) or ((tail * n_heads_pad) % 8 != 0) or ((tile_n * n_heads_pad) % 8 != 0):
                n_heads_pad += 4
            if batch_size == 1 and tile_n * n_heads_pad > 256:
                tile_n = max(1, 256 // n_heads_pad)
        return tile_n, n_heads_pad

    def __init__(
        self,
        q_bf16: torch.Tensor,
        weights_bf16: torch.Tensor,
        k_bf16: torch.Tensor,
        kv_fused: torch.Tensor,
        slot_mapping: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        output_indices: torch.Tensor,
        *,
        next_n: int,
        max_seq_len: int,
        page_size: int = 64,
        positions: torch.Tensor | None = None,
        requests: torch.Tensor | None = None,
        logits_scratch: torch.Tensor | None = None,
        topk_workspace: torch.Tensor | None = None,
        max_logits_bytes: int = 64 * 1024 * 1024,
        q_amax_floor: float = 1e-10,
        k_amax_floor: float = 1e-10,
    ) -> None:
        from flashinfer.attn_scores import (
            compute_paged_mqa_logits_schedule,
            fp8_paged_mqa_logits,
        )
        from flashinfer.topk_varlen.kernels.gvr2_topk_host import workspace_bytes
        import flashinfer
        from ignition.preparation.persistent import persistent_zeros

        rows, n_heads, head_dim = q_bf16.shape
        if head_dim != _INDEX_DIM or rows % next_n != 0:
            raise ValueError(f"Expected q_bf16 [B*next_n, n_heads, {_INDEX_DIM}]")
        batch_size = rows // next_n
        if seq_lens.shape != (batch_size,) or seq_lens.dtype != torch.int32:
            raise ValueError(f"Expected int32 seq_lens [{batch_size}]")
        if block_tables.shape[0] != batch_size or block_tables.dtype != torch.int32:
            raise ValueError(f"Expected int32 block_tables [{batch_size}, width]")
        if kv_fused.ndim != 2 or kv_fused.dtype != torch.uint8 or kv_fused.shape[1] != page_size * INDEX_RECORD_BYTES:
            raise ValueError(f"Expected uint8 kv_fused [pages, {page_size * INDEX_RECORD_BYTES}]")
        use_positions = positions is not None or requests is not None
        if use_positions:
            if positions is None or requests is None:
                raise ValueError("positions and requests must both be provided when using exact row lengths")
            if positions.shape != (rows,) or requests.shape != (rows,):
                raise ValueError(f"Expected positions and requests [{rows}]")

        tile_n, n_heads_pad = self.tile_rows_for(
            batch_size, next_n, n_heads, max_seq_len, max_logits_bytes=max_logits_bytes
        )
        tile_rows = batch_size * tile_n

        device = q_bf16.device
        self.batch_size = batch_size
        self.next_n = next_n
        self.tile_n = tile_n
        self.rows = rows
        self.n_heads = n_heads
        self.n_heads_pad = n_heads_pad
        self.max_seq_len = max_seq_len
        self.topk = output_indices.shape[1]
        self.kv_fused = kv_fused
        self.block_tables = block_tables
        self.seq_lens = seq_lens
        self.output_indices = output_indices
        self._fp8_paged_mqa_logits = fp8_paged_mqa_logits
        self._compute_schedule = compute_paged_mqa_logits_schedule
        self._top_k_varlen = flashinfer.top_k_varlen

        self.q_fp8 = torch.empty((rows, n_heads_pad, head_dim), dtype=torch.float8_e4m3fn, device=device)
        self.weights_fp32 = torch.empty((rows, n_heads_pad), dtype=torch.float32, device=device)
        if logits_scratch is not None:
            if (
                logits_scratch.dtype != torch.float32
                or logits_scratch.device != device
                or logits_scratch.numel() < tile_rows * max_seq_len
            ):
                raise ValueError(
                    f"logits_scratch must hold at least {tile_rows * max_seq_len} float32 elements on {device}"
                )
            self.logits = logits_scratch.view(-1)[: tile_rows * max_seq_len].view(tile_rows, max_seq_len)
        else:
            self.logits = torch.empty((tile_rows, max_seq_len), dtype=torch.float32, device=device)
        if topk_workspace is None:
            self.topk_workspace = persistent_zeros((workspace_bytes(),), dtype=torch.uint8, device=device)
        else:
            self.topk_workspace = topk_workspace
        self.row_lengths = torch.empty((rows,), dtype=torch.int32, device=device)

        weights_scale = (head_dim ** -0.5) * (n_heads ** -0.5)
        self._qk_grid = (rows, n_heads_pad + 1, 1)
        self._qk_opts = {
            "NEXT_N": next_n,
            "N_HEADS": n_heads,
            "N_HEADS_PAD": n_heads_pad,
            "PAGE_SIZE": page_size,
            "HEAD_DIM": head_dim,
            "USE_POSITIONS": use_positions,
        }
        pos_arg = positions if use_positions else slot_mapping
        req_arg = requests if use_positions else slot_mapping
        self._qk_args = (
            q_bf16,
            weights_bf16,
            k_bf16,
            self.q_fp8,
            self.weights_fp32,
            kv_fused,
            slot_mapping,
            seq_lens,
            pos_arg,
            req_arg,
            self.row_lengths,
            q_bf16.stride(0),
            weights_bf16.stride(0),
            k_bf16.stride(0),
            kv_fused.stride(0),
            int(max_seq_len),
            float(weights_scale),
            float(q_amax_floor),
            float(k_amax_floor),
        )
        self._qk_compiled = warmup_triton(
            _indexer_qk_quant_write_kernel,
            self._qk_args,
            self._qk_grid,
            num_warps=2,
            **self._qk_opts,
        )

        # Pre-allocate schedule buffer(s) and warm up the SM103 UMMA logits kernel.
        self.schedule = compute_paged_mqa_logits_schedule(
            seq_lens, device=device, next_n=tile_n, variant="fp8", use_gpu_kernel=True
        )
        self._tail_n = next_n % tile_n
        self.tail_schedule = (
            compute_paged_mqa_logits_schedule(
                seq_lens, device=device, next_n=self._tail_n, variant="fp8", use_gpu_kernel=True
            )
            if self._tail_n > 0
            else None
        )
        self._kv_view = kv_fused.view(kv_fused.shape[0], page_size, 1, INDEX_RECORD_BYTES)
        self()

    def write_only(self) -> None:
        """Write quantized indexer keys to planar ``kv_fused`` pages without computing logits/top-k."""
        launch_triton(
            _indexer_qk_quant_write_kernel,
            self._qk_compiled,
            self._qk_args,
            self._qk_grid,
            num_warps=2,
            **self._qk_opts,
        )

    def __call__(self) -> None:
        self.write_only()
        self._compute_schedule(
            self.seq_lens,
            device=self.seq_lens.device,
            next_n=self.tile_n,
            variant="fp8",
            use_gpu_kernel=True,
            out=self.schedule,
        )
        if self.tile_n == self.next_n:
            self._fp8_paged_mqa_logits(
                self.q_fp8.view(self.batch_size, self.next_n, self.n_heads_pad, _INDEX_DIM),
                self._kv_view,
                self.weights_fp32,
                self.block_tables,
                self.seq_lens,
                self.max_seq_len,
                schedule_meta=self.schedule,
                out=self.logits,
            )
            self._top_k_varlen(
                self.logits,
                self.row_lengths,
                self.topk,
                out_indices=self.output_indices,
                workspace={"gvr2_workspace": self.topk_workspace},
            )
            return

        # Tiled single-sequence prefill path (batch_size == 1): contiguous slices of length tile_n.
        full_end = (self.next_n // self.tile_n) * self.tile_n
        for start in range(0, full_end, self.tile_n):
            end = start + self.tile_n
            self._fp8_paged_mqa_logits(
                self.q_fp8[start:end].view(1, self.tile_n, self.n_heads_pad, _INDEX_DIM),
                self._kv_view,
                self.weights_fp32[start:end],
                self.block_tables,
                self.seq_lens,
                self.max_seq_len,
                schedule_meta=self.schedule,
                out=self.logits,
            )
            self._top_k_varlen(
                self.logits,
                self.row_lengths[start:end],
                self.topk,
                out_indices=self.output_indices[start:end],
                workspace={"gvr2_workspace": self.topk_workspace},
            )
        if self._tail_n > 0:
            assert self.tail_schedule is not None
            self._compute_schedule(
                self.seq_lens,
                device=self.seq_lens.device,
                next_n=self._tail_n,
                variant="fp8",
                use_gpu_kernel=True,
                out=self.tail_schedule,
            )
            tail_logits = self.logits[: self._tail_n]
            self._fp8_paged_mqa_logits(
                self.q_fp8[full_end:].view(1, self._tail_n, self.n_heads_pad, _INDEX_DIM),
                self._kv_view,
                self.weights_fp32[full_end:],
                self.block_tables,
                self.seq_lens,
                self.max_seq_len,
                schedule_meta=self.tail_schedule,
                out=tail_logits,
            )
            self._top_k_varlen(
                tail_logits,
                self.row_lengths[full_end:],
                self.topk,
                out_indices=self.output_indices[full_end:],
                workspace={"gvr2_workspace": self.topk_workspace},
            )

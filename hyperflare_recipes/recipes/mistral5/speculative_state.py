# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Speculative verification and rollback state for Mistral 5's hybrid 32-GDP + 8-SparseMQA + 1-MTP model.

Coordinates zero-host-sync, CUDA-graph-capturable state recovery across all 32
Gated DeltaProduct (GDP) layers and the 1-layer depth-3 MTP drafter:

1. ``GDPSpeculativeRecords``: stacked FP32 per-token Householder-3 correction
   records (``delta_cache``, ``k_cache``, ``decay_cache``) consumed by
   ``b12x.sequence.gdp_decode`` with ``recover_speculative_state=True`` and
   committed across all 32 layers in a single launch via
   ``gdp_decode.run_multi_layer_commit``.
2. ``ConvSpeculativeState``: 32-layer causal short-conv history snapshot
   (``[32, max_seqs, 3, conv_dim]`` BF16) and single-launch rollback/commit for
   every ``accepted_len in (0, 1, 2, 3, 4)``. Supports both standard 3-column
   conv caches (``[slots, 3, C]`` or ``[slots, C, 3]`` via recorded pre-conv
   verify inputs) and ``b12x.sequence.short_conv`` speculative-tail caches
   (``[slots, C, 3 + max_spec]``).
3. ``Mistral5SpeculativeState``: unified holder exposing Helios speculative
   buffers (``draft_tokens``, ``verify_tokens``, ``accepted_lens``,
   ``previous_accepted``, ``last_hidden``, ``mtp_positions``, and recovery
   caches) plus the exact prepare/commit sequence for target verification.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from b12x.preparation import Plan, PreparationSession, PreparedCall
from b12x.sequence import gdp_decode

from hyperflare_recipes.components.parallel import TensorParallelShard
from ignition.preparation.scratch import ScratchArena, planned_scratch, prime_owners
from ignition.preparation.triton import launch_triton, prepare_triton
from ignition.preparation.tuning import declare, register_finalizer

from .config import Mistral5Config
from .gdp import _gdp_benchmark_call

MAX_VERIFY_WIDTH = 4
MTP_DEPTH = 3
GDP_CONV_KERNEL_SIZE = 4
GDP_CONV_STATE_LEN = 3
GDP_NUM_HOUSEHOLDER = 3
GDP_KEY_HEAD_DIM = 128
GDP_VALUE_HEAD_DIM = 64


# ---------------------------------------------------------------------------
# Triton kernels for 32-layer short-conv snapshot, verify, and rollback/commit
# ---------------------------------------------------------------------------


@triton.jit
def _snapshot_conv_history_32l_kernel(
    conv_base_addrs_ptr,
    conv_slot_strides_ptr,
    source_slots_ptr,
    num_seqs_ptr,
    snapshot_ptr,
    snap_layer_stride,
    snap_row_stride,
    snap_pos_stride,
    NUM_LAYERS: tl.constexpr,
    MAX_SEQS: tl.constexpr,
    CONV_DIM: tl.constexpr,
    STATE_LEN: tl.constexpr,
    POS_STRIDE: tl.constexpr,
    CHAN_STRIDE: tl.constexpr,
    HAS_NULL_SLOT: tl.constexpr,
    NULL_SLOT: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Snapshot pre-verify causal short-conv history across all 32 GDP layers in one launch."""
    lr = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    layer = lr // MAX_SEQS
    row = lr % MAX_SEQS
    if layer >= NUM_LAYERS:
        return
    num_seqs = tl.load(num_seqs_ptr).to(tl.int32)
    if row >= num_seqs:
        return
    slot = tl.load(source_slots_ptr + row).to(tl.int64)
    invalid = (slot < 0) | (HAS_NULL_SLOT & (slot == NULL_SLOT))
    if invalid:
        return

    c = tile * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c < CONV_DIM
    base_ptr = tl.load(conv_base_addrs_ptr + layer).to(tl.pointer_type(tl.bfloat16))
    slot_stride = tl.load(conv_slot_strides_ptr + layer).to(tl.int64)
    src_base = slot * slot_stride + c * CHAN_STRIDE
    dst_base = layer * snap_layer_stride + row * snap_row_stride + c

    for pos in tl.static_range(STATE_LEN):
        val = tl.load(base_ptr + src_base + pos * POS_STRIDE, mask=c_mask, other=0.0)
        tl.store(snapshot_ptr + dst_base + pos * snap_pos_stride, val, mask=c_mask)


@triton.jit
def _record_conv_verify_inputs_kernel(
    raw_inputs_ptr,
    query_start_loc_ptr,
    num_seqs_ptr,
    verify_inputs_ptr,
    raw_row_stride,
    ver_row_stride,
    ver_step_stride,
    MAX_SEQS: tl.constexpr,
    MAX_WIDTH: tl.constexpr,
    CONV_DIM: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Capture packed pre-conv verification inputs into [row, step, conv_dim] staging."""
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    if row >= MAX_SEQS:
        return
    num_seqs = tl.load(num_seqs_ptr).to(tl.int32)
    if row >= num_seqs:
        return
    start = tl.load(query_start_loc_ptr + row).to(tl.int64)
    end = tl.load(query_start_loc_ptr + row + 1).to(tl.int64)
    length = end - start

    c = tile * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c < CONV_DIM
    for step in tl.static_range(MAX_WIDTH):
        active = (step < length) & c_mask
        val = tl.load(raw_inputs_ptr + (start + step) * raw_row_stride + c, mask=active, other=0.0)
        tl.store(verify_inputs_ptr + row * ver_row_stride + step * ver_step_stride + c, val, mask=active)


@triton.jit
def _verify_layer_short_conv_kernel(
    raw_inputs_ptr,
    conv_weight_ptr,
    conv_bias_ptr,
    conv_state_ptr,
    query_start_loc_ptr,
    source_slots_ptr,
    state_is_fresh_ptr,
    num_seqs_ptr,
    out_ptr,
    verify_inputs_ptr,
    raw_row_stride,
    out_row_stride,
    state_slot_stride,
    ver_row_stride,
    ver_step_stride,
    MAX_SEQS: tl.constexpr,
    MAX_WIDTH: tl.constexpr,
    CONV_DIM: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    STATE_LEN: tl.constexpr,
    POS_STRIDE: tl.constexpr,
    CHAN_STRIDE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_FRESH: tl.constexpr,
    HAS_NULL_SLOT: tl.constexpr,
    NULL_SLOT: tl.constexpr,
    ROUND_BEFORE_SILU: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Run causal depthwise conv1d + SiLU for verification without mutating conv_state.

    Records the raw pre-conv verification inputs into ``verify_inputs_ptr`` so
    that the single-launch 32-layer commit kernel can advance or roll back
    ``conv_state`` for any ``accepted_len in [0, MAX_WIDTH]``.
    """
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    if row >= MAX_SEQS:
        return
    num_seqs = tl.load(num_seqs_ptr).to(tl.int32)
    if row >= num_seqs:
        return
    start = tl.load(query_start_loc_ptr + row).to(tl.int64)
    end = tl.load(query_start_loc_ptr + row + 1).to(tl.int64)
    length = end - start
    if length <= 0:
        return

    slot = tl.load(source_slots_ptr + row).to(tl.int64)
    live = (slot >= 0) & ~(HAS_NULL_SLOT & (slot == NULL_SLOT))
    fresh = tl.load(state_is_fresh_ptr + row).to(tl.int1) if HAS_FRESH else False

    c = tile * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c < CONV_DIM
    state_base = slot * state_slot_stride + c * CHAN_STRIDE

    # Load pre-verify history [h0, h1, h2].
    h0 = tl.load(conv_state_ptr + state_base + 0 * POS_STRIDE, mask=live & ~fresh & c_mask, other=0.0).to(tl.float32)
    h1 = tl.load(conv_state_ptr + state_base + 1 * POS_STRIDE, mask=live & ~fresh & c_mask, other=0.0).to(tl.float32)
    h2 = tl.load(conv_state_ptr + state_base + 2 * POS_STRIDE, mask=live & ~fresh & c_mask, other=0.0).to(tl.float32)

    # Load conv weights [C, 4] and optional bias.
    w0 = tl.load(conv_weight_ptr + c * KERNEL_SIZE + 0, mask=c_mask, other=0.0).to(tl.float32)
    w1 = tl.load(conv_weight_ptr + c * KERNEL_SIZE + 1, mask=c_mask, other=0.0).to(tl.float32)
    w2 = tl.load(conv_weight_ptr + c * KERNEL_SIZE + 2, mask=c_mask, other=0.0).to(tl.float32)
    w3 = tl.load(conv_weight_ptr + c * KERNEL_SIZE + 3, mask=c_mask, other=0.0).to(tl.float32)
    bias = tl.load(conv_bias_ptr + c, mask=c_mask, other=0.0).to(tl.float32) if HAS_BIAS else 0.0

    # Stream up to MAX_WIDTH tokens, recording raw pre-conv inputs and computing conv1d + SiLU.
    for step in tl.static_range(MAX_WIDTH):
        in_step = step < length
        x_raw = tl.load(raw_inputs_ptr + (start + step) * raw_row_stride + c, mask=in_step & c_mask, other=0.0)
        tl.store(
            verify_inputs_ptr + row * ver_row_stride + step * ver_step_stride + c,
            x_raw,
            mask=in_step & c_mask,
        )
        x_f32 = x_raw.to(tl.float32)
        acc = h0 * w0 + h1 * w1 + h2 * w2 + x_f32 * w3 + bias
        conv = acc.to(tl.bfloat16).to(tl.float32) if ROUND_BEFORE_SILU else acc
        act = (conv * tl.sigmoid(conv)).to(tl.bfloat16)
        tl.store(
            out_ptr + (start + step) * out_row_stride + c,
            tl.where(live, act, 0.0).to(tl.bfloat16),
            mask=in_step & c_mask,
        )
        h0 = h1
        h1 = h2
        h2 = x_f32


@triton.jit
def _commit_conv_history_32l_kernel(
    conv_base_addrs_ptr,
    conv_slot_strides_ptr,
    snapshot_ptr,
    verify_inputs_ptr,
    final_slots_ptr,
    accepted_lens_ptr,
    num_seqs_ptr,
    snap_layer_stride,
    snap_row_stride,
    snap_pos_stride,
    ver_layer_stride,
    ver_row_stride,
    ver_step_stride,
    NUM_LAYERS: tl.constexpr,
    MAX_SEQS: tl.constexpr,
    MAX_WIDTH: tl.constexpr,
    CONV_DIM: tl.constexpr,
    STATE_LEN: tl.constexpr,
    POS_STRIDE: tl.constexpr,
    CHAN_STRIDE: tl.constexpr,
    HAS_NULL_SLOT: tl.constexpr,
    NULL_SLOT: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Commit or roll back 32-layer causal short-conv history for accepted_len in [0, 4].

    Given pre-verify snapshot ``[h0, h1, h2]`` and verify raw inputs
    ``[x0, x1, x2, x3]``, writes the 3-element window starting at index
    ``k = clamp(accepted_len, 0, MAX_WIDTH)`` of ``[h0, h1, h2, x0, x1, x2, x3]``
    into ``conv_state[final_slot]`` across all 32 GDP layers in a single launch.
    """
    lr = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    layer = lr // MAX_SEQS
    row = lr % MAX_SEQS
    if layer >= NUM_LAYERS:
        return
    num_seqs = tl.load(num_seqs_ptr).to(tl.int32)
    if row >= num_seqs:
        return
    dst_slot = tl.load(final_slots_ptr + row).to(tl.int64)
    if (dst_slot < 0) | (HAS_NULL_SLOT & (dst_slot == NULL_SLOT)):
        return
    k = tl.load(accepted_lens_ptr + row).to(tl.int32)
    k = tl.minimum(tl.maximum(k, 0), MAX_WIDTH)

    c = tile * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c < CONV_DIM
    snap_base = layer * snap_layer_stride + row * snap_row_stride + c
    ver_base = layer * ver_layer_stride + row * ver_row_stride + c

    base_ptr = tl.load(conv_base_addrs_ptr + layer).to(tl.pointer_type(tl.bfloat16))
    slot_stride = tl.load(conv_slot_strides_ptr + layer).to(tl.int64)
    dst_base = dst_slot * slot_stride + c * CHAN_STRIDE

    for out_pos in tl.static_range(STATE_LEN):
        seq_idx = k + out_pos
        from_snap = seq_idx < STATE_LEN
        snap_idx = tl.minimum(seq_idx, STATE_LEN - 1)
        ver_idx = tl.maximum(seq_idx - STATE_LEN, 0)
        s_val = tl.load(snapshot_ptr + snap_base + snap_idx * snap_pos_stride, mask=from_snap & c_mask, other=0.0)
        v_val = tl.load(verify_inputs_ptr + ver_base + ver_idx * ver_step_stride, mask=(~from_snap) & c_mask, other=0.0)
        chosen = tl.where(from_snap, s_val, v_val)
        tl.store(base_ptr + dst_base + out_pos * POS_STRIDE, chosen, mask=c_mask)


@triton.jit
def _rollback_conv_tail_32l_kernel(
    conv_base_addrs_ptr,
    conv_slot_strides_ptr,
    snapshot_ptr,
    source_slots_ptr,
    final_slots_ptr,
    accepted_lens_ptr,
    num_seqs_ptr,
    snap_layer_stride,
    snap_row_stride,
    snap_pos_stride,
    NUM_LAYERS: tl.constexpr,
    MAX_SEQS: tl.constexpr,
    MAX_WIDTH: tl.constexpr,
    CONV_DIM: tl.constexpr,
    STATE_LEN: tl.constexpr,
    POS_STRIDE: tl.constexpr,
    CHAN_STRIDE: tl.constexpr,
    HAS_NULL_SLOT: tl.constexpr,
    NULL_SLOT: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Commit/rollback 32 layers of b12x short_conv [slots, C, 3 + max_spec] caches in one launch.

    After ``b12x.sequence.short_conv`` speculative verification writes
    ``[h1, h2, x0, x1, x2, x3]`` into columns ``0..5``, restores ``[h0, h1, h2]``
    from ``snapshot`` when ``accepted_len == 0`` or shifts columns
    ``(k - 1) .. (k + 1)`` into ``0..2`` when ``accepted_len == k in 1..4``.
    """
    lr = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    layer = lr // MAX_SEQS
    row = lr % MAX_SEQS
    if layer >= NUM_LAYERS:
        return
    num_seqs = tl.load(num_seqs_ptr).to(tl.int32)
    if row >= num_seqs:
        return
    src_slot = tl.load(source_slots_ptr + row).to(tl.int64)
    dst_slot = tl.load(final_slots_ptr + row).to(tl.int64)
    if (
        (src_slot < 0)
        | (dst_slot < 0)
        | (HAS_NULL_SLOT & ((src_slot == NULL_SLOT) | (dst_slot == NULL_SLOT)))
    ):
        return
    k = tl.load(accepted_lens_ptr + row).to(tl.int32)
    k = tl.minimum(tl.maximum(k, 0), MAX_WIDTH)

    c = tile * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c < CONV_DIM
    base_ptr = tl.load(conv_base_addrs_ptr + layer).to(tl.pointer_type(tl.bfloat16))
    slot_stride = tl.load(conv_slot_strides_ptr + layer).to(tl.int64)
    src_base = src_slot * slot_stride + c * CHAN_STRIDE
    dst_base = dst_slot * slot_stride + c * CHAN_STRIDE
    snap_base = layer * snap_layer_stride + row * snap_row_stride + c

    # Load all three committed columns into registers before writing dst_slot to avoid aliasing.
    is_zero = k == 0
    shift = tl.maximum(k - 1, 0)
    v0 = tl.where(
        is_zero,
        tl.load(snapshot_ptr + snap_base + 0 * snap_pos_stride, mask=is_zero & c_mask, other=0.0),
        tl.load(base_ptr + src_base + (shift + 0) * POS_STRIDE, mask=(~is_zero) & c_mask, other=0.0),
    )
    v1 = tl.where(
        is_zero,
        tl.load(snapshot_ptr + snap_base + 1 * snap_pos_stride, mask=is_zero & c_mask, other=0.0),
        tl.load(base_ptr + src_base + (shift + 1) * POS_STRIDE, mask=(~is_zero) & c_mask, other=0.0),
    )
    v2 = tl.where(
        is_zero,
        tl.load(snapshot_ptr + snap_base + 2 * snap_pos_stride, mask=is_zero & c_mask, other=0.0),
        tl.load(base_ptr + src_base + (shift + 2) * POS_STRIDE, mask=(~is_zero) & c_mask, other=0.0),
    )
    tl.store(base_ptr + dst_base + 0 * POS_STRIDE, v0, mask=c_mask)
    tl.store(base_ptr + dst_base + 1 * POS_STRIDE, v1, mask=c_mask)
    tl.store(base_ptr + dst_base + 2 * POS_STRIDE, v2, mask=c_mask)


@triton.jit
def _commit_last_hidden_kernel(
    target_hidden_ptr,
    query_start_loc_ptr,
    final_slots_ptr,
    accepted_lens_ptr,
    num_seqs_ptr,
    last_hidden_ptr,
    previous_accepted_ptr,
    target_stride,
    last_stride,
    MAX_SEQS: tl.constexpr,
    MAX_TOKENS: tl.constexpr,
    DIM: tl.constexpr,
    HAS_NULL_SLOT: tl.constexpr,
    NULL_SLOT: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Copy each request's accepted-last target post-norm hidden into last_hidden[slot]."""
    row = tl.program_id(0).to(tl.int64)
    if row >= MAX_SEQS:
        return
    num_seqs = tl.load(num_seqs_ptr).to(tl.int32)
    if row >= num_seqs:
        return
    slot = tl.load(final_slots_ptr + row).to(tl.int64)
    if (slot < 0) | (HAS_NULL_SLOT & (slot == NULL_SLOT)):
        return
    accepted = tl.load(accepted_lens_ptr + row).to(tl.int32)
    tl.store(previous_accepted_ptr + slot, accepted)
    if accepted <= 0:
        return
    offset = tl.load(query_start_loc_ptr + row).to(tl.int64) + accepted - 1
    if (offset < 0) | (offset >= MAX_TOKENS):
        return
    cols = tl.arange(0, BLOCK_D)
    mask = cols < DIM
    h = tl.load(target_hidden_ptr + offset * target_stride + cols, mask=mask, other=0.0)
    tl.store(last_hidden_ptr + slot * last_stride + cols, h, mask=mask)


# ---------------------------------------------------------------------------
# Public speculative record and state containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GDPSpeculativeRecords:
    """Stacked FP32 GDP recovery caches across all 32 Gated DeltaProduct layers.

    Shapes:
    - ``delta_cache``: ``[num_layers, max_seqs, local_heads, max_width, 3, 64]`` FP32.
    - ``k_cache``: ``[num_layers, max_seqs, local_heads, max_width, 3, 128]`` FP32.
    - ``decay_cache``: ``[num_layers, max_seqs, local_heads, max_width]`` FP32.
    """

    delta_cache: torch.Tensor
    k_cache: torch.Tensor
    decay_cache: torch.Tensor

    @classmethod
    def allocate(
        cls,
        num_layers: int,
        max_seqs: int,
        local_heads: int,
        device: torch.device | str,
        *,
        max_width: int = MAX_VERIFY_WIDTH,
        num_householder: int = GDP_NUM_HOUSEHOLDER,
    ) -> GDPSpeculativeRecords:
        if any(
            type(v) is not int or v <= 0
            for v in (num_layers, max_seqs, local_heads, max_width, num_householder)
        ):
            raise ValueError("GDPSpeculativeRecords dimensions must be positive integers")
        dev = torch.device(device)
        delta_cache = torch.zeros(
            (num_layers, max_seqs, local_heads, max_width, num_householder, GDP_VALUE_HEAD_DIM),
            dtype=torch.float32,
            device=dev,
        )
        k_cache = torch.zeros(
            (num_layers, max_seqs, local_heads, max_width, num_householder, GDP_KEY_HEAD_DIM),
            dtype=torch.float32,
            device=dev,
        )
        decay_cache = torch.zeros(
            (num_layers, max_seqs, local_heads, max_width),
            dtype=torch.float32,
            device=dev,
        )
        return cls(delta_cache=delta_cache, k_cache=k_cache, decay_cache=decay_cache)

    @property
    def num_layers(self) -> int:
        return int(self.delta_cache.shape[0])

    @property
    def max_seqs(self) -> int:
        return int(self.delta_cache.shape[1])

    @property
    def local_heads(self) -> int:
        return int(self.delta_cache.shape[2])

    @property
    def max_width(self) -> int:
        return int(self.delta_cache.shape[3])

    @property
    def nbytes(self) -> int:
        return self.delta_cache.nbytes + self.k_cache.nbytes + self.decay_cache.nbytes

    def layer(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(delta_cache[i], k_cache[i], decay_cache[i])`` for one GDP layer."""
        return (self.delta_cache[layer_idx], self.k_cache[layer_idx], self.decay_cache[layer_idx])

    def zero_(self) -> None:
        """Clear all recorded GDP speculative corrections."""
        self.delta_cache.zero_()
        self.k_cache.zero_()
        self.decay_cache.zero_()


class ConvSpeculativeState:
    """32-layer causal short-conv snapshot and accepted-length rollback/commit state.

    Maintains ``snapshot [32, max_seqs, 3, conv_dim]`` BF16 and
    ``verify_inputs [32, max_seqs, max_width, conv_dim]`` BF16 so all 32 GDP
    layers snapshot and commit/roll back in single CUDA launches with zero host
    syncs across every ``accepted_len in (0, 1, 2, 3, 4)``.
    """

    def __init__(
        self,
        *,
        num_layers: int,
        max_seqs: int,
        conv_dim: int,
        device: torch.device | str,
        max_width: int = MAX_VERIFY_WIDTH,
        state_len: int = GDP_CONV_STATE_LEN,
        null_state_index: int | None = None,
        allocate_verify_inputs: bool = True,
    ) -> None:
        if any(type(v) is not int or v <= 0 for v in (num_layers, max_seqs, conv_dim, max_width, state_len)):
            raise ValueError("ConvSpeculativeState dimensions must be positive integers")
        if state_len != GDP_CONV_STATE_LEN:
            raise ValueError(f"Mistral 5 GDP short-conv requires state_len={GDP_CONV_STATE_LEN}, got {state_len}")
        self.num_layers = num_layers
        self.max_seqs = max_seqs
        self.conv_dim = conv_dim
        self.max_width = max_width
        self.state_len = state_len
        self.null_state_index = null_state_index
        self.device = torch.device(device)

        self.snapshot = torch.zeros(
            (num_layers, max_seqs, state_len, conv_dim), dtype=torch.bfloat16, device=self.device
        )
        self.verify_inputs: torch.Tensor | None = (
            torch.zeros((num_layers, max_seqs, max_width, conv_dim), dtype=torch.bfloat16, device=self.device)
            if allocate_verify_inputs
            else None
        )
        self.conv_base_addrs = torch.zeros((num_layers,), dtype=torch.int64, device=self.device)
        self.conv_slot_strides = torch.zeros((num_layers,), dtype=torch.int64, device=self.device)

        self._bound_states: tuple[torch.Tensor, ...] = ()
        self._pos_stride: int = 0
        self._chan_stride: int = 0
        self._state_cols: int = 0
        self._block_c = 256
        self._grid_32l = (num_layers * max_seqs, triton.cdiv(conv_dim, self._block_c), 1)
        self._grid_1l = (max_seqs, triton.cdiv(conv_dim, self._block_c), 1)

        self._snap_prog = None
        self._snap_opts: dict[str, object] = {}
        self._commit_prog = None
        self._commit_opts: dict[str, object] = {}
        self._tail_prog = None
        self._tail_opts: dict[str, object] = {}
        self._record_prog = None
        self._record_opts: dict[str, object] = {}
        self._verify_prog_cache: dict[tuple[bool, bool, bool], tuple[object, dict[str, object]]] = {}

    @property
    def nbytes(self) -> int:
        total = self.snapshot.nbytes + self.conv_base_addrs.nbytes + self.conv_slot_strides.nbytes
        if self.verify_inputs is not None:
            total += self.verify_inputs.nbytes
        return total

    def bind_conv_states(
        self,
        conv_states: Sequence[torch.Tensor] | torch.Tensor,
        *,
        index_dtype: torch.dtype = torch.int32,
    ) -> None:
        """Bind persistent conv_state tensors across all 32 GDP layers and precompile kernels.

        Accepts either a stacked 4D tensor ``[32, slots, 3, conv_dim]`` /
        ``[32, slots, conv_dim, cols]`` or a sequence of 32 3D tensors
        ``[slots, 3, conv_dim]`` / ``[slots, conv_dim, cols]`` (BF16).
        """
        if isinstance(conv_states, torch.Tensor):
            if conv_states.ndim != 4 or int(conv_states.shape[0]) != self.num_layers:
                raise ValueError(f"Stacked conv_states must have leading dim {self.num_layers}")
            layers = tuple(conv_states[i] for i in range(self.num_layers))
        else:
            layers = tuple(conv_states)
            if len(layers) != self.num_layers:
                raise ValueError(f"Expected {self.num_layers} conv_state tensors, got {len(layers)}")

        first = layers[0]
        if first.ndim != 3 or first.dtype != torch.bfloat16 or first.device != self.device:
            raise ValueError("Each conv_state must be a 3D BF16 tensor on the state device")

        d1, d2 = int(first.shape[1]), int(first.shape[2])
        if d1 == self.state_len and d2 == self.conv_dim:
            pos_stride, chan_stride, state_cols = int(first.stride(1)), int(first.stride(2)), self.state_len
        elif d1 == self.conv_dim and d2 >= self.state_len:
            pos_stride, chan_stride, state_cols = int(first.stride(2)), int(first.stride(1)), d2
        else:
            raise ValueError(
                f"Unsupported conv_state shape {tuple(first.shape)} for state_len={self.state_len}, "
                f"conv_dim={self.conv_dim}"
            )

        addrs: list[int] = []
        strides: list[int] = []
        for idx, t in enumerate(layers):
            if (
                t.ndim != 3
                or t.dtype != torch.bfloat16
                or t.device != self.device
                or tuple(t.shape[1:]) != tuple(first.shape[1:])
                or (int(t.stride(1)), int(t.stride(2))) != (int(first.stride(1)), int(first.stride(2)))
            ):
                raise ValueError(f"Layer {idx} conv_state layout disagrees with layer 0")
            addrs.append(int(t.data_ptr()))
            strides.append(int(t.stride(0)))

        self._bound_states = layers
        self._pos_stride = pos_stride
        self._chan_stride = chan_stride
        self._state_cols = state_cols
        self.conv_base_addrs.copy_(torch.tensor(addrs, dtype=torch.int64, device=self.device))
        self.conv_slot_strides.copy_(torch.tensor(strides, dtype=torch.int64, device=self.device))

        # Precompile all 32-layer kernels so capture/replay triggers zero JIT compilation.
        has_null = self.null_state_index is not None
        null_val = -1 if self.null_state_index is None else int(self.null_state_index)
        dummy_slots = torch.zeros((self.max_seqs,), dtype=index_dtype, device=self.device)
        dummy_acc = torch.zeros((self.max_seqs,), dtype=torch.int32, device=self.device)
        dummy_nseqs = torch.zeros((1,), dtype=torch.int32, device=self.device)

        self._snap_opts = dict(
            NUM_LAYERS=self.num_layers,
            MAX_SEQS=self.max_seqs,
            CONV_DIM=self.conv_dim,
            STATE_LEN=self.state_len,
            POS_STRIDE=pos_stride,
            CHAN_STRIDE=chan_stride,
            HAS_NULL_SLOT=has_null,
            NULL_SLOT=null_val,
            BLOCK_C=self._block_c,
            num_warps=4,
        )
        self._snap_prog = prepare_triton(
            _snapshot_conv_history_32l_kernel,
            (
                self.conv_base_addrs,
                self.conv_slot_strides,
                dummy_slots,
                dummy_nseqs,
                self.snapshot,
                self.snapshot.stride(0),
                self.snapshot.stride(1),
                self.snapshot.stride(2),
            ),
            self._grid_32l,
            **self._snap_opts,
        ).compiled

        if self.verify_inputs is not None:
            self._commit_opts = dict(
                NUM_LAYERS=self.num_layers,
                MAX_SEQS=self.max_seqs,
                MAX_WIDTH=self.max_width,
                CONV_DIM=self.conv_dim,
                STATE_LEN=self.state_len,
                POS_STRIDE=pos_stride,
                CHAN_STRIDE=chan_stride,
                HAS_NULL_SLOT=has_null,
                NULL_SLOT=null_val,
                BLOCK_C=self._block_c,
                num_warps=4,
            )
            self._commit_prog = prepare_triton(
                _commit_conv_history_32l_kernel,
                (
                    self.conv_base_addrs,
                    self.conv_slot_strides,
                    self.snapshot,
                    self.verify_inputs,
                    dummy_slots,
                    dummy_acc,
                    dummy_nseqs,
                    self.snapshot.stride(0),
                    self.snapshot.stride(1),
                    self.snapshot.stride(2),
                    self.verify_inputs.stride(0),
                    self.verify_inputs.stride(1),
                    self.verify_inputs.stride(2),
                ),
                self._grid_32l,
                **self._commit_opts,
            ).compiled

            dummy_raw = torch.zeros((self.max_seqs * self.max_width, self.conv_dim), dtype=torch.bfloat16, device=self.device)
            dummy_qsl = torch.zeros((self.max_seqs + 1,), dtype=torch.int32, device=self.device)
            self._record_opts = dict(
                MAX_SEQS=self.max_seqs,
                MAX_WIDTH=self.max_width,
                CONV_DIM=self.conv_dim,
                BLOCK_C=self._block_c,
                num_warps=4,
            )
            self._record_prog = prepare_triton(
                _record_conv_verify_inputs_kernel,
                (
                    dummy_raw,
                    dummy_qsl,
                    dummy_nseqs,
                    self.verify_inputs[0],
                    dummy_raw.stride(0),
                    self.verify_inputs[0].stride(0),
                    self.verify_inputs[0].stride(1),
                ),
                self._grid_1l,
                **self._record_opts,
            ).compiled

        if state_cols >= self.state_len + (self.max_width - 1):
            self._tail_opts = dict(
                NUM_LAYERS=self.num_layers,
                MAX_SEQS=self.max_seqs,
                MAX_WIDTH=self.max_width,
                CONV_DIM=self.conv_dim,
                STATE_LEN=self.state_len,
                POS_STRIDE=pos_stride,
                CHAN_STRIDE=chan_stride,
                HAS_NULL_SLOT=has_null,
                NULL_SLOT=null_val,
                BLOCK_C=self._block_c,
                num_warps=4,
            )
            self._tail_prog = prepare_triton(
                _rollback_conv_tail_32l_kernel,
                (
                    self.conv_base_addrs,
                    self.conv_slot_strides,
                    self.snapshot,
                    dummy_slots,
                    dummy_slots,
                    dummy_acc,
                    dummy_nseqs,
                    self.snapshot.stride(0),
                    self.snapshot.stride(1),
                    self.snapshot.stride(2),
                ),
                self._grid_32l,
                **self._tail_opts,
            ).compiled

    def _require_bound(self) -> None:
        if not self._bound_states:
            raise RuntimeError("ConvSpeculativeState requires bind_conv_states() before use")

    @torch.no_grad()
    def snapshot_history(self, source_state_indices: torch.Tensor, num_seqs: torch.Tensor) -> None:
        """Snapshot pre-verify 3-token conv history across all 32 GDP layers in one launch."""
        self._require_bound()
        launch_triton(
            _snapshot_conv_history_32l_kernel,
            self._snap_prog,
            (
                self.conv_base_addrs,
                self.conv_slot_strides,
                source_state_indices,
                num_seqs,
                self.snapshot,
                self.snapshot.stride(0),
                self.snapshot.stride(1),
                self.snapshot.stride(2),
            ),
            self._grid_32l,
            **self._snap_opts,
        )

    @torch.no_grad()
    def record_verify_inputs(
        self,
        layer_idx: int,
        raw_inputs: torch.Tensor,
        query_start_loc: torch.Tensor,
        num_seqs: torch.Tensor,
    ) -> None:
        """Record one GDP layer's raw pre-conv verification inputs for later commit/rollback."""
        self._require_bound()
        if self.verify_inputs is None:
            raise RuntimeError("ConvSpeculativeState was created with allocate_verify_inputs=False")
        layer_buf = self.verify_inputs[layer_idx]
        launch_triton(
            _record_conv_verify_inputs_kernel,
            self._record_prog,
            (
                raw_inputs,
                query_start_loc,
                num_seqs,
                layer_buf,
                raw_inputs.stride(0),
                layer_buf.stride(0),
                layer_buf.stride(1),
            ),
            self._grid_1l,
            **self._record_opts,
        )

    @torch.no_grad()
    def verify_layer_conv(
        self,
        layer_idx: int,
        raw_inputs: torch.Tensor,
        conv_weight: torch.Tensor,
        query_start_loc: torch.Tensor,
        source_state_indices: torch.Tensor,
        num_seqs: torch.Tensor,
        out: torch.Tensor,
        *,
        conv_bias: torch.Tensor | None = None,
        state_is_fresh: torch.Tensor | None = None,
        round_before_silu: bool = True,
    ) -> torch.Tensor:
        """Execute causal conv1d + SiLU verification for one GDP layer without mutating conv_state.

        Records ``raw_inputs`` into ``self.verify_inputs[layer_idx]`` so
        ``commit_history`` can finalize all 32 layers in a single launch.
        """
        self._require_bound()
        if self.verify_inputs is None:
            raise RuntimeError("verify_layer_conv requires allocate_verify_inputs=True")
        conv_state = self._bound_states[layer_idx]
        layer_buf = self.verify_inputs[layer_idx]
        has_bias = conv_bias is not None
        has_fresh = state_is_fresh is not None
        key = (has_bias, has_fresh, bool(round_before_silu))
        bias_arg = conv_bias if conv_bias is not None else conv_weight[:, 0]
        fresh_arg = state_is_fresh if state_is_fresh is not None else num_seqs
        entry = self._verify_prog_cache.get(key)
        if entry is None:
            opts = dict(
                MAX_SEQS=self.max_seqs,
                MAX_WIDTH=self.max_width,
                CONV_DIM=self.conv_dim,
                KERNEL_SIZE=GDP_CONV_KERNEL_SIZE,
                STATE_LEN=self.state_len,
                POS_STRIDE=self._pos_stride,
                CHAN_STRIDE=self._chan_stride,
                HAS_BIAS=has_bias,
                HAS_FRESH=has_fresh,
                HAS_NULL_SLOT=(self.null_state_index is not None),
                NULL_SLOT=(-1 if self.null_state_index is None else int(self.null_state_index)),
                ROUND_BEFORE_SILU=bool(round_before_silu),
                BLOCK_C=self._block_c,
                num_warps=4,
            )
            prog = prepare_triton(
                _verify_layer_short_conv_kernel,
                (
                    raw_inputs,
                    conv_weight,
                    bias_arg,
                    conv_state,
                    query_start_loc,
                    source_state_indices,
                    fresh_arg,
                    num_seqs,
                    out,
                    layer_buf,
                    raw_inputs.stride(0),
                    out.stride(0),
                    conv_state.stride(0),
                    layer_buf.stride(0),
                    layer_buf.stride(1),
                ),
                self._grid_1l,
                **opts,
            ).compiled
            entry = (prog, opts)
            self._verify_prog_cache[key] = entry
        prog, opts = entry
        launch_triton(
            _verify_layer_short_conv_kernel,
            prog,
            (
                raw_inputs,
                conv_weight,
                bias_arg,
                conv_state,
                query_start_loc,
                source_state_indices,
                fresh_arg,
                num_seqs,
                out,
                layer_buf,
                raw_inputs.stride(0),
                out.stride(0),
                conv_state.stride(0),
                layer_buf.stride(0),
                layer_buf.stride(1),
            ),
            self._grid_1l,
            **opts,
        )
        return out

    @torch.no_grad()
    def commit_history(
        self,
        source_state_indices: torch.Tensor,
        accepted_lens: torch.Tensor,
        num_seqs: torch.Tensor,
        *,
        final_state_indices: torch.Tensor | None = None,
    ) -> None:
        """Commit/roll back all 32 GDP layers' conv_state from snapshot + verify_inputs in one launch."""
        self._require_bound()
        if self.verify_inputs is None:
            raise RuntimeError("commit_history requires allocate_verify_inputs=True")
        dst_slots = source_state_indices if final_state_indices is None else final_state_indices
        launch_triton(
            _commit_conv_history_32l_kernel,
            self._commit_prog,
            (
                self.conv_base_addrs,
                self.conv_slot_strides,
                self.snapshot,
                self.verify_inputs,
                dst_slots,
                accepted_lens,
                num_seqs,
                self.snapshot.stride(0),
                self.snapshot.stride(1),
                self.snapshot.stride(2),
                self.verify_inputs.stride(0),
                self.verify_inputs.stride(1),
                self.verify_inputs.stride(2),
            ),
            self._grid_32l,
            **self._commit_opts,
        )

    @torch.no_grad()
    def rollback_speculative_tail(
        self,
        source_state_indices: torch.Tensor,
        accepted_lens: torch.Tensor,
        num_seqs: torch.Tensor,
        *,
        final_state_indices: torch.Tensor | None = None,
    ) -> None:
        """Commit/roll back 32 layers of b12x short_conv [slots, C, 6] caches in one launch."""
        self._require_bound()
        if self._tail_prog is None:
            raise RuntimeError(
                f"rollback_speculative_tail requires conv_state cols >= {self.state_len + self.max_width - 1}, "
                f"got {self._state_cols}"
            )
        dst_slots = source_state_indices if final_state_indices is None else final_state_indices
        launch_triton(
            _rollback_conv_tail_32l_kernel,
            self._tail_prog,
            (
                self.conv_base_addrs,
                self.conv_slot_strides,
                self.snapshot,
                source_state_indices,
                dst_slots,
                accepted_lens,
                num_seqs,
                self.snapshot.stride(0),
                self.snapshot.stride(1),
                self.snapshot.stride(2),
            ),
            self._grid_32l,
            **self._tail_opts,
        )


# ---------------------------------------------------------------------------
# Unified Mistral5SpeculativeState coordinator
# ---------------------------------------------------------------------------


class Mistral5SpeculativeState:
    """Unified speculative verification & rollback coordinator for Mistral 5.

    Manages all speculative state for the hybrid 32-GDP + 8-SparseMQA + 1-MTP
    architecture:
    - Stacked 32-layer GDP recovery records + single-launch
      ``b12x.sequence.gdp_decode.run_multi_layer_commit``.
    - 32-layer short-conv causal history snapshot & accepted-length rollback
      across every ``accepted_len in (0, 1, 2, 3, 4)``.
    - Helios speculative proposal/verification buffers (``draft_tokens``,
      ``verify_tokens``, ``accepted_lens``, ``previous_accepted``,
      ``last_hidden``, ``mtp_positions``).

    All prepare and commit operations execute with zero host syncs and zero
    dynamic allocations so they capture cleanly inside ``torch.cuda.CUDAGraph``.
    """

    def __init__(
        self,
        config: Mistral5Config,
        *,
        max_seqs: int,
        max_state_slots: int,
        device: torch.device | str,
        max_width: int = MAX_VERIFY_WIDTH,
        shard: TensorParallelShard | None = None,
        null_state_index: int | None = None,
        state_indices_dtype: torch.dtype = torch.int32,
        allocate_conv_verify_inputs: bool = True,
        session: PreparationSession | None = None,
        workspace: ScratchArena | None = None,
        name: str = "mistral5.speculative",
    ) -> None:
        if state_indices_dtype not in (torch.int32, torch.int64):
            raise ValueError(f"state_indices_dtype must be int32 or int64, got {state_indices_dtype}")
        if max_seqs <= 0 or max_state_slots <= 0 or max_width <= 0:
            raise ValueError("Mistral5SpeculativeState capacities must be positive integers")

        self.config = config
        self.device = torch.device(device)
        self.max_seqs = int(max_seqs)
        self.max_state_slots = int(max_state_slots)
        self.max_width = int(max_width)
        self.max_tokens = self.max_seqs * self.max_width
        self.shard = TensorParallelShard(0, 1) if shard is None else shard
        self.null_state_index = null_state_index
        self.state_indices_dtype = state_indices_dtype

        gdp_blocks = tuple(spec for spec in config.blocks if spec.is_gdp)
        sparse_blocks = tuple(spec for spec in config.blocks if spec.is_sparse_mqa)
        self.num_gdp_layers = len(gdp_blocks)
        self.num_sparse_mqa_layers = len(sparse_blocks)
        if self.num_gdp_layers <= 0:
            raise ValueError("Mistral5Config contains no GDP layers")

        head_first, head_last = self.shard.partition(config.gdp.n_v_heads)
        self.local_heads = head_last - head_first
        self.num_householder = config.gdp.num_householder
        conv_first, conv_last = self.shard.partition(config.gdp.conv_dim, alignment=config.gdp.v_head_dim)
        self.local_conv_dim = conv_last - conv_first
        self.mtp_depth = config.mtp.depth if config.mtp is not None else MTP_DEPTH

        # Stacked 32-layer GDP recovery records and short-conv snapshot/rollback state.
        self.gdp_records = GDPSpeculativeRecords.allocate(
            self.num_gdp_layers,
            self.max_seqs,
            self.local_heads,
            self.device,
            max_width=self.max_width,
            num_householder=self.num_householder,
        )
        self.conv_state = ConvSpeculativeState(
            num_layers=self.num_gdp_layers,
            max_seqs=self.max_seqs,
            conv_dim=self.local_conv_dim,
            device=self.device,
            max_width=self.max_width,
            state_len=config.gdp.conv_kernel_size - 1,
            null_state_index=null_state_index,
            allocate_verify_inputs=allocate_conv_verify_inputs,
        )

        # Device-resident Helios speculative contract buffers.
        self.draft_tokens = torch.zeros((self.max_seqs, self.mtp_depth), dtype=torch.int64, device=self.device)
        self.verify_tokens = torch.zeros((self.max_seqs, self.max_width), dtype=torch.int64, device=self.device)
        self.accepted_lens = torch.zeros((self.max_seqs,), dtype=torch.int32, device=self.device)
        self.previous_accepted = torch.ones((self.max_state_slots,), dtype=torch.int32, device=self.device)
        self.last_hidden = torch.zeros((self.max_state_slots, config.dim), dtype=torch.bfloat16, device=self.device)
        self.mtp_positions = torch.zeros((self.max_state_slots,), dtype=torch.int64, device=self.device)

        # Persistent device descriptors and fixed commit inputs for CUDA-graph capture.
        self.gdp_state_base_addrs = torch.zeros((self.num_gdp_layers,), dtype=torch.int64, device=self.device)
        self.gdp_state_slot_strides = torch.zeros((self.num_gdp_layers,), dtype=torch.int64, device=self.device)
        self.source_state_indices = torch.zeros((self.max_seqs,), dtype=state_indices_dtype, device=self.device)
        self.final_state_indices = torch.zeros((self.max_seqs,), dtype=state_indices_dtype, device=self.device)
        self.num_seqs = torch.zeros((1,), dtype=torch.int32, device=self.device)

        # Prepare b12x.sequence.gdp_decode plan with recover_speculative_state=True.
        self.gdp_caps = gdp_decode.Caps(
            device=self.device,
            max_tokens=self.max_tokens,
            max_seqs=self.max_seqs,
            max_state_slots=self.max_state_slots,
            heads=self.local_heads,
            num_householder=self.num_householder,
            key_head_dim=config.gdp.qk_head_dim,
            value_head_dim=config.gdp.v_head_dim,
            max_width=self.max_width,
            model_dtype=torch.bfloat16,
            state_dtype=torch.float32,
            qk_l2norm=True,
            fused_gate=True,
            null_state_index=null_state_index,
            recover_speculative_state=True,
        )

        # Construct lightweight template operands for GDP plan preparation.
        prime_q = torch.zeros((self.max_tokens, self.local_heads, config.gdp.qk_head_dim), dtype=torch.bfloat16, device=self.device)
        prime_k = torch.zeros(
            (self.max_tokens, self.local_heads, self.num_householder, config.gdp.qk_head_dim),
            dtype=torch.bfloat16,
            device=self.device,
        )
        prime_v = torch.zeros(
            (self.max_tokens, self.local_heads, self.num_householder, config.gdp.v_head_dim),
            dtype=torch.bfloat16,
            device=self.device,
        )
        prime_a = torch.zeros((self.max_tokens, self.local_heads), dtype=torch.bfloat16, device=self.device)
        prime_b = torch.zeros((self.max_tokens, self.local_heads, self.num_householder), dtype=torch.bfloat16, device=self.device)
        prime_a_log = torch.zeros((self.local_heads,), dtype=torch.float32, device=self.device)
        prime_dt_bias = torch.zeros((self.local_heads,), dtype=torch.float32, device=self.device)
        prime_state = torch.zeros(
            (self.max_state_slots, self.local_heads, config.gdp.v_head_dim, config.gdp.qk_head_dim),
            dtype=torch.float32,
            device=self.device,
        )
        prime_qsl = torch.zeros((self.max_seqs + 1,), dtype=torch.int32, device=self.device)
        prime_slots = torch.zeros((self.max_seqs,), dtype=state_indices_dtype, device=self.device)
        prime_nseqs = torch.zeros((1,), dtype=torch.int32, device=self.device)
        prime_ntoks = torch.zeros((1,), dtype=torch.int32, device=self.device)
        prime_out = torch.zeros((self.max_tokens, self.local_heads, config.gdp.v_head_dim), dtype=torch.bfloat16, device=self.device)
        d0, k0, g0 = self.gdp_records.layer(0)

        inv = gdp_decode.invocation_from_tensors(
            a=prime_a,
            b=prime_b,
            state_indices=prime_slots,
            A_log=prime_a_log,
            dt_bias=prime_dt_bias,
        )
        self.gdp_plan: Plan = gdp_decode.plan(self.gdp_caps, invocation=inv)

        self._owned_session: PreparationSession | None = None
        if session is None:
            self._owned_session = PreparationSession(device=self.device, autotune=False, compile_workers=0)
            active_session = self._owned_session
        else:
            active_session = session

        self.workspace = ScratchArena(self.device) if workspace is None else workspace

        prime_args: dict[str, torch.Tensor | None] = {
            "q": prime_q,
            "k": prime_k,
            "v": prime_v,
            "a": prime_a,
            "b": prime_b,
            "A_log": prime_a_log,
            "dt_bias": prime_dt_bias,
            "recurrent_state": prime_state,
            "query_start_loc": prime_qsl,
            "state_indices": prime_slots,
            "num_seqs": prime_nseqs,
            "num_tokens": prime_ntoks,
            "output": prime_out,
            "delta_cache": d0,
            "k_cache": k0,
            "decay_cache": g0,
        }

        def _prepare_gdp(state):
            sc = planned_scratch(state.layout.scratch_specs(), self.workspace)
            bd = state.bind(_plan=self.gdp_plan, scratch=sc, **prime_args)
            return PreparedCall(
                run=lambda: state.run(bd, decay_lower_bound=config.gdp.decay_lower_bound),
                owners=prime_owners(self.workspace, sc, bd),
            )

        def _benchmark_gdp(state):
            return _gdp_benchmark_call(
                state,
                args=prime_args,
                session=active_session,
                name=f"{name}.gdp_verify",
                mode="verify",
                max_width=self.max_width,
                workspace=self.workspace,
                run_options={"decay_lower_bound": config.gdp.decay_lower_bound},
            )

        declare(
            active_session,
            (
                self.gdp_plan.request(
                    name=f"{name}.gdp_verify",
                    prepare_call=_prepare_gdp,
                    benchmark_call=_benchmark_gdp,
                ),
            ),
        )
        self.gdp_scratch: tuple[torch.Tensor, ...] | torch.Tensor = ()
        self._multi_commit_binding: gdp_decode.MultiLayerCommitBinding | None = None
        self._bound_recurrent_states: tuple[torch.Tensor, ...] = ()

        def _finalize_gdp_scratch():
            self.gdp_scratch = planned_scratch(self.gdp_plan.scratch_specs(), self.workspace)
            if self._bound_recurrent_states:
                self._rebuild_multi_commit_binding()

        register_finalizer(active_session, _finalize_gdp_scratch, workspace=self.workspace)

        # Prepare last_hidden commit kernel.
        self._hidden_opts = dict(
            MAX_SEQS=self.max_seqs,
            MAX_TOKENS=self.max_tokens,
            DIM=config.dim,
            HAS_NULL_SLOT=(null_state_index is not None),
            NULL_SLOT=(-1 if null_state_index is None else int(null_state_index)),
            BLOCK_D=triton.next_power_of_2(config.dim),
            num_warps=8,
        )
        dummy_target_hid = torch.zeros((self.max_tokens, config.dim), dtype=torch.bfloat16, device=self.device)
        self._hidden_prog = prepare_triton(
            _commit_last_hidden_kernel,
            (
                dummy_target_hid,
                prime_qsl,
                self.final_state_indices,
                self.accepted_lens,
                self.num_seqs,
                self.last_hidden,
                self.previous_accepted,
                dummy_target_hid.stride(0),
                self.last_hidden.stride(0),
            ),
            (self.max_seqs, 1, 1),
            **self._hidden_opts,
        ).compiled

    def close(self) -> None:
        """Release an internally owned PreparationSession."""
        if self._owned_session is not None:
            self._owned_session.close()
            self._owned_session = None

    def __enter__(self) -> Mistral5SpeculativeState:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @property
    def nbytes(self) -> int:
        return (
            self.gdp_records.nbytes
            + self.conv_state.nbytes
            + self.draft_tokens.nbytes
            + self.verify_tokens.nbytes
            + self.accepted_lens.nbytes
            + self.previous_accepted.nbytes
            + self.last_hidden.nbytes
            + self.mtp_positions.nbytes
            + self.gdp_state_base_addrs.nbytes
            + self.gdp_state_slot_strides.nbytes
        )

    def _rebuild_multi_commit_binding(self) -> None:
        self._multi_commit_binding = gdp_decode.bind_multi_layer_commit(
            self.gdp_plan,
            scratch=self.gdp_scratch,
            state_base_addrs=self.gdp_state_base_addrs,
            state_slot_strides=self.gdp_state_slot_strides,
            delta_cache=self.gdp_records.delta_cache,
            k_cache=self.gdp_records.k_cache,
            decay_cache=self.gdp_records.decay_cache,
            source_state_indices=self.source_state_indices,
            final_state_indices=self.final_state_indices,
            accepted_lens=self.accepted_lens,
            num_seqs=self.num_seqs,
        )

    def bind_recurrent_states(self, recurrent_states: Sequence[torch.Tensor] | torch.Tensor) -> None:
        """Bind persistent FP32 recurrent states across all 32 GDP layers for single-launch commit."""
        if isinstance(recurrent_states, torch.Tensor):
            if recurrent_states.ndim != 5 or int(recurrent_states.shape[0]) != self.num_gdp_layers:
                raise ValueError(f"Stacked recurrent_states must have leading dim {self.num_gdp_layers}")
            layers = tuple(recurrent_states[i] for i in range(self.num_gdp_layers))
        else:
            layers = tuple(recurrent_states)
            if len(layers) != self.num_gdp_layers:
                raise ValueError(f"Expected {self.num_gdp_layers} recurrent_state tensors, got {len(layers)}")

        expected_tail = (self.local_heads, self.config.gdp.v_head_dim, self.config.gdp.qk_head_dim)
        addrs: list[int] = []
        strides: list[int] = []
        for idx, state in enumerate(layers):
            if (
                state.ndim != 4
                or state.dtype != torch.float32
                or state.device != self.device
                or int(state.shape[0]) != self.max_state_slots
                or tuple(state.shape[1:]) != expected_tail
            ):
                raise ValueError(
                    f"GDP layer {idx} recurrent_state must be FP32 {(self.max_state_slots, *expected_tail)}, "
                    f"got {state.dtype} {tuple(state.shape)}"
                )
            addrs.append(int(state.data_ptr()))
            strides.append(int(state.stride(0)))

        self._bound_recurrent_states = layers
        self.gdp_state_base_addrs.copy_(torch.tensor(addrs, dtype=torch.int64, device=self.device))
        self.gdp_state_slot_strides.copy_(torch.tensor(strides, dtype=torch.int64, device=self.device))
        if isinstance(self.gdp_scratch, torch.Tensor) or len(self.gdp_scratch) > 0:
            self._rebuild_multi_commit_binding()

    def bind_conv_states(self, conv_states: Sequence[torch.Tensor] | torch.Tensor) -> None:
        """Bind persistent BF16 short-conv states across all 32 GDP layers."""
        self.conv_state.bind_conv_states(conv_states, index_dtype=self.state_indices_dtype)

    def bind_gdp_layer_verify(
        self,
        layer_idx: int,
        *,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        query_start_loc: torch.Tensor,
        state_indices: torch.Tensor,
        num_seqs: torch.Tensor,
        num_tokens: torch.Tensor,
        output: torch.Tensor,
        recurrent_state: torch.Tensor | None = None,
    ) -> gdp_decode.Binding:
        """Bind one GDP layer for speculative verification writing into stacked recovery records."""
        if recurrent_state is None:
            if not self._bound_recurrent_states:
                raise RuntimeError("Call bind_recurrent_states() or pass recurrent_state explicitly")
            recurrent_state = self._bound_recurrent_states[layer_idx]
        delta_c, k_c, decay_c = self.gdp_records.layer(layer_idx)
        return gdp_decode.bind(
            self.gdp_plan,
            scratch=self.gdp_scratch,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            recurrent_state=recurrent_state,
            query_start_loc=query_start_loc,
            state_indices=state_indices,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
            output=output,
            delta_cache=delta_c,
            k_cache=k_c,
            decay_cache=decay_c,
        )

    @torch.no_grad()
    def run_gdp_layer_verify(self, binding: gdp_decode.Binding) -> torch.Tensor:
        """Execute one bound GDP layer verification with Mistral 5's decay lower bound."""
        return gdp_decode.run(
            binding,
            decay_lower_bound=self.config.gdp.decay_lower_bound,
        )

    @torch.no_grad()
    def prepare_verify_round(
        self,
        *,
        source_state_indices: torch.Tensor | None = None,
        num_seqs: torch.Tensor | None = None,
    ) -> None:
        """Snapshot all 32 layers' pre-verify short-conv history before target verification.

        GDP recurrent states need no snapshot because ``recover_speculative_state=True``
        leaves ``recurrent_state`` bitwise unchanged during verification.
        """
        if source_state_indices is not None and source_state_indices is not self.source_state_indices:
            self.source_state_indices.copy_(source_state_indices)
        if num_seqs is not None and num_seqs is not self.num_seqs:
            self.num_seqs.copy_(num_seqs)
        self.conv_state.snapshot_history(self.source_state_indices, self.num_seqs)

    @torch.no_grad()
    def commit_round(
        self,
        *,
        source_state_indices: torch.Tensor | None = None,
        final_state_indices: torch.Tensor | None = None,
        accepted_lens: torch.Tensor | None = None,
        num_seqs: torch.Tensor | None = None,
        use_conv_tail: bool = False,
        target_hidden: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
    ) -> None:
        """Commit accepted GDP recurrent states and roll back/commit 32-layer short-conv history.

        Executes completely on GPU with zero host syncs and zero dynamic allocations:
        1. Single-launch 32-layer GDP recurrent commit (``gdp_decode.run_multi_layer_commit``).
        2. Single-launch 32-layer short-conv rollback/commit across all ``accepted_len in 0..4``.
        3. Optional single-launch ``last_hidden`` update for MTP handoff.
        """
        if self._multi_commit_binding is None:
            raise RuntimeError("Mistral5SpeculativeState requires bind_recurrent_states() before commit_round()")

        if source_state_indices is not None and source_state_indices is not self.source_state_indices:
            self.source_state_indices.copy_(source_state_indices)
        if final_state_indices is None:
            self.final_state_indices.copy_(self.source_state_indices)
        elif final_state_indices is not self.final_state_indices:
            self.final_state_indices.copy_(final_state_indices)
        if accepted_lens is not None and accepted_lens is not self.accepted_lens:
            self.accepted_lens.copy_(accepted_lens)
        if num_seqs is not None and num_seqs is not self.num_seqs:
            self.num_seqs.copy_(num_seqs)

        gdp_decode.run_multi_layer_commit(self._multi_commit_binding)

        if use_conv_tail:
            self.conv_state.rollback_speculative_tail(
                self.source_state_indices,
                self.accepted_lens,
                self.num_seqs,
                final_state_indices=self.final_state_indices,
            )
        else:
            self.conv_state.commit_history(
                self.source_state_indices,
                self.accepted_lens,
                self.num_seqs,
                final_state_indices=self.final_state_indices,
            )

        if target_hidden is not None:
            if query_start_loc is None:
                raise ValueError("Updating last_hidden in commit_round requires query_start_loc")
            launch_triton(
                _commit_last_hidden_kernel,
                self._hidden_prog,
                (
                    target_hidden,
                    query_start_loc,
                    self.final_state_indices,
                    self.accepted_lens,
                    self.num_seqs,
                    self.last_hidden,
                    self.previous_accepted,
                    target_hidden.stride(0),
                    self.last_hidden.stride(0),
                ),
                (self.max_seqs, 1, 1),
                **self._hidden_opts,
            )

    def helios_buffers(self) -> dict[str, torch.Tensor]:
        """Return named device buffers for Helios speculative contract binding."""
        buffers: dict[str, torch.Tensor] = {
            "draft_tokens": self.draft_tokens,
            "verify_tokens": self.verify_tokens,
            "accepted_lens": self.accepted_lens,
            "previous_accepted": self.previous_accepted,
            "last_hidden": self.last_hidden,
            "mtp_positions": self.mtp_positions,
            "source_state_indices": self.source_state_indices,
            "final_state_indices": self.final_state_indices,
            "num_seqs": self.num_seqs,
            "gdp_delta_cache": self.gdp_records.delta_cache,
            "gdp_k_cache": self.gdp_records.k_cache,
            "gdp_decay_cache": self.gdp_records.decay_cache,
            "gdp_state_base_addrs": self.gdp_state_base_addrs,
            "gdp_state_slot_strides": self.gdp_state_slot_strides,
            "conv_snapshot": self.conv_state.snapshot,
            "conv_state_base_addrs": self.conv_state.conv_base_addrs,
            "conv_state_slot_strides": self.conv_state.conv_slot_strides,
        }
        if self.conv_state.verify_inputs is not None:
            buffers["conv_verify_inputs"] = self.conv_state.verify_inputs
        return buffers


__all__ = [
    "GDP_CONV_KERNEL_SIZE",
    "GDP_CONV_STATE_LEN",
    "GDP_KEY_HEAD_DIM",
    "GDP_NUM_HOUSEHOLDER",
    "GDP_VALUE_HEAD_DIM",
    "MAX_VERIFY_WIDTH",
    "MTP_DEPTH",
    "ConvSpeculativeState",
    "GDPSpeculativeRecords",
    "Mistral5SpeculativeState",
]

# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM103 Gated DeltaProduct (GDP) linear-attention prefill, decode, and MTP kernels.

NemoChonk (Mistral 5) uses Gated DeltaProduct with ``num_householder = 3``,
``qk_head_dim = 128``, ``v_head_dim = 64``, and causal depthwise convolution
``kernel_size = 4``. Nano uses 24 heads with unbounded softplus decay; Flash uses
40 heads with log-decay clamped at ``lower_bound = -20.0``.

Per real token ``t`` and its ``H`` Householder sub-steps ``j = 0 .. H - 1`` over
the FP32 state matrix ``S [V=64, K=128]``:

    g_t     = max(-exp(A_log) * softplus(a_t + dt_bias), lower_bound)
    alpha_t = exp(g_t)
    beta_tj = sigmoid(b_tj)
    S       = alpha_t * S
    for j in 0 .. H - 1:
        k_hat = l2norm(k_tj)
        u     = S @ k_hat
        S    += (beta_tj * (v_tj - u)) (outer) k_hat
    out_t   = scale * (S @ l2norm(q_t))

On SM103 (GB300):
- Prefill uses cuDNN's native Frost GDP engine (``cudnn.linear_attention.ops.gdp``),
  passing precomputed ``PreparedBoundedLogDecay`` when ``lower_bound`` is set and
  executing the cached cuDNN graph directly inside CUDA graphs.
- Decode and MTP verification use FlashInfer's ``cake_gated_delta_product_mtp``
  (native ``sm_103a``) when ``lower_bound is None`` (Nano), and a fused Triton
  SM103 kernel with exact log-decay clamping when ``lower_bound`` is set (Flash).
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ignition.preparation.triton import launch_triton, warmup_triton


@triton.jit
def _gdp_decode_conv1d_silu_scatter_kernel(
    qkv_ptr,
    conv_weight_ptr,
    conv_state_ptr,
    init_idx_ptr,
    out_idx_ptr,
    step_idx_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    beta_in_ptr,
    beta_out_ptr,
    qkv_b_stride,
    qkv_t_stride,
    state_slot_stride,
    state_tap_stride,
    step_b_stride,
    q_b_stride,
    q_t_stride,
    k_b_stride,
    k_t_stride,
    v_b_stride,
    v_t_stride,
    beta_in_b_stride,
    beta_in_t_stride,
    beta_out_b_stride,
    beta_out_t_stride,
    T_STEPS: tl.constexpr,
    NUM_HOUSEHOLDER: tl.constexpr,
    H_QK: tl.constexpr,
    H_V: tl.constexpr,
    K_DIM: tl.constexpr,
    V_DIM: tl.constexpr,
    Q_DIM: tl.constexpr,
    K_TOTAL: tl.constexpr,
    CONV_DIM: tl.constexpr,
    BLOCK_C: tl.constexpr,
    UPDATE_STATE: tl.constexpr,
    SCATTER_CONV_PER_TOKEN: tl.constexpr,
    TRANSPOSE_BETA: tl.constexpr,
):
    """Fused GDP decode/MTP conv1d (k=4) + SiLU + coalesced state update + Q/K/V/beta scatter.

    Reads fused ``[B, T, Q_DIM + K_TOTAL + V_TOTAL]`` projection rows and the coalesced
    tap-major 3-tap conv state pool ``[pool, 3, CONV_DIM]``, advances causal depthwise
    conv1d + SiLU for ``T_STEPS`` tokens in registers, writes per-token or final conv
    state snapshots for MTP rollback (skipping inactive rows with ``init_idx < 0`` while
    zeroing their Q/K/V/beta outputs), optionally transposes ``beta`` from ``[H_V, U]``
    into ``[U, H_V]`` with zero extra launches, and scatters ``q``, ``k``, ``v`` directly
    into the token-major Householder layout consumed by ``Sm103GdpDecodeMtp``.
    """
    b_idx = tl.program_id(0).to(tl.int64)
    c_block = tl.program_id(1).to(tl.int64)
    c_offs = c_block * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < CONV_DIM

    is_q = c_offs < Q_DIM
    is_k = (c_offs >= Q_DIM) & (c_offs < Q_DIM + K_TOTAL)
    is_v = (c_offs >= Q_DIM + K_TOTAL) & c_mask

    if TRANSPOSE_BETA:
        beta_total = NUM_HOUSEHOLDER * H_V
        is_beta = c_offs < beta_total
        b_h = c_offs // NUM_HOUSEHOLDER
        b_u = c_offs % NUM_HOUSEHOLDER
        b_dst_off = b_u * H_V + b_h

    # Precompute destination offsets inside a token slice:
    # Checkpoint wk is [H_QK, U, K_DIM] -> scatter to [U, H_QK, K_DIM].
    # Checkpoint wv is [H_V, U, V_DIM]  -> scatter to [U, H_V, V_DIM].
    k_rel = tl.maximum(c_offs - Q_DIM, 0)
    k_h = k_rel // (NUM_HOUSEHOLDER * K_DIM)
    k_rem = k_rel % (NUM_HOUSEHOLDER * K_DIM)
    k_u = k_rem // K_DIM
    k_d = k_rem % K_DIM
    k_dst_off = (k_u * H_QK + k_h) * K_DIM + k_d

    v_rel = tl.maximum(c_offs - Q_DIM - K_TOTAL, 0)
    v_h = v_rel // (NUM_HOUSEHOLDER * V_DIM)
    v_rem = v_rel % (NUM_HOUSEHOLDER * V_DIM)
    v_u = v_rem // V_DIM
    v_d = v_rem % V_DIM
    v_dst_off = (v_u * H_V + v_h) * V_DIM + v_d

    init_slot = tl.load(init_idx_ptr + b_idx).to(tl.int64)
    if init_slot < 0:
        zeros = tl.zeros((BLOCK_C,), dtype=q_out_ptr.dtype.element_ty)
        for t in tl.static_range(T_STEPS):
            tl.store(q_out_ptr + b_idx * q_b_stride + t * q_t_stride + c_offs, zeros, mask=is_q)
            tl.store(k_out_ptr + b_idx * k_b_stride + t * k_t_stride + k_dst_off, zeros, mask=is_k)
            tl.store(v_out_ptr + b_idx * v_b_stride + t * v_t_stride + v_dst_off, zeros, mask=is_v)
            if TRANSPOSE_BETA:
                b_zeros = tl.zeros((BLOCK_C,), dtype=beta_out_ptr.dtype.element_ty)
                tl.store(
                    beta_out_ptr + b_idx * beta_out_b_stride + t * beta_out_t_stride + b_dst_off,
                    b_zeros,
                    mask=is_beta,
                )
        return

    w0 = tl.load(conv_weight_ptr + c_offs * 4 + 0, mask=c_mask, other=0.0).to(tl.float32)
    w1 = tl.load(conv_weight_ptr + c_offs * 4 + 1, mask=c_mask, other=0.0).to(tl.float32)
    w2 = tl.load(conv_weight_ptr + c_offs * 4 + 2, mask=c_mask, other=0.0).to(tl.float32)
    w3 = tl.load(conv_weight_ptr + c_offs * 4 + 3, mask=c_mask, other=0.0).to(tl.float32)

    s_base = conv_state_ptr + init_slot * state_slot_stride + c_offs
    s0 = tl.load(s_base + 0 * state_tap_stride, mask=c_mask, other=0.0).to(tl.float32)
    s1 = tl.load(s_base + 1 * state_tap_stride, mask=c_mask, other=0.0).to(tl.float32)
    s2 = tl.load(s_base + 2 * state_tap_stride, mask=c_mask, other=0.0).to(tl.float32)

    for t in tl.static_range(T_STEPS):
        x = tl.load(
            qkv_ptr + b_idx * qkv_b_stride + t * qkv_t_stride + c_offs,
            mask=c_mask,
            other=0.0,
        ).to(tl.float32)
        acc = s0 * w0 + s1 * w1 + s2 * w2 + x * w3
        y = (acc * tl.sigmoid(acc)).to(q_out_ptr.dtype.element_ty)
        tl.store(q_out_ptr + b_idx * q_b_stride + t * q_t_stride + c_offs, y, mask=is_q)
        tl.store(k_out_ptr + b_idx * k_b_stride + t * k_t_stride + k_dst_off, y, mask=is_k)
        tl.store(v_out_ptr + b_idx * v_b_stride + t * v_t_stride + v_dst_off, y, mask=is_v)
        if TRANSPOSE_BETA:
            b_val = tl.load(
                beta_in_ptr + b_idx * beta_in_b_stride + t * beta_in_t_stride + c_offs,
                mask=is_beta,
                other=0.0,
            ).to(beta_out_ptr.dtype.element_ty)
            tl.store(
                beta_out_ptr + b_idx * beta_out_b_stride + t * beta_out_t_stride + b_dst_off,
                b_val,
                mask=is_beta,
            )
        s0 = s1
        s1 = s2
        s2 = x
        if SCATTER_CONV_PER_TOKEN and UPDATE_STATE:
            step_slot = tl.load(step_idx_ptr + b_idx * step_b_stride + t).to(tl.int64)
            if step_slot >= 0:
                dst = conv_state_ptr + step_slot * state_slot_stride + c_offs
                tl.store(dst + 0 * state_tap_stride, s0.to(conv_state_ptr.dtype.element_ty), mask=c_mask)
                tl.store(dst + 1 * state_tap_stride, s1.to(conv_state_ptr.dtype.element_ty), mask=c_mask)
                tl.store(dst + 2 * state_tap_stride, s2.to(conv_state_ptr.dtype.element_ty), mask=c_mask)

    if (not SCATTER_CONV_PER_TOKEN) and UPDATE_STATE:
        out_slot = tl.load(out_idx_ptr + b_idx).to(tl.int64)
        if out_slot >= 0:
            dst = conv_state_ptr + out_slot * state_slot_stride + c_offs
            tl.store(dst + 0 * state_tap_stride, s0.to(conv_state_ptr.dtype.element_ty), mask=c_mask)
            tl.store(dst + 1 * state_tap_stride, s1.to(conv_state_ptr.dtype.element_ty), mask=c_mask)
            tl.store(dst + 2 * state_tap_stride, s2.to(conv_state_ptr.dtype.element_ty), mask=c_mask)


@triton.jit
def _gdp_prefill_conv1d_silu_scatter_kernel(
    qkv_ptr,
    conv_weight_ptr,
    conv_state_ptr,
    cu_seqlens_ptr,
    state_idx_ptr,
    has_init_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    beta_in_ptr,
    beta_out_ptr,
    qkv_t_stride,
    state_slot_stride,
    state_tap_stride,
    q_t_stride,
    k_t_stride,
    v_t_stride,
    beta_in_t_stride,
    beta_out_t_stride,
    total_tokens,
    NUM_SEQS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    NUM_HOUSEHOLDER: tl.constexpr,
    H_QK: tl.constexpr,
    H_V: tl.constexpr,
    K_DIM: tl.constexpr,
    V_DIM: tl.constexpr,
    Q_DIM: tl.constexpr,
    K_TOTAL: tl.constexpr,
    CONV_DIM: tl.constexpr,
    BLOCK_C: tl.constexpr,
    HAS_INIT_MASK: tl.constexpr,
    TRANSPOSE_BETA: tl.constexpr,
):
    """Parallel varlen GDP prefill conv1d (k=4) + SiLU + Q/K/V/beta scatter.

    Reads ``conv_state`` strictly read-only so arbitrary variable-length chunks
    (including sequences shorter than 3 tokens) execute without in-place races;
    ``_gdp_prefill_save_conv_state_kernel`` commits the trailing 3 taps afterwards.
    """
    t_block = tl.program_id(0).to(tl.int64)
    c_block = tl.program_id(1).to(tl.int64)
    c_offs = c_block * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < CONV_DIM

    w0 = tl.load(conv_weight_ptr + c_offs * 4 + 0, mask=c_mask, other=0.0).to(tl.float32)
    w1 = tl.load(conv_weight_ptr + c_offs * 4 + 1, mask=c_mask, other=0.0).to(tl.float32)
    w2 = tl.load(conv_weight_ptr + c_offs * 4 + 2, mask=c_mask, other=0.0).to(tl.float32)
    w3 = tl.load(conv_weight_ptr + c_offs * 4 + 3, mask=c_mask, other=0.0).to(tl.float32)

    is_q = c_offs < Q_DIM
    is_k = (c_offs >= Q_DIM) & (c_offs < Q_DIM + K_TOTAL)
    is_v = (c_offs >= Q_DIM + K_TOTAL) & c_mask

    if TRANSPOSE_BETA:
        beta_total = NUM_HOUSEHOLDER * H_V
        is_beta = c_offs < beta_total
        b_h = c_offs // NUM_HOUSEHOLDER
        b_u = c_offs % NUM_HOUSEHOLDER
        b_dst_off = b_u * H_V + b_h

    k_rel = tl.maximum(c_offs - Q_DIM, 0)
    k_h = k_rel // (NUM_HOUSEHOLDER * K_DIM)
    k_rem = k_rel % (NUM_HOUSEHOLDER * K_DIM)
    k_u = k_rem // K_DIM
    k_d = k_rem % K_DIM
    k_dst_off = (k_u * H_QK + k_h) * K_DIM + k_d

    v_rel = tl.maximum(c_offs - Q_DIM - K_TOTAL, 0)
    v_h = v_rel // (NUM_HOUSEHOLDER * V_DIM)
    v_rem = v_rel % (NUM_HOUSEHOLDER * V_DIM)
    v_u = v_rem // V_DIM
    v_d = v_rem % V_DIM
    v_dst_off = (v_u * H_V + v_h) * V_DIM + v_d

    for dt in tl.static_range(BLOCK_T):
        tok = t_block * BLOCK_T + dt
        if tok < total_tokens:
            # Find sequence index owning ``tok`` via linear/binary scan over cu_seqlens.
            seq_idx = tl.full([], 0, tl.int32)
            seq_start = tl.full([], 0, tl.int64)
            seq_end = tl.full([], 0, tl.int64)
            found = tl.full([], 0, tl.int32)
            for s in range(0, NUM_SEQS):
                st = tl.load(cu_seqlens_ptr + s).to(tl.int64)
                en = tl.load(cu_seqlens_ptr + s + 1).to(tl.int64)
                is_owner = (tok >= st) & (tok < en)
                seq_idx = tl.where(is_owner, s, seq_idx)
                seq_start = tl.where(is_owner, st, seq_start)
                seq_end = tl.where(is_owner, en, seq_end)
                found = tl.where(is_owner, 1, found)

            if found == 0:
                zeros = tl.zeros((BLOCK_C,), dtype=q_out_ptr.dtype.element_ty)
                tl.store(q_out_ptr + tok * q_t_stride + c_offs, zeros, mask=is_q)
                tl.store(k_out_ptr + tok * k_t_stride + k_dst_off, zeros, mask=is_k)
                tl.store(v_out_ptr + tok * v_t_stride + v_dst_off, zeros, mask=is_v)
                if TRANSPOSE_BETA:
                    b_zeros = tl.zeros((BLOCK_C,), dtype=beta_out_ptr.dtype.element_ty)
                    tl.store(beta_out_ptr + tok * beta_out_t_stride + b_dst_off, b_zeros, mask=is_beta)
            else:
                local_pos = tok - seq_start
                slot = tl.load(state_idx_ptr + seq_idx).to(tl.int64)
                use_init = slot >= 0
                if HAS_INIT_MASK:
                    use_init = use_init & (tl.load(has_init_ptr + seq_idx) != 0)
                s_base = conv_state_ptr + tl.maximum(slot, 0) * state_slot_stride + c_offs

                # Tap 0 corresponds to local_pos - 3 (or initial tap 0/1/2).
                if local_pos >= 3:
                    x0 = tl.load(qkv_ptr + (tok - 3) * qkv_t_stride + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                else:
                    x0 = tl.load(
                        s_base + local_pos * state_tap_stride,
                        mask=c_mask & use_init,
                        other=0.0,
                    ).to(tl.float32)
                if local_pos >= 2:
                    x1 = tl.load(qkv_ptr + (tok - 2) * qkv_t_stride + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                else:
                    x1 = tl.load(
                        s_base + (local_pos + 1) * state_tap_stride,
                        mask=c_mask & use_init,
                        other=0.0,
                    ).to(tl.float32)
                if local_pos >= 1:
                    x2 = tl.load(qkv_ptr + (tok - 1) * qkv_t_stride + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                else:
                    x2 = tl.load(
                        s_base + 2 * state_tap_stride,
                        mask=c_mask & use_init,
                        other=0.0,
                    ).to(tl.float32)
                x3 = tl.load(qkv_ptr + tok * qkv_t_stride + c_offs, mask=c_mask, other=0.0).to(tl.float32)

                acc = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3
                y = (acc * tl.sigmoid(acc)).to(q_out_ptr.dtype.element_ty)
                tl.store(q_out_ptr + tok * q_t_stride + c_offs, y, mask=is_q)
                tl.store(k_out_ptr + tok * k_t_stride + k_dst_off, y, mask=is_k)
                tl.store(v_out_ptr + tok * v_t_stride + v_dst_off, y, mask=is_v)
                if TRANSPOSE_BETA:
                    b_val = tl.load(
                        beta_in_ptr + tok * beta_in_t_stride + c_offs,
                        mask=is_beta,
                        other=0.0,
                    ).to(beta_out_ptr.dtype.element_ty)
                    tl.store(beta_out_ptr + tok * beta_out_t_stride + b_dst_off, b_val, mask=is_beta)


@triton.jit
def _gdp_prefill_save_conv_state_kernel(
    qkv_ptr,
    conv_state_ptr,
    cu_seqlens_ptr,
    state_idx_ptr,
    has_init_ptr,
    qkv_t_stride,
    state_slot_stride,
    state_tap_stride,
    CONV_DIM: tl.constexpr,
    BLOCK_C: tl.constexpr,
    HAS_INIT_MASK: tl.constexpr,
):
    """Commit the trailing 3 conv1d taps per prefill sequence into coalesced ``conv_state``."""
    seq = tl.program_id(0).to(tl.int64)
    c_block = tl.program_id(1).to(tl.int64)
    c_offs = c_block * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < CONV_DIM

    slot = tl.load(state_idx_ptr + seq).to(tl.int64)
    if slot < 0:
        return
    st = tl.load(cu_seqlens_ptr + seq).to(tl.int64)
    en = tl.load(cu_seqlens_ptr + seq + 1).to(tl.int64)
    seq_len = en - st
    if seq_len <= 0:
        return

    use_init = True
    if HAS_INIT_MASK:
        use_init = tl.load(has_init_ptr + seq) != 0

    s_base = conv_state_ptr + slot * state_slot_stride + c_offs
    # New taps (t0, t1, t2) correspond to indices (en - 3, en - 2, en - 1).
    if seq_len >= 3:
        t0 = tl.load(qkv_ptr + (en - 3) * qkv_t_stride + c_offs, mask=c_mask, other=0.0)
        t1 = tl.load(qkv_ptr + (en - 2) * qkv_t_stride + c_offs, mask=c_mask, other=0.0)
        t2 = tl.load(qkv_ptr + (en - 1) * qkv_t_stride + c_offs, mask=c_mask, other=0.0)
    elif seq_len == 2:
        t0 = tl.load(s_base + 2 * state_tap_stride, mask=c_mask & use_init, other=0.0)
        t1 = tl.load(qkv_ptr + (en - 2) * qkv_t_stride + c_offs, mask=c_mask, other=0.0)
        t2 = tl.load(qkv_ptr + (en - 1) * qkv_t_stride + c_offs, mask=c_mask, other=0.0)
    else:
        # seq_len == 1
        t0 = tl.load(s_base + 1 * state_tap_stride, mask=c_mask & use_init, other=0.0)
        t1 = tl.load(s_base + 2 * state_tap_stride, mask=c_mask & use_init, other=0.0)
        t2 = tl.load(qkv_ptr + (en - 1) * qkv_t_stride + c_offs, mask=c_mask, other=0.0)

    tl.store(s_base + 0 * state_tap_stride, t0.to(conv_state_ptr.dtype.element_ty), mask=c_mask)
    tl.store(s_base + 1 * state_tap_stride, t1.to(conv_state_ptr.dtype.element_ty), mask=c_mask)
    tl.store(s_base + 2 * state_tap_stride, t2.to(conv_state_ptr.dtype.element_ty), mask=c_mask)


@triton.jit
def _gated_rms_norm_kernel(
    x_ptr,
    gate_ptr,
    weight_ptr,
    out_ptr,
    x_row_stride,
    gate_row_stride,
    out_row_stride,
    eps,
    N_GROUPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    NORM_BEFORE_GATE: tl.constexpr,
):
    """Per-head Mamba-2 gated RMSNorm (``group_size=64``, SiLU gate).

    With ``NORM_BEFORE_GATE=False`` (NemoChonk / Mamba-2 default), computes
    ``RMSNorm(x * SiLU(gate), weight)``; with ``NORM_BEFORE_GATE=True``, computes
    ``RMSNorm(x, weight) * SiLU(gate)``.
    """
    row = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, GROUP_SIZE)
    ch = group * GROUP_SIZE + cols
    x = tl.load(x_ptr + row * x_row_stride + ch).to(tl.float32)
    g = tl.load(gate_ptr + row * gate_row_stride + ch).to(tl.float32)
    w = tl.load(weight_ptr + ch).to(tl.float32)
    silu_g = g * tl.sigmoid(g)
    if NORM_BEFORE_GATE:
        var = libdevice.div_rn(tl.sum(x * x, axis=0), tl.full([], GROUP_SIZE, tl.float32))
        out = x * libdevice.rsqrt(var + eps) * w * silu_g
    else:
        gx = x * silu_g
        var = libdevice.div_rn(tl.sum(gx * gx, axis=0), tl.full([], GROUP_SIZE, tl.float32))
        out = gx * libdevice.rsqrt(var + eps) * w
    tl.store(out_ptr + row * out_row_stride + ch, out.to(out_ptr.dtype.element_ty))


class PreparedGdpDecodePrep:
    """Fused GDP decode/MTP conv1d (k=4) + SiLU + coalesced conv state update + Q/K/V scatter."""

    def __init__(
        self,
        qkv: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_state: torch.Tensor,
        init_indices: torch.Tensor,
        q_out: torch.Tensor,
        k_out: torch.Tensor,
        v_out: torch.Tensor,
        *,
        out_indices: torch.Tensor | None = None,
        conv_step_indices: torch.Tensor | None = None,
        beta_in: torch.Tensor | None = None,
        beta_out: torch.Tensor | None = None,
        update_state: bool = True,
    ) -> None:
        batch, t_steps, conv_dim = qkv.shape
        _, _, h_qk, k_dim = q_out.shape
        _, _, num_u, h_v, v_dim = v_out.shape
        q_dim = h_qk * k_dim
        k_total = num_u * h_qk * k_dim
        v_total = num_u * h_v * v_dim
        if conv_dim != q_dim + k_total + v_total:
            raise ValueError(f"Expected qkv last dim {q_dim + k_total + v_total}, got {conv_dim}")
        if conv_weight.shape != (conv_dim, 4):
            raise ValueError(f"Expected conv_weight [{conv_dim}, 4], got {tuple(conv_weight.shape)}")
        if conv_state.ndim != 3 or conv_state.shape[1:] != (3, conv_dim) or conv_state.stride(2) != 1:
            raise ValueError(
                f"Expected coalesced tap-major conv_state [pool, 3, {conv_dim}], got {tuple(conv_state.shape)}"
            )
        scatter_per_tok = conv_step_indices is not None
        if scatter_per_tok and conv_step_indices.shape != (batch, t_steps):
            raise ValueError(
                f"Expected conv_step_indices [{batch}, {t_steps}], got {tuple(conv_step_indices.shape)}"
            )
        transpose_beta = beta_in is not None or beta_out is not None
        if transpose_beta:
            if beta_in is None or beta_out is None:
                raise ValueError("beta_in and beta_out must both be provided when fusing beta transpose")
            if beta_in.shape != (batch, t_steps, num_u * h_v) or beta_in.stride(2) != 1:
                raise ValueError(
                    f"Expected contiguous-last beta_in [{batch}, {t_steps}, {num_u * h_v}], got {tuple(beta_in.shape)}"
                )
            if beta_out.shape != (batch, t_steps, num_u, h_v) or not beta_out.is_contiguous():
                raise ValueError(
                    f"Expected contiguous beta_out [{batch}, {t_steps}, {num_u}, {h_v}], got {tuple(beta_out.shape)}"
                )

        block_c = 128
        self.grid = (batch, triton.cdiv(conv_dim, block_c), 1)
        self.num_warps = 4
        self.options = {
            "T_STEPS": t_steps,
            "NUM_HOUSEHOLDER": num_u,
            "H_QK": h_qk,
            "H_V": h_v,
            "K_DIM": k_dim,
            "V_DIM": v_dim,
            "Q_DIM": q_dim,
            "K_TOTAL": k_total,
            "CONV_DIM": conv_dim,
            "BLOCK_C": block_c,
            "UPDATE_STATE": update_state,
            "SCATTER_CONV_PER_TOKEN": scatter_per_tok,
            "TRANSPOSE_BETA": transpose_beta,
        }
        beta_in_arg = beta_in if transpose_beta else qkv
        beta_out_arg = beta_out if transpose_beta else q_out
        self._args = (
            qkv,
            conv_weight,
            conv_state,
            init_indices,
            init_indices if out_indices is None else out_indices,
            init_indices if conv_step_indices is None else conv_step_indices,
            q_out,
            k_out,
            v_out,
            beta_in_arg,
            beta_out_arg,
            qkv.stride(0),
            qkv.stride(1),
            conv_state.stride(0),
            conv_state.stride(1),
            conv_step_indices.stride(0) if scatter_per_tok else 0,
            q_out.stride(0),
            q_out.stride(1),
            k_out.stride(0),
            k_out.stride(1),
            v_out.stride(0),
            v_out.stride(1),
            beta_in.stride(0) if transpose_beta else 0,
            beta_in.stride(1) if transpose_beta else 0,
            beta_out.stride(0) if transpose_beta else 0,
            beta_out.stride(1) if transpose_beta else 0,
        )
        valid_slots = (
            conv_step_indices[conv_step_indices >= 0].unique().long()
            if scatter_per_tok
            else (init_indices if out_indices is None else out_indices)[
                (init_indices if out_indices is None else out_indices) >= 0
            ].unique().long()
        )
        saved_conv = conv_state.index_select(0, valid_slots).clone() if (update_state and valid_slots.numel() > 0) else None
        self.compiled = warmup_triton(
            _gdp_decode_conv1d_silu_scatter_kernel,
            self._args,
            self.grid,
            num_warps=self.num_warps,
            **self.options,
        )
        if saved_conv is not None:
            conv_state.index_copy_(0, valid_slots, saved_conv)

    def __call__(self) -> None:
        launch_triton(
            _gdp_decode_conv1d_silu_scatter_kernel,
            self.compiled,
            self._args,
            self.grid,
            num_warps=self.num_warps,
            **self.options,
        )


class PreparedGdpPrefillPrep:
    """Prepared varlen GDP prefill conv1d (k=4) + SiLU + coalesced conv state save + Q/K/V scatter."""

    def __init__(
        self,
        qkv: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_state: torch.Tensor,
        cu_seqlens: torch.Tensor,
        state_indices: torch.Tensor,
        q_out: torch.Tensor,
        k_out: torch.Tensor,
        v_out: torch.Tensor,
        *,
        has_initial_state: torch.Tensor | None = None,
        beta_in: torch.Tensor | None = None,
        beta_out: torch.Tensor | None = None,
        update_state: bool = True,
    ) -> None:
        if qkv.ndim != 2:
            raise ValueError(f"Expected 2D qkv [total_tokens, conv_dim], got {tuple(qkv.shape)}")
        total_tokens, conv_dim = qkv.shape
        _, h_qk, k_dim = q_out.shape
        _, num_u, h_v, v_dim = v_out.shape
        q_dim = h_qk * k_dim
        k_total = num_u * h_qk * k_dim
        v_total = num_u * h_v * v_dim
        if conv_dim != q_dim + k_total + v_total:
            raise ValueError(f"Expected qkv last dim {q_dim + k_total + v_total}, got {conv_dim}")
        if conv_weight.shape != (conv_dim, 4):
            raise ValueError(f"Expected conv_weight [{conv_dim}, 4], got {tuple(conv_weight.shape)}")
        if conv_state.ndim != 3 or conv_state.shape[1:] != (3, conv_dim) or conv_state.stride(2) != 1:
            raise ValueError(
                f"Expected coalesced tap-major conv_state [pool, 3, {conv_dim}], got {tuple(conv_state.shape)}"
            )
        num_seqs = state_indices.shape[0]
        if cu_seqlens.shape != (num_seqs + 1,):
            raise ValueError(f"Expected cu_seqlens [{num_seqs + 1}], got {tuple(cu_seqlens.shape)}")
        has_init_mask = has_initial_state is not None
        if has_init_mask and has_initial_state.shape != (num_seqs,):
            raise ValueError(f"Expected has_initial_state [{num_seqs}]")
        transpose_beta = beta_in is not None or beta_out is not None
        if transpose_beta:
            if beta_in is None or beta_out is None:
                raise ValueError("beta_in and beta_out must both be provided when fusing beta transpose")
            if beta_in.shape != (total_tokens, num_u * h_v) or beta_in.stride(1) != 1:
                raise ValueError(
                    f"Expected contiguous-last beta_in [{total_tokens}, {num_u * h_v}], got {tuple(beta_in.shape)}"
                )
            if beta_out.shape != (total_tokens, num_u, h_v) or not beta_out.is_contiguous():
                raise ValueError(
                    f"Expected contiguous beta_out [{total_tokens}, {num_u}, {h_v}], got {tuple(beta_out.shape)}"
                )

        block_t = 4
        block_c = 128
        self.update_state = update_state
        self.num_warps = 4
        self._scatter_grid = (triton.cdiv(total_tokens, block_t), triton.cdiv(conv_dim, block_c), 1)
        self._scatter_opts = {
            "NUM_SEQS": num_seqs,
            "BLOCK_T": block_t,
            "NUM_HOUSEHOLDER": num_u,
            "H_QK": h_qk,
            "H_V": h_v,
            "K_DIM": k_dim,
            "V_DIM": v_dim,
            "Q_DIM": q_dim,
            "K_TOTAL": k_total,
            "CONV_DIM": conv_dim,
            "BLOCK_C": block_c,
            "HAS_INIT_MASK": has_init_mask,
            "TRANSPOSE_BETA": transpose_beta,
        }
        dummy_init = state_indices
        beta_in_arg = beta_in if transpose_beta else qkv
        beta_out_arg = beta_out if transpose_beta else q_out
        self._scatter_args = (
            qkv,
            conv_weight,
            conv_state,
            cu_seqlens,
            state_indices,
            has_initial_state if has_init_mask else dummy_init,
            q_out,
            k_out,
            v_out,
            beta_in_arg,
            beta_out_arg,
            qkv.stride(0),
            conv_state.stride(0),
            conv_state.stride(1),
            q_out.stride(0),
            k_out.stride(0),
            v_out.stride(0),
            beta_in.stride(0) if transpose_beta else 0,
            beta_out.stride(0) if transpose_beta else 0,
            total_tokens,
        )
        self._scatter_compiled = warmup_triton(
            _gdp_prefill_conv1d_silu_scatter_kernel,
            self._scatter_args,
            self._scatter_grid,
            num_warps=self.num_warps,
            **self._scatter_opts,
        )

        if update_state:
            self._save_grid = (num_seqs, triton.cdiv(conv_dim, block_c), 1)
            self._save_opts = {
                "CONV_DIM": conv_dim,
                "BLOCK_C": block_c,
                "HAS_INIT_MASK": has_init_mask,
            }
            self._save_args = (
                qkv,
                conv_state,
                cu_seqlens,
                state_indices,
                has_initial_state if has_init_mask else dummy_init,
                qkv.stride(0),
                conv_state.stride(0),
                conv_state.stride(1),
            )
            valid_slots = state_indices[state_indices >= 0].unique().long()
            saved_conv = conv_state.index_select(0, valid_slots).clone() if valid_slots.numel() > 0 else None
            self._save_compiled = warmup_triton(
                _gdp_prefill_save_conv_state_kernel,
                self._save_args,
                self._save_grid,
                num_warps=self.num_warps,
                **self._save_opts,
            )
            if saved_conv is not None:
                conv_state.index_copy_(0, valid_slots, saved_conv)

    def __call__(self) -> None:
        launch_triton(
            _gdp_prefill_conv1d_silu_scatter_kernel,
            self._scatter_compiled,
            self._scatter_args,
            self._scatter_grid,
            num_warps=self.num_warps,
            **self._scatter_opts,
        )
        if self.update_state:
            launch_triton(
                _gdp_prefill_save_conv_state_kernel,
                self._save_compiled,
                self._save_args,
                self._save_grid,
                num_warps=self.num_warps,
                **self._save_opts,
            )


class PreparedGatedRmsNorm:
    """Prepared per-head Mamba-2 gated RMSNorm (``group_size=64``, SiLU gate, ``norm_before_gate=False``)."""

    def __init__(
        self,
        x: torch.Tensor,
        gate: torch.Tensor,
        weight: torch.Tensor,
        output: torch.Tensor,
        *,
        group_size: int = 64,
        eps: float = 1e-5,
        norm_before_gate: bool = False,
    ) -> None:
        if x.ndim != 2 or gate.shape != x.shape or output.shape != x.shape:
            raise ValueError("Expected matching 2D tensors [rows, H_V * V_DIM]")
        rows, width = x.shape
        if width % group_size != 0 or weight.shape != (width,):
            raise ValueError(f"Expected width divisible by {group_size} and weight [{width}]")
        n_groups = width // group_size
        self.grid = (rows, n_groups, 1)
        self.num_warps = 2
        self.options = {
            "N_GROUPS": n_groups,
            "GROUP_SIZE": group_size,
            "NORM_BEFORE_GATE": norm_before_gate,
        }
        self._args = (
            x,
            gate,
            weight,
            output,
            x.stride(0),
            gate.stride(0),
            output.stride(0),
            float(eps),
        )
        self.compiled = warmup_triton(
            _gated_rms_norm_kernel,
            self._args,
            self.grid,
            num_warps=self.num_warps,
            **self.options,
        )

    def __call__(self) -> None:
        launch_triton(
            _gated_rms_norm_kernel,
            self.compiled,
            self._args,
            self.grid,
            num_warps=self.num_warps,
            **self.options,
        )


@triton.jit
def _bounded_log_decay_kernel(
    decay_ptr,
    a_log_ptr,
    dt_bias_ptr,
    output_ptr,
    decay_token_stride,
    numel,
    lower_bound,
    HEADS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < numel
    token = offsets // HEADS
    head = offsets % HEADS
    decay = tl.load(decay_ptr + token * decay_token_stride + head, mask=mask, other=0.0).to(tl.float32)
    a_log = tl.load(a_log_ptr + head, mask=mask, other=0.0).to(tl.float32)
    dt_bias = tl.load(dt_bias_ptr + head, mask=mask, other=0.0).to(tl.float32)
    x = decay + dt_bias
    softplus = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
    log_decay = -tl.exp(a_log) * softplus
    tl.store(output_ptr + offsets, tl.maximum(log_decay, lower_bound), mask=mask)


@triton.jit
def _gdp_decode_mtp_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    state_pool_ptr,
    init_idx_ptr,
    out_idx_ptr,
    ssm_idx_ptr,
    a_log_ptr,
    a_ptr,
    dt_bias_ptr,
    b_ptr,
    out_ptr,
    q_b_stride,
    q_t_stride,
    q_h_stride,
    k_b_stride,
    k_t_stride,
    k_u_stride,
    k_h_stride,
    v_b_stride,
    v_t_stride,
    v_u_stride,
    v_h_stride,
    a_b_stride,
    a_t_stride,
    b_b_stride,
    b_t_stride,
    b_u_stride,
    out_b_stride,
    out_t_stride,
    out_h_stride,
    ssm_b_stride,
    state_slot_stride,
    state_h_stride,
    scale,
    lower_bound,
    T_STEPS: tl.constexpr,
    NUM_HOUSEHOLDER: tl.constexpr,
    H_QK: tl.constexpr,
    H_V: tl.constexpr,
    K_DIM: tl.constexpr,
    V_DIM: tl.constexpr,
    V_TILE: tl.constexpr,
    HAS_LOWER_BOUND: tl.constexpr,
    USE_QK_L2NORM: tl.constexpr,
    DISABLE_STATE_UPDATE: tl.constexpr,
    SCATTER_PER_TOKEN: tl.constexpr,
):
    """Fused SM103 GDP decode / MTP kernel over FP32 state pool ``[pool, HV, V, K]``.

    Each program owns one ``(batch_row, v_head, v_tile)`` slice of ``[V_TILE, K_DIM]``
    in registers, reading the pool state once, advancing ``T_STEPS`` tokens x
    ``NUM_HOUSEHOLDER`` rank-1 Householder updates, and writing the updated state
    (or per-token MTP states) back to the pool. Rows with ``init_idx < 0`` are
    treated as inactive padding rows and leave state untouched while writing zeros.
    """
    b_idx = tl.program_id(0).to(tl.int64)
    hv = tl.program_id(1).to(tl.int64)
    vt = tl.program_id(2).to(tl.int64)

    init_slot = tl.load(init_idx_ptr + b_idx).to(tl.int64)
    v_offs = vt * V_TILE + tl.arange(0, V_TILE)
    k_offs = tl.arange(0, K_DIM)
    v_mask = v_offs < V_DIM

    if init_slot < 0:
        zeros = tl.zeros((V_TILE,), dtype=out_ptr.dtype.element_ty)
        for t in tl.static_range(T_STEPS):
            tl.store(
                out_ptr + b_idx * out_b_stride + t * out_t_stride + hv * out_h_stride + v_offs,
                zeros,
                mask=v_mask,
            )
        return

    hqk = hv % H_QK
    a_log = tl.load(a_log_ptr + hv).to(tl.float32)
    dt_bias = tl.load(dt_bias_ptr + hv).to(tl.float32)
    neg_exp_a = -tl.exp(a_log)

    # Load state tile S [V_TILE, K_DIM] in FP32.
    s_base = state_pool_ptr + init_slot * state_slot_stride + hv * state_h_stride
    state = tl.load(
        s_base + v_offs[:, None] * K_DIM + k_offs[None, :],
        mask=v_mask[:, None],
        other=0.0,
    ).to(tl.float32)

    for t in tl.static_range(T_STEPS):
        a_val = tl.load(a_ptr + b_idx * a_b_stride + t * a_t_stride + hv).to(tl.float32)
        x = a_val + dt_bias
        softplus = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
        g = neg_exp_a * softplus
        if HAS_LOWER_BOUND:
            g = tl.maximum(g, lower_bound)
        alpha = tl.exp(g)
        state = state * alpha

        for u in tl.static_range(NUM_HOUSEHOLDER):
            k_vec = tl.load(
                k_ptr + b_idx * k_b_stride + t * k_t_stride + u * k_u_stride + hqk * k_h_stride + k_offs
            ).to(tl.float32)
            if USE_QK_L2NORM:
                k_inv_norm = libdevice.rsqrt(tl.sum(k_vec * k_vec, axis=0) + 1e-6)
                k_vec = k_vec * k_inv_norm
            v_vec = tl.load(
                v_ptr + b_idx * v_b_stride + t * v_t_stride + u * v_u_stride + hv * v_h_stride + v_offs,
                mask=v_mask,
                other=0.0,
            ).to(tl.float32)
            b_logit = tl.load(
                b_ptr + b_idx * b_b_stride + t * b_t_stride + u * b_u_stride + hv
            ).to(tl.float32)
            beta = tl.sigmoid(b_logit)
            pred = tl.sum(state * k_vec[None, :], axis=1)
            delta = beta * (v_vec - pred)
            state = state + delta[:, None] * k_vec[None, :]

        q_vec = tl.load(
            q_ptr + b_idx * q_b_stride + t * q_t_stride + hqk * q_h_stride + k_offs
        ).to(tl.float32)
        if USE_QK_L2NORM:
            q_inv_norm = libdevice.rsqrt(tl.sum(q_vec * q_vec, axis=0) + 1e-6)
            q_vec = q_vec * q_inv_norm
        out_vec = scale * tl.sum(state * q_vec[None, :], axis=1)
        tl.store(
            out_ptr + b_idx * out_b_stride + t * out_t_stride + hv * out_h_stride + v_offs,
            out_vec.to(out_ptr.dtype.element_ty),
            mask=v_mask,
        )

        if SCATTER_PER_TOKEN and (not DISABLE_STATE_UPDATE):
            step_slot = tl.load(ssm_idx_ptr + b_idx * ssm_b_stride + t).to(tl.int64)
            if step_slot >= 0:
                dst = state_pool_ptr + step_slot * state_slot_stride + hv * state_h_stride
                tl.store(
                    dst + v_offs[:, None] * K_DIM + k_offs[None, :],
                    state,
                    mask=v_mask[:, None],
                )

    if (not SCATTER_PER_TOKEN) and (not DISABLE_STATE_UPDATE):
        out_slot = tl.load(out_idx_ptr + b_idx).to(tl.int64)
        if out_slot >= 0:
            dst = state_pool_ptr + out_slot * state_slot_stride + hv * state_h_stride
            tl.store(
                dst + v_offs[:, None] * K_DIM + k_offs[None, :],
                state,
                mask=v_mask[:, None],
            )


class PreparedBoundedLogDecay:
    """Prepared Triton kernel computing ``max(-exp(A_log) * softplus(a + dt_bias), lower_bound)``."""

    def __init__(
        self,
        decay: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        output: torch.Tensor,
        *,
        lower_bound: float,
    ) -> None:
        if decay.ndim != 2 or decay.stride(1) != 1:
            raise ValueError("Expected [tokens, heads] decay logits with contiguous heads")
        heads = decay.shape[1]
        if a_log.shape != (heads,) or dt_bias.shape != (heads,):
            raise ValueError(f"Expected a_log and dt_bias shape ({heads},)")
        if output.shape != decay.shape or output.dtype != torch.float32 or not output.is_contiguous():
            raise ValueError("Expected contiguous float32 output matching decay")

        block_size = 1024
        self.grid = (triton.cdiv(decay.numel(), block_size), 1, 1)
        self.options = {"HEADS": heads, "BLOCK_SIZE": block_size}
        self._args = (
            decay,
            a_log,
            dt_bias,
            output,
            decay.stride(0),
            decay.numel(),
            float(lower_bound),
        )
        self.compiled = warmup_triton(
            _bounded_log_decay_kernel,
            self._args,
            self.grid,
            **self.options,
        )

    def __call__(self) -> None:
        launch_triton(
            _bounded_log_decay_kernel,
            self.compiled,
            self._args,
            self.grid,
            **self.options,
        )


class Sm103GdpPrefill:
    """Prepared SM103 cuDNN Frost Gated DeltaProduct prefill over an FP32 state pool.

    Supports both Nano (unbounded in-kernel decay, ``lower_bound=None``) and Flash
    (bounded log-decay ``lower_bound=-20.0`` via ``PreparedBoundedLogDecay``). Builds
    and caches the cuDNN graph once during preparation so graph replay invokes
    ``graph.execute`` directly with caller-owned buffers and workspace.
    """

    def __init__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        decay: torch.Tensor,
        beta_logits: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        ssm_state: torch.Tensor,
        state_indices: torch.Tensor,
        cu_seqlens: torch.Tensor,
        output: torch.Tensor,
        *,
        lower_bound: float | None = None,
        workspace_box: list[torch.Tensor | None] | None = None,
        log_decay_buf: torch.Tensor | None = None,
    ) -> None:
        from cudnn.linear_attention.ops import gdp as cudnn_gdp
        from cudnn.linear_attention.ops.common import get_handle

        if q.ndim != 3 or k.ndim != 4 or v.ndim != 4:
            raise ValueError(
                "Expected q [T, H, K], k [T, U, H, K], v [T, U, HV, V]"
            )
        if beta_logits.dtype != torch.float32 or not beta_logits.is_contiguous():
            raise ValueError("cuDNN GDP prefill requires contiguous float32 beta_logits [T, U, HV]")
        if ssm_state.ndim != 4 or ssm_state.dtype != torch.float32:
            raise ValueError("Expected float32 ssm_state [pool, HV, V, K]")

        self.q = q
        self.k = k
        self.v = v
        self.beta_logits = beta_logits
        self.a_log = a_log
        self.dt_bias = dt_bias
        self.ssm_state = ssm_state
        self.state_indices = state_indices
        self.cu_seqlens = cu_seqlens
        self.output = output
        self.in_kernel_decay = lower_bound is None
        self.num_householder = k.shape[1]

        if lower_bound is not None:
            self.log_decay = (
                torch.empty(decay.shape, dtype=torch.float32, device=decay.device)
                if log_decay_buf is None
                else log_decay_buf
            )
            self.bounded_decay = PreparedBoundedLogDecay(
                decay, a_log, dt_bias, self.log_decay, lower_bound=lower_bound
            )
            self.bounded_decay()
            decay_in = self.log_decay
        else:
            self.log_decay = None
            self.bounded_decay = None
            decay_in = decay

        # Preserve caller state_pool rows touched during cuDNN graph warmup so
        # preparation has no side-effect mutation on live state slots.
        valid_slots = state_indices[state_indices >= 0].unique().long()
        saved_slots = ssm_state.index_select(0, valid_slots).clone() if valid_slots.numel() > 0 else None

        # Build and cache the cuDNN Frost graph during preparation.
        # Evict any prior entry matching this exact execution so `built` captures
        # the exact graph for this shape even across repeated prompt lengths.
        known = set(cudnn_gdp.fprop_cache)
        fwd = cudnn_gdp.run_gdp_fwd(
            q,
            k,
            v,
            decay_in,
            beta_logits,
            cu_seqlens,
            self.num_householder,
            scale=1.0 / math.sqrt(q.shape[-1]),
            initial_state=ssm_state,
            final_state_out=ssm_state,
            state_indices=state_indices,
            a_log=a_log if self.in_kernel_decay else None,
            dt_bias=dt_bias if self.in_kernel_decay else None,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            safe_gate=self.in_kernel_decay,
        )
        if saved_slots is not None:
            ssm_state.index_copy_(0, valid_slots, saved_slots)
        output.copy_(fwd[0])
        built = set(cudnn_gdp.fprop_cache) - known
        if len(built) == 1:
            self._graph, self._tensors = cudnn_gdp.fprop_cache[built.pop()]
        else:
            # Find the matching cached graph by exact q/k/v shapes when reused.
            matched = None
            for graph, tensors in cudnn_gdp.fprop_cache.values():
                if (
                    tuple(tensors["q"].get_dim()) == tuple(q.shape)
                    and tuple(tensors["k"].get_dim()) == tuple(k.shape)
                    and tuple(tensors["O"].get_dim()) == tuple(output.shape)
                    and (self.in_kernel_decay == ("a_log" in tensors))
                ):
                    matched = (graph, tensors)
                    break
            if matched is None:
                matched = next(reversed(cudnn_gdp.fprop_cache.values()))
            self._graph, self._tensors = matched
        self._handle = get_handle(q.device)
        ws_bytes = max(int(self._graph.get_workspace_size()), 1)
        if workspace_box is not None:
            existing = workspace_box[0]
            if existing is None or existing.numel() < ws_bytes:
                existing = torch.empty(ws_bytes, dtype=torch.uint8, device=q.device)
                workspace_box[0] = existing
            self._workspace = existing[:ws_bytes]
        else:
            self._workspace = torch.empty(ws_bytes, dtype=torch.uint8, device=q.device)
        self._variant_pack = {
            self._tensors["q"]: q,
            self._tensors["k"]: k,
            self._tensors["v"]: v,
            self._tensors["g"]: decay_in,
            self._tensors["beta"]: beta_logits,
            self._tensors["cu"]: cu_seqlens,
            self._tensors["O"]: output,
            self._tensors["state0"]: ssm_state,
            self._tensors["state_indices"]: state_indices,
            self._tensors["fs"]: ssm_state,
        }
        if self.in_kernel_decay:
            self._variant_pack[self._tensors["a_log"]] = a_log
            self._variant_pack[self._tensors["dt_bias"]] = dt_bias

    def __call__(self) -> None:
        import cudnn

        if self.bounded_decay is not None:
            self.bounded_decay()
        cudnn.set_stream(self._handle, torch.cuda.current_stream().cuda_stream)
        self._graph.execute(self._variant_pack, self._workspace, handle=self._handle)


class Sm103GdpDecodeMtp:
    """Prepared SM103 GDP decode / MTP verification kernel over an FP32 state pool.

    Routes Nano (``lower_bound=None``) to FlashInfer's native ``sm_103a``
    ``cake_gated_delta_product_mtp`` kernel and Flash (``lower_bound=-20.0``) to the
    fused Triton SM103 kernel with exact log-decay clamping. Both paths are zero-alloc
    and CUDA-graph capturable, and preserve inactive rows (``initial_state_indices < 0``).
    """

    def __init__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        state_pool: torch.Tensor,
        initial_state_indices: torch.Tensor,
        a_log: torch.Tensor,
        a: torch.Tensor,
        dt_bias: torch.Tensor,
        b: torch.Tensor,
        output: torch.Tensor,
        *,
        lower_bound: float | None = None,
        output_state_indices: torch.Tensor | None = None,
        ssm_state_indices: torch.Tensor | None = None,
        disable_state_update: bool = False,
        use_qk_l2norm: bool = True,
        scale: float | None = None,
        v_tile: int | None = None,
    ) -> None:
        if q.ndim != 4 or k.ndim != 5 or v.ndim != 5:
            raise ValueError(
                "Expected q [B, T, H_QK, K], k [B, T, U, H_QK, K], v [B, T, U, H_V, V]"
            )
        batch, t_steps, h_qk, k_dim = q.shape
        if v_tile is None:
            v_tile = 4 if t_steps == 1 else 8
        _, _, num_householder, h_v, v_dim = v.shape
        if k_dim != 128 or v_dim != 64:
            raise ValueError(f"Expected K=128, V=64, got K={k_dim}, V={v_dim}")
        if state_pool.ndim != 4 or state_pool.dtype != torch.float32 or state_pool.shape[1:] != (h_v, v_dim, k_dim):
            raise ValueError(f"Expected float32 state_pool [pool, {h_v}, {v_dim}, {k_dim}]")
        if output.shape != (batch, t_steps, h_v, v_dim):
            raise ValueError(f"Expected output shape {(batch, t_steps, h_v, v_dim)}, got {tuple(output.shape)}")

        self.q = q
        self.k = k
        self.v = v
        self.state_pool = state_pool
        self.initial_state_indices = initial_state_indices
        self.output_state_indices = (
            initial_state_indices if output_state_indices is None else output_state_indices
        )
        self.ssm_state_indices = ssm_state_indices
        self.a_log = a_log.float().contiguous() if a_log.dtype != torch.float32 else a_log
        self.a = a
        self.dt_bias = dt_bias
        self.b = b
        self.output = output
        self.disable_state_update = disable_state_update
        self.use_qk_l2norm = use_qk_l2norm
        self.scale = (1.0 / math.sqrt(k_dim)) if scale is None else float(scale)
        self.lower_bound = lower_bound

        # Use FlashInfer's native sm_103a Cake GDP kernel when decay is unbounded.
        self.use_cake = lower_bound is None
        if self.use_cake:
            from flashinfer.cake_gdp import cake_gated_delta_product_mtp, is_cake_gdp_supported

            if not is_cake_gdp_supported(q.device):
                self.use_cake = False
            else:
                self._cake_fn = cake_gated_delta_product_mtp

        if not self.use_cake:
            scatter = ssm_state_indices is not None
            dummy_ssm = initial_state_indices
            self.grid = (batch, h_v, triton.cdiv(v_dim, v_tile))
            self.num_warps = 4
            self.options = {
                "T_STEPS": t_steps,
                "NUM_HOUSEHOLDER": num_householder,
                "H_QK": h_qk,
                "H_V": h_v,
                "K_DIM": k_dim,
                "V_DIM": v_dim,
                "V_TILE": v_tile,
                "HAS_LOWER_BOUND": lower_bound is not None,
                "USE_QK_L2NORM": use_qk_l2norm,
                "DISABLE_STATE_UPDATE": disable_state_update,
                "SCATTER_PER_TOKEN": scatter,
            }
            self._args = (
                q,
                k,
                v,
                state_pool,
                initial_state_indices,
                self.output_state_indices,
                ssm_state_indices if scatter else dummy_ssm,
                self.a_log,
                a,
                dt_bias,
                b,
                output,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                k.stride(0),
                k.stride(1),
                k.stride(2),
                k.stride(3),
                v.stride(0),
                v.stride(1),
                v.stride(2),
                v.stride(3),
                a.stride(0),
                a.stride(1),
                b.stride(0),
                b.stride(1),
                b.stride(2),
                output.stride(0),
                output.stride(1),
                output.stride(2),
                ssm_state_indices.stride(0) if scatter else 0,
                state_pool.stride(0),
                state_pool.stride(1),
                self.scale,
                0.0 if lower_bound is None else float(lower_bound),
            )
            valid_slots = (
                ssm_state_indices[ssm_state_indices >= 0].unique().long()
                if scatter
                else self.output_state_indices[self.output_state_indices >= 0].unique().long()
            )
            saved_ssm = (
                state_pool.index_select(0, valid_slots).clone()
                if (not disable_state_update and valid_slots.numel() > 0)
                else None
            )
            self.compiled = warmup_triton(
                _gdp_decode_mtp_kernel,
                self._args,
                self.grid,
                num_warps=self.num_warps,
                **self.options,
            )
            if saved_ssm is not None:
                state_pool.index_copy_(0, valid_slots, saved_ssm)

    def __call__(self) -> None:
        if self.use_cake:
            self._cake_fn(
                self.q,
                self.k,
                self.v,
                self.state_pool,
                self.initial_state_indices,
                self.a_log,
                self.a,
                self.dt_bias,
                self.b,
                scale=self.scale,
                output=self.output,
                ssm_state_indices=self.ssm_state_indices,
                disable_state_update=self.disable_state_update,
                use_qk_l2norm=self.use_qk_l2norm,
                output_state_indices=self.output_state_indices,
            )
        else:
            launch_triton(
                _gdp_decode_mtp_kernel,
                self.compiled,
                self._args,
                self.grid,
                num_warps=self.num_warps,
                **self.options,
            )

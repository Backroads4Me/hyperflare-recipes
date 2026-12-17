# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Wide residual stream operations and tanh-clamped squared-ReLU activation for SM103.

NemoChonk (Mistral 5) maintains ``num_residuals`` parallel residual streams of width
``hidden_size`` packed as ``[rows, num_residuals * hidden_size]``. Each sublayer reads
a learned sigmoid-weighted combination of the streams, applies RMSNorm, and optionally
quantizes the normalized activations to dynamic MXFP8 (E4M3 with upward-rounded UE8M0
32-element block scales in Blackwell 128x4 swizzled MMA layout). After a sublayer
computes its update, each stream retains ``1 - max_forget * sigmoid(-retention_logit)``
of its prior state and adds ``2 * sigmoid(write_logit) * update``.

Writing a completed sublayer's update and reading the following sublayer's input (plus
an optional second shortcut read for parallel routed MoE execution) are fused into one
Triton launch so the wide residual tensor traverses DRAM once per sublayer boundary.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ignition.preparation.triton import launch_triton, warmup_triton


@triton.jit
def _rms_norm_and_optional_mxfp8(
    mix,
    weight_ptr,
    out_ptr,
    q_ptr,
    scale_ptr,
    row,
    cols,
    mask,
    valid,
    out_row_stride,
    eps,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    STORE_NORMED: tl.constexpr,
    QUANTIZE: tl.constexpr,
):
    weight = tl.load(weight_ptr + cols, mask=mask, other=0.0)
    x = mix.to(weight.dtype).to(tl.float32)
    variance = libdevice.div_rn(
        tl.sum(x * x, axis=0), tl.full([], HIDDEN_SIZE, tl.float32)
    )
    normed = (x * libdevice.rsqrt(variance + eps) * weight.to(tl.float32)).to(
        weight.dtype
    )
    if STORE_NORMED:
        tl.store(out_ptr + row * out_row_stride + cols, normed, mask=mask)
    if QUANTIZE:
        groups = tl.arange(0, BLOCK_SIZE // 32)
        offs = groups[:, None] * 32 + tl.arange(0, 32)[None, :]
        y = tl.reshape(normed.to(tl.float32), (BLOCK_SIZE // 32, 32))
        bits = (tl.max(tl.abs(y), axis=1) * (1.0 / 448.0)).to(tl.int32, bitcast=True)
        exponent = (bits >> 23) & 0xFF
        mantissa = bits & 0x7FFFFF
        round_up = (mantissa != 0) & ((exponent != 0) | (mantissa > 0x400000))
        e8m0 = tl.minimum(exponent + round_up.to(tl.int32), 254)
        inv_scale = tl.where(
            e8m0 == 0, 0.0, ((254 - e8m0) << 23).to(tl.float32, bitcast=True)
        )
        quant = tl.maximum(tl.minimum(y * inv_scale[:, None], 448.0), -448.0)
        tl.store(
            q_ptr + row * HIDDEN_SIZE + offs,
            quant.to(tl.float8e4nv, fp_downcast_rounding="rtne"),
            mask=(offs < HIDDEN_SIZE) & valid,
        )
        # Blackwell 128x4 swizzled block-scale layout for FlashInfer / CuTe MMA.
        sf_offs = (
            (groups % 4)
            + (groups // 4) * 512
            + (row % 32) * 16
            + ((row % 128) // 32) * 4
            + (row // 128) * 128 * (HIDDEN_SIZE // 32)
        )
        e8m0 = tl.where(valid, e8m0, 0)
        tl.store(
            scale_ptr + sf_offs,
            e8m0.to(tl.uint8),
            mask=groups < (HIDDEN_SIZE // 32),
        )


@triton.jit
def _wide_residual_step_kernel(
    streams_ptr,
    new_streams_ptr,
    update_ptr,
    extra_update_ptr,
    write_logit_ptr,
    retention_logit_ptr,
    read_logit1_ptr,
    weight1_ptr,
    out1_ptr,
    q1_ptr,
    scale1_ptr,
    read_logit2_ptr,
    weight2_ptr,
    out2_ptr,
    q2_ptr,
    scale2_ptr,
    num_tokens,
    streams_row_stride,
    update_row_stride,
    extra_update_row_stride,
    out1_row_stride,
    out2_row_stride,
    eps1,
    eps2,
    max_forget,
    NUM_STREAMS: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    WRITE: tl.constexpr,
    EXTRA_UPDATE: tl.constexpr,
    READ1: tl.constexpr,
    STORE_NORMED1: tl.constexpr,
    QUANTIZE1: tl.constexpr,
    READ2: tl.constexpr,
    STORE_NORMED2: tl.constexpr,
    QUANTIZE2: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    valid = row < num_tokens
    mask = (cols < HIDDEN_SIZE) & valid
    row_ptr = streams_ptr + row * streams_row_stride

    if WRITE:
        update = tl.load(
            update_ptr + row * update_row_stride + cols, mask=mask, other=0.0
        ).to(tl.float32)
        if EXTRA_UPDATE:
            update = update + tl.load(
                extra_update_ptr + row * extra_update_row_stride + cols,
                mask=mask,
                other=0.0,
            ).to(tl.float32)

    mix1 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    mix2 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)

    for s in tl.static_range(NUM_STREAMS):
        x = tl.load(row_ptr + s * HIDDEN_SIZE + cols, mask=mask, other=0.0)
        if WRITE:
            write_scale = tl.sigmoid(tl.load(write_logit_ptr + s).to(tl.float32)) * 2.0
            retention = tl.fma(
                tl.sigmoid(-tl.load(retention_logit_ptr + s).to(tl.float32)),
                -max_forget,
                1.0,
            )
            x = tl.fma(update, write_scale, x.to(tl.float32) * retention).to(x.dtype)
            tl.store(
                new_streams_ptr
                + row * HIDDEN_SIZE * NUM_STREAMS
                + s * HIDDEN_SIZE
                + cols,
                x,
                mask=mask,
            )
        if READ1:
            logit1 = tl.load(read_logit1_ptr + s).to(tl.float32)
            factor1 = libdevice.div_rn(
                tl.full([], 1.0, tl.float32), 1.0 + libdevice.exp(-logit1)
            )
            mix1 = tl.fma(factor1.to(x.dtype).to(tl.float32), x.to(tl.float32), mix1)
        if READ2:
            logit2 = tl.load(read_logit2_ptr + s).to(tl.float32)
            factor2 = libdevice.div_rn(
                tl.full([], 1.0, tl.float32), 1.0 + libdevice.exp(-logit2)
            )
            mix2 = tl.fma(factor2.to(x.dtype).to(tl.float32), x.to(tl.float32), mix2)

    if READ1:
        _rms_norm_and_optional_mxfp8(
            mix1,
            weight1_ptr,
            out1_ptr,
            q1_ptr,
            scale1_ptr,
            row,
            cols,
            mask,
            valid,
            out1_row_stride,
            eps1,
            HIDDEN_SIZE,
            BLOCK_SIZE,
            STORE_NORMED1,
            QUANTIZE1,
        )
    if READ2:
        _rms_norm_and_optional_mxfp8(
            mix2,
            weight2_ptr,
            out2_ptr,
            q2_ptr,
            scale2_ptr,
            row,
            cols,
            mask,
            valid,
            out2_row_stride,
            eps2,
            HIDDEN_SIZE,
            BLOCK_SIZE,
            STORE_NORMED2,
            QUANTIZE2,
        )


@triton.jit
def _chunked_norm_and_mxfp8(
    mix,
    inv_rms,
    weight_ptr,
    out_ptr,
    q_ptr,
    scale_ptr,
    row,
    k0,
    cols,
    mask,
    valid,
    out_row_stride,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_K: tl.constexpr,
    STORE_NORMED: tl.constexpr,
    QUANTIZE: tl.constexpr,
):
    weight = tl.load(weight_ptr + cols, mask=mask, other=0.0)
    x = mix.to(weight.dtype).to(tl.float32)
    normed = (x * inv_rms * weight.to(tl.float32)).to(weight.dtype)
    if STORE_NORMED:
        tl.store(out_ptr + row * out_row_stride + cols, normed, mask=mask)
    if QUANTIZE:
        local_groups = tl.arange(0, BLOCK_K // 32)
        groups = (k0 // 32) + local_groups
        offs = groups[:, None] * 32 + tl.arange(0, 32)[None, :]
        y = tl.reshape(normed.to(tl.float32), (BLOCK_K // 32, 32))
        bits = (tl.max(tl.abs(y), axis=1) * (1.0 / 448.0)).to(tl.int32, bitcast=True)
        exponent = (bits >> 23) & 0xFF
        mantissa = bits & 0x7FFFFF
        round_up = (mantissa != 0) & ((exponent != 0) | (mantissa > 0x400000))
        e8m0 = tl.minimum(exponent + round_up.to(tl.int32), 254)
        inv_scale = tl.where(
            e8m0 == 0, 0.0, ((254 - e8m0) << 23).to(tl.float32, bitcast=True)
        )
        quant = tl.maximum(tl.minimum(y * inv_scale[:, None], 448.0), -448.0)
        tl.store(
            q_ptr + row * HIDDEN_SIZE + offs,
            quant.to(tl.float8e4nv, fp_downcast_rounding="rtne"),
            mask=(offs < HIDDEN_SIZE) & valid,
        )
        sf_offs = (
            (groups % 4)
            + (groups // 4) * 512
            + (row % 32) * 16
            + ((row % 128) // 32) * 4
            + (row // 128) * 128 * (HIDDEN_SIZE // 32)
        )
        e8m0 = tl.where(valid, e8m0, 0)
        tl.store(
            scale_ptr + sf_offs,
            e8m0.to(tl.uint8),
            mask=groups < (HIDDEN_SIZE // 32),
        )


@triton.jit
def _wide_residual_step_chunked_kernel(
    streams_ptr,
    new_streams_ptr,
    update_ptr,
    extra_update_ptr,
    write_logit_ptr,
    retention_logit_ptr,
    read_logit1_ptr,
    weight1_ptr,
    out1_ptr,
    q1_ptr,
    scale1_ptr,
    read_logit2_ptr,
    weight2_ptr,
    out2_ptr,
    q2_ptr,
    scale2_ptr,
    num_tokens,
    streams_row_stride,
    update_row_stride,
    extra_update_row_stride,
    out1_row_stride,
    out2_row_stride,
    eps1,
    eps2,
    max_forget,
    NUM_STREAMS: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_K: tl.constexpr,
    WRITE: tl.constexpr,
    EXTRA_UPDATE: tl.constexpr,
    READ1: tl.constexpr,
    STORE_NORMED1: tl.constexpr,
    QUANTIZE1: tl.constexpr,
    READ2: tl.constexpr,
    STORE_NORMED2: tl.constexpr,
    QUANTIZE2: tl.constexpr,
):
    """Chunked 2-pass wide-residual step avoiding register spills on wide prefill batches."""
    row = tl.program_id(0).to(tl.int64)
    valid = row < num_tokens
    row_ptr = streams_ptr + row * streams_row_stride
    new_row_ptr = new_streams_ptr + row * HIDDEN_SIZE * NUM_STREAMS
    k_offs = tl.arange(0, BLOCK_K)

    sum_sq1 = tl.full([], 0.0, tl.float32)
    sum_sq2 = tl.full([], 0.0, tl.float32)

    # Pass 1: apply optional write + accumulate RMSNorm sum-of-squares over BLOCK_K chunks.
    for k0 in range(0, HIDDEN_SIZE, BLOCK_K):
        cols = k0 + k_offs
        mask = (cols < HIDDEN_SIZE) & valid
        if WRITE:
            update = tl.load(
                update_ptr + row * update_row_stride + cols, mask=mask, other=0.0
            ).to(tl.float32)
            if EXTRA_UPDATE:
                update = update + tl.load(
                    extra_update_ptr + row * extra_update_row_stride + cols,
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
        mix1 = tl.zeros([BLOCK_K], dtype=tl.float32)
        mix2 = tl.zeros([BLOCK_K], dtype=tl.float32)
        for s in tl.static_range(NUM_STREAMS):
            x = tl.load(row_ptr + s * HIDDEN_SIZE + cols, mask=mask, other=0.0)
            if WRITE:
                write_scale = tl.sigmoid(tl.load(write_logit_ptr + s).to(tl.float32)) * 2.0
                retention = tl.fma(
                    tl.sigmoid(-tl.load(retention_logit_ptr + s).to(tl.float32)),
                    -max_forget,
                    1.0,
                )
                x = tl.fma(update, write_scale, x.to(tl.float32) * retention).to(x.dtype)
                tl.store(new_row_ptr + s * HIDDEN_SIZE + cols, x, mask=mask)
            if READ1:
                logit1 = tl.load(read_logit1_ptr + s).to(tl.float32)
                factor1 = libdevice.div_rn(
                    tl.full([], 1.0, tl.float32), 1.0 + libdevice.exp(-logit1)
                )
                mix1 = tl.fma(factor1.to(x.dtype).to(tl.float32), x.to(tl.float32), mix1)
            if READ2:
                logit2 = tl.load(read_logit2_ptr + s).to(tl.float32)
                factor2 = libdevice.div_rn(
                    tl.full([], 1.0, tl.float32), 1.0 + libdevice.exp(-logit2)
                )
                mix2 = tl.fma(factor2.to(x.dtype).to(tl.float32), x.to(tl.float32), mix2)
        if READ1:
            x1 = mix1.to(weight1_ptr.dtype.element_ty).to(tl.float32)
            sum_sq1 += tl.sum(x1 * x1, axis=0)
        if READ2:
            x2 = mix2.to(weight2_ptr.dtype.element_ty).to(tl.float32)
            sum_sq2 += tl.sum(x2 * x2, axis=0)

    if (not READ1) and (not READ2):
        return

    inv_rms1 = libdevice.rsqrt(
        libdevice.div_rn(sum_sq1, tl.full([], HIDDEN_SIZE, tl.float32)) + eps1
    )
    inv_rms2 = libdevice.rsqrt(
        libdevice.div_rn(sum_sq2, tl.full([], HIDDEN_SIZE, tl.float32)) + eps2
    )
    src_row_ptr = new_row_ptr if WRITE else row_ptr

    # Pass 2: normalize and optionally MXFP8-quantize from L1-resident updated streams.
    for k0 in range(0, HIDDEN_SIZE, BLOCK_K):
        cols = k0 + k_offs
        mask = (cols < HIDDEN_SIZE) & valid
        mix1 = tl.zeros([BLOCK_K], dtype=tl.float32)
        mix2 = tl.zeros([BLOCK_K], dtype=tl.float32)
        for s in tl.static_range(NUM_STREAMS):
            x = tl.load(src_row_ptr + s * HIDDEN_SIZE + cols, mask=mask, other=0.0)
            if READ1:
                logit1 = tl.load(read_logit1_ptr + s).to(tl.float32)
                factor1 = libdevice.div_rn(
                    tl.full([], 1.0, tl.float32), 1.0 + libdevice.exp(-logit1)
                )
                mix1 = tl.fma(factor1.to(x.dtype).to(tl.float32), x.to(tl.float32), mix1)
            if READ2:
                logit2 = tl.load(read_logit2_ptr + s).to(tl.float32)
                factor2 = libdevice.div_rn(
                    tl.full([], 1.0, tl.float32), 1.0 + libdevice.exp(-logit2)
                )
                mix2 = tl.fma(factor2.to(x.dtype).to(tl.float32), x.to(tl.float32), mix2)
        if READ1:
            _chunked_norm_and_mxfp8(
                mix1,
                inv_rms1,
                weight1_ptr,
                out1_ptr,
                q1_ptr,
                scale1_ptr,
                row,
                k0,
                cols,
                mask,
                valid,
                out1_row_stride,
                HIDDEN_SIZE,
                BLOCK_K,
                STORE_NORMED1,
                QUANTIZE1,
            )
        if READ2:
            _chunked_norm_and_mxfp8(
                mix2,
                inv_rms2,
                weight2_ptr,
                out2_ptr,
                q2_ptr,
                scale2_ptr,
                row,
                k0,
                cols,
                mask,
                valid,
                out2_row_stride,
                HIDDEN_SIZE,
                BLOCK_K,
                STORE_NORMED2,
                QUANTIZE2,
            )


@triton.jit
def _clamped_relu2_kernel(
    x_ptr,
    out_ptr,
    num_elements,
    clamp_scale,
    inv_clamp_scale,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    clamped = clamp_scale * libdevice.tanh(x * inv_clamp_scale)
    relu = tl.maximum(0.0, clamped)
    tl.store(out_ptr + offsets, (relu * relu).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _clamped_relu2_mxfp8_kernel(
    x_ptr,
    q_ptr,
    scale_ptr,
    num_tokens,
    clamp_scale,
    inv_clamp_scale,
    WIDTH: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    valid = row < num_tokens
    groups = tl.arange(0, BLOCK_SIZE // 32)
    offs = groups[:, None] * 32 + tl.arange(0, 32)[None, :]
    mask = (offs < WIDTH) & valid
    x = tl.load(x_ptr + row * WIDTH + offs, mask=mask, other=0.0).to(tl.float32)
    clamped = clamp_scale * libdevice.tanh(x * inv_clamp_scale)
    relu = tl.maximum(0.0, clamped)
    # Match BF16 intermediate rounding before dynamic MXFP8 quantization.
    y = (relu * relu).to(x_ptr.dtype.element_ty).to(tl.float32)
    bits = (tl.max(tl.abs(y), axis=1) * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    round_up = (mantissa != 0) & ((exponent != 0) | (mantissa > 0x400000))
    e8m0 = tl.minimum(exponent + round_up.to(tl.int32), 254)
    inv_scale = tl.where(
        e8m0 == 0, 0.0, ((254 - e8m0) << 23).to(tl.float32, bitcast=True)
    )
    quant = tl.maximum(tl.minimum(y * inv_scale[:, None], 448.0), -448.0)
    tl.store(
        q_ptr + row * WIDTH + offs,
        quant.to(tl.float8e4nv, fp_downcast_rounding="rtne"),
        mask=mask,
    )
    sf_offs = (
        (groups % 4)
        + (groups // 4) * 512
        + (row % 32) * 16
        + ((row % 128) // 32) * 4
        + (row // 128) * 128 * (WIDTH // 32)
    )
    e8m0 = tl.where(valid, e8m0, 0)
    tl.store(scale_ptr + sf_offs, e8m0.to(tl.uint8), mask=groups < (WIDTH // 32))


def swizzled_mxfp8_scale_shape(rows: int, cols: int) -> tuple[int, int]:
    """Return padded ``[padded_rows, padded_scale_cols]`` for Blackwell 128x4 MMA scales."""
    if cols % 32 != 0:
        raise ValueError(f"MXFP8 block quantization requires cols divisible by 32, got {cols}")
    padded_rows = ((rows + 127) // 128) * 128
    scale_cols = ((cols // 32 + 3) // 4) * 4
    return padded_rows, scale_cols


def _grid_rows(rows: int, quantize: bool) -> int:
    return ((rows + 127) // 128) * 128 if quantize else rows


class PreparedWideResidualStep:
    """Prepared fused wide-residual write, read, RMSNorm, and optional MXFP8 quantization.

    All scratch and output tensors are owned by the caller so CUDA graph capture
    performs no steady-state allocations. When ``quantize1`` or ``quantize2`` is set,
    the launch grid rounds up to a multiple of 128 rows so Blackwell swizzled UE8M0
    padding tiles are zero-filled deterministically.
    """

    def __init__(
        self,
        streams: torch.Tensor,
        *,
        num_streams: int,
        hidden_size: int,
        max_forget: float = 0.1,
        new_streams: torch.Tensor | None = None,
        update: torch.Tensor | None = None,
        extra_update: torch.Tensor | None = None,
        write_logit: torch.Tensor | None = None,
        retention_logit: torch.Tensor | None = None,
        read_logit1: torch.Tensor | None = None,
        weight1: torch.Tensor | None = None,
        out1: torch.Tensor | None = None,
        q1: torch.Tensor | None = None,
        scale1: torch.Tensor | None = None,
        eps1: float = 1e-5,
        read_logit2: torch.Tensor | None = None,
        weight2: torch.Tensor | None = None,
        out2: torch.Tensor | None = None,
        q2: torch.Tensor | None = None,
        scale2: torch.Tensor | None = None,
        eps2: float = 1e-5,
    ) -> None:
        rows = streams.shape[0]
        if streams.ndim != 2 or streams.shape[1] != num_streams * hidden_size:
            raise ValueError(
                f"Expected streams [rows, {num_streams * hidden_size}], got {tuple(streams.shape)}"
            )
        if hidden_size % 32 != 0:
            raise ValueError(f"Expected hidden_size divisible by 32, got {hidden_size}")

        write = update is not None
        extra = extra_update is not None
        read1 = read_logit1 is not None
        read2 = read_logit2 is not None
        quant1 = q1 is not None
        quant2 = q2 is not None
        store1 = out1 is not None
        store2 = out2 is not None

        if write and (write_logit is None or retention_logit is None):
            raise ValueError("wide-residual write requires write_logit and retention_logit")
        if extra and not write:
            raise ValueError("extra_update requires update")
        if read1 and weight1 is None:
            raise ValueError("read1 requires weight1")
        if read2 and weight2 is None:
            raise ValueError("read2 requires weight2")
        if quant1 and scale1 is None:
            raise ValueError("q1 requires scale1")
        if quant2 and scale2 is None:
            raise ValueError("q2 requires scale2")

        dummy = streams
        self.rows = rows
        self.hidden_size = hidden_size
        self.num_streams = num_streams
        self.grid = (_grid_rows(rows, quant1 or quant2), 1, 1)
        self.chunked = rows > 32 and hidden_size > 4096
        if self.chunked:
            self._kernel = _wide_residual_step_chunked_kernel
            self.num_warps = 4
            size_opts = {"BLOCK_K": 1024}
        else:
            self._kernel = _wide_residual_step_kernel
            block_size = triton.next_power_of_2(hidden_size)
            self.num_warps = 4 if block_size <= 4096 else 8
            size_opts = {"BLOCK_SIZE": block_size}
        self.options = {
            "NUM_STREAMS": num_streams,
            "HIDDEN_SIZE": hidden_size,
            **size_opts,
            "WRITE": write,
            "EXTRA_UPDATE": extra,
            "READ1": read1,
            "STORE_NORMED1": store1,
            "QUANTIZE1": quant1,
            "READ2": read2,
            "STORE_NORMED2": store2,
            "QUANTIZE2": quant2,
        }
        self._args = (
            streams,
            streams if new_streams is None else new_streams,
            dummy if update is None else update,
            dummy if extra_update is None else extra_update,
            dummy if write_logit is None else write_logit,
            dummy if retention_logit is None else retention_logit,
            dummy if read_logit1 is None else read_logit1,
            dummy if weight1 is None else weight1,
            dummy if out1 is None else out1,
            dummy if q1 is None else q1,
            dummy if scale1 is None else scale1,
            dummy if read_logit2 is None else read_logit2,
            dummy if weight2 is None else weight2,
            dummy if out2 is None else out2,
            dummy if q2 is None else q2,
            dummy if scale2 is None else scale2,
            rows,
            streams.stride(0),
            0 if update is None else update.stride(0),
            0 if extra_update is None else extra_update.stride(0),
            0 if out1 is None else out1.stride(0),
            0 if out2 is None else out2.stride(0),
            float(eps1),
            float(eps2),
            float(max_forget),
        )
        self.compiled = warmup_triton(
            self._kernel,
            self._args,
            self.grid,
            num_warps=self.num_warps,
            **self.options,
        )

    def __call__(self) -> None:
        launch_triton(
            self._kernel,
            self.compiled,
            self._args,
            self.grid,
            num_warps=self.num_warps,
            **self.options,
        )


class PreparedClampedReLU2:
    """Prepared non-gated tanh-clamped squared-ReLU activation: ``relu(L * tanh(x / L))^2``.

    When ``q_out`` and ``scale_out`` are supplied, fuses dynamic MXFP8 quantization
    (UE8M0 32-element block scales in Blackwell 128x4 swizzled layout) for MXFP8 FFN
    down-projections.
    """

    def __init__(
        self,
        x: torch.Tensor,
        *,
        clamp_scale: float = 16.0,
        out: torch.Tensor | None = None,
        q_out: torch.Tensor | None = None,
        scale_out: torch.Tensor | None = None,
    ) -> None:
        if not x.is_contiguous():
            raise ValueError("PreparedClampedReLU2 requires a contiguous input tensor")
        if clamp_scale <= 0.0:
            raise ValueError(f"clamp_scale must be positive, got {clamp_scale}")
        self.fused_mxfp8 = q_out is not None
        if self.fused_mxfp8:
            if x.ndim != 2 or scale_out is None:
                raise ValueError("Fused MXFP8 ClampedReLU2 requires 2D input and scale_out")
            rows, width = x.shape
            if width % 32 != 0:
                raise ValueError(f"Fused MXFP8 ClampedReLU2 requires width % 32 == 0, got {width}")
            block_size = triton.next_power_of_2(width)
            self.num_warps = 4 if block_size <= 4096 else 8
            self.grid = (_grid_rows(rows, True), 1, 1)
            self.options = {"WIDTH": width, "BLOCK_SIZE": block_size}
            self._args = (
                x,
                q_out,
                scale_out,
                rows,
                float(clamp_scale),
                float(1.0 / clamp_scale),
            )
            self.compiled = warmup_triton(
                _clamped_relu2_mxfp8_kernel,
                self._args,
                self.grid,
                num_warps=self.num_warps,
                **self.options,
            )
        else:
            if out is None or out.shape != x.shape or not out.is_contiguous():
                raise ValueError("PreparedClampedReLU2 requires a contiguous output matching x")
            num_elements = x.numel()
            block_size = 1024
            self.num_warps = 4
            self.grid = (triton.cdiv(num_elements, block_size), 1, 1)
            self.options = {"BLOCK_SIZE": block_size}
            self._args = (
                x,
                out,
                num_elements,
                float(clamp_scale),
                float(1.0 / clamp_scale),
            )
            self.compiled = warmup_triton(
                _clamped_relu2_kernel,
                self._args,
                self.grid,
                num_warps=self.num_warps,
                **self.options,
            )

    def __call__(self) -> None:
        kernel = _clamped_relu2_mxfp8_kernel if self.fused_mxfp8 else _clamped_relu2_kernel
        launch_triton(
            kernel,
            self.compiled,
            self._args,
            self.grid,
            num_warps=self.num_warps,
            **self.options,
        )

# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM103 CUDA-graph-capturable single-layer NemoChonk MTP drafter (depth 3).

Implements ``mtp_layers.0`` for both Nano (``shortcut_moe=True``, 4 DSA heads,
MXFP8 dense projections) and Flash (``shortcut_moe=False``, 8 DSA heads, BF16
dense projections) over BF16 paged MQA KV caches (``PreparedSparseAttention``),
132-byte planar FP8 DSA index pages (``Sm103NemochonkIndexer``), and 512-expert
MXFP4-CSF routed MoE.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.sm103_sparse_attention import PreparedSparseAttention
from hyperflare_recipes.components.sparse_mqa_sm103 import Sm103NemochonkIndexer
from hyperflare_recipes.components.wide_residual import (
    PreparedClampedReLU2,
    swizzled_mxfp8_scale_shape,
)
from ignition.preparation.triton import launch_triton, warmup_triton

from .config import PAGE_TOKENS
from .decoder import (
    DecoderScratch,
    PreparedLayerNorm,
    PreparedRmsNorm,
    _PreparedLatentMoE,
    run_linear_into,
)
from .pool import ContinuationPool
from .weights import ModelWeights, MtpWeights


@triton.jit
def _write_bf16_mqa_kv_kernel(
    k_ptr,
    v_ptr,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    k_row_stride,
    v_row_stride,
    cache_page_stride,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """Write BF16 ``[rows, 256]`` K and V vectors into paged ``[pages, PAGE_SIZE, 1, 256]`` caches."""
    tok = tl.program_id(0).to(tl.int64)
    slot = tl.load(slot_mapping_ptr + tok).to(tl.int64)
    if slot < 0:
        return
    cols = tl.arange(0, HEAD_DIM)
    page = slot // PAGE_SIZE
    off = slot % PAGE_SIZE
    dst_off = page * cache_page_stride + off * HEAD_DIM + cols
    tl.store(k_cache_ptr + dst_off, tl.load(k_ptr + tok * k_row_stride + cols))
    tl.store(v_cache_ptr + dst_off, tl.load(v_ptr + tok * v_row_stride + cols))


class PreparedBf16MqaKvWrite:
    """Zero-allocation CUDA-graph writer for MTP BF16 MQA KV pages."""

    def __init__(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        rows, head_dim = k.shape
        page_size = k_cache.shape[1]
        self.grid = (rows, 1, 1)
        self.options = {"PAGE_SIZE": page_size, "HEAD_DIM": head_dim}
        self._args = (
            k,
            v,
            k_cache,
            v_cache,
            slot_mapping,
            k.stride(0),
            v.stride(0),
            k_cache.stride(0),
        )
        self.compiled = warmup_triton(
            _write_bf16_mqa_kv_kernel, self._args, self.grid, num_warps=2, **self.options
        )

    def __call__(self) -> None:
        launch_triton(
            _write_bf16_mqa_kv_kernel, self.compiled, self._args, self.grid, num_warps=2, **self.options
        )


@dataclass
class MtpScratch:
    """Reusable scratch buffers for one NemoChonk MTP layer."""

    concat_eh: torch.Tensor  # [rows, 2 * dim] bf16
    x: torch.Tensor  # [rows, dim] bf16
    h_out: torch.Tensor  # [rows, dim] bf16

    @classmethod
    def allocate(cls, rows: int, dim: int, device: torch.device) -> MtpScratch:
        return cls(
            concat_eh=torch.empty((rows, 2 * dim), dtype=torch.bfloat16, device=device),
            x=torch.empty((rows, dim), dtype=torch.bfloat16, device=device),
            h_out=torch.empty((rows, dim), dtype=torch.bfloat16, device=device),
        )


class PreparedNemoChonkMtp:
    """Prepared CUDA-graph-capturable single-layer NemoChonk MTP drafter."""

    def __init__(
        self,
        weights: ModelWeights,
        pool: ContinuationPool,
        decoder_scratch: DecoderScratch,
        mtp_scratch: MtpScratch,
        *,
        slot_mapping: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
        positions: torch.Tensor,
        seq_lens: torch.Tensor,
        is_padding: torch.Tensor | None = None,
        next_n: int = 1,
        max_seq_len: int = 8192,
        use_inline_csf: bool = True,
        use_fused_finalize: bool = True,
    ) -> None:
        if weights.mtp is None:
            raise ValueError("ModelWeights was loaded with mtp=False")
        self.weights = weights
        self.mtp_w: MtpWeights = weights.mtp
        self.config = weights.config
        self.pool = pool
        self.ds = decoder_scratch
        self.ms = mtp_scratch
        self.shortcut_moe = weights.config.mtp_shortcut_moe

        cfg = weights.config
        dim = cfg.dim
        rows = mtp_scratch.x.shape[0]
        q_dim = cfg.n_heads * cfg.head_dim

        # Input fusion: [RMSNorm(embed, mtp_norm_e), RMSNorm(h_trunk, mtp_norm_h)] -> mtp_linear.
        self._e_slice = mtp_scratch.concat_eh[:, :dim]
        self._h_slice = mtp_scratch.concat_eh[:, dim:]
        self.norm_e = PreparedRmsNorm(self._e_slice, self.mtp_w.norm_e, self._e_slice, eps=cfg.norm_eps)
        self.norm_h = PreparedRmsNorm(self._h_slice, self.mtp_w.norm_h, self._h_slice, eps=cfg.norm_eps)

        # Attention + optional shortcut pre-norm
        self.attn_norm = PreparedRmsNorm(mtp_scratch.x, self.mtp_w.attention.norm, decoder_scratch.mix_in, eps=cfg.norm_eps)
        self.shortcut_norm = (
            PreparedRmsNorm(
                mtp_scratch.x,
                self.mtp_w.moe.shortcut_pre_norm,
                decoder_scratch.shortcut_in,
                eps=cfg.norm_eps,
            )
            if self.shortcut_moe and self.mtp_w.moe.shortcut_pre_norm is not None
            else None
        )

        # BF16 paged MQA KV + 132B planar FP8 DSA indexer
        k_cache, v_cache, idx_cache = pool.draft_cache()
        self.k_cache = k_cache
        self.v_cache = v_cache
        q_view = decoder_scratch.mqa_qkv[:, :q_dim].view(rows, cfg.n_heads, 256)
        k_view = decoder_scratch.mqa_qkv[:, q_dim : q_dim + 256]
        v_view = decoder_scratch.mqa_qkv[:, q_dim + 256 :]
        self.kv_write = PreparedBf16MqaKvWrite(k_view, v_view, k_cache, v_cache, slot_mapping)

        attn_w = self.mtp_w.attention
        self.q_in_ln = PreparedLayerNorm(
            decoder_scratch.mix_in,
            attn_w.indexer_q_input_norm_w,
            attn_w.indexer_q_input_norm_b,
            decoder_scratch.idx_q_in,
            eps=cfg.dsa_norm_eps,
        )
        self.k_ln = PreparedLayerNorm(
            decoder_scratch.idx_wk_w[:, :128],
            attn_w.indexer_k_norm_w,
            attn_w.indexer_k_norm_b,
            decoder_scratch.idx_k_norm,
            eps=cfg.dsa_norm_eps,
        )
        self.indexer = Sm103NemochonkIndexer(
            decoder_scratch.idx_q_proj.view(rows, cfg.mtp_dsa_n_heads, 128),
            decoder_scratch.idx_wk_w[:, 128:],
            decoder_scratch.idx_k_norm,
            idx_cache,
            slot_mapping,
            block_table,
            seq_lens,
            decoder_scratch.idx_selected,
            next_n=next_n,
            max_seq_len=max_seq_len,
            page_size=PAGE_TOKENS,
            positions=positions,
            requests=requests,
            logits_scratch=decoder_scratch.idx_logits,
            topk_workspace=decoder_scratch.idx_topk_workspace,
        )
        self.sparse_attn = PreparedSparseAttention(
            q_view,
            k_cache,
            v_cache,
            decoder_scratch.idx_selected,
            block_table,
            requests,
            positions,
            decoder_scratch.mqa_attn_out,
            partial=decoder_scratch.mqa_partial,
            partial_lse=decoder_scratch.mqa_partial_lse,
        )

        # Post-attention FFN norm, shared expert, routed MoE, final mtp_norm
        self.ffn_norm = PreparedRmsNorm(mtp_scratch.x, self.mtp_w.moe.ffn_norm, decoder_scratch.ffn_in, eps=cfg.norm_eps)
        self.shared_act = PreparedClampedReLU2(
            decoder_scratch.shared_mid,
            clamp_scale=cfg.clamp_scale,
            out=None if self.mtp_w.moe.shared_w2.is_mxfp8 else decoder_scratch.shared_mid,
            q_out=decoder_scratch.shared_mid_q if self.mtp_w.moe.shared_w2.is_mxfp8 else None,
            scale_out=decoder_scratch.shared_mid_sf if self.mtp_w.moe.shared_w2.is_mxfp8 else None,
        )
        self.routed_moe = _PreparedLatentMoE(
            self.mtp_w.moe,
            weights,
            decoder_scratch,
            is_padding,
            use_inline_csf=use_inline_csf,
            use_fused_finalize=use_fused_finalize,
        )
        self.final_norm = PreparedRmsNorm(mtp_scratch.x, self.mtp_w.norm, mtp_scratch.h_out, eps=cfg.norm_eps)

    def __call__(
        self,
        token_embeddings: torch.Tensor,
        trunk_hidden: torch.Tensor,
        *,
        cache_only: bool = False,
    ) -> torch.Tensor:
        """Run one MTP step on ``(token_embeddings, trunk_hidden)`` -> ``h_out`` for ``output.weight``."""
        ds = self.ds
        ms = self.ms
        rows = ms.x.shape[0]
        attn_w = self.mtp_w.attention
        moe_w = self.mtp_w.moe

        self._e_slice.copy_(token_embeddings)
        self._h_slice.copy_(trunk_hidden)
        self.norm_e()
        self.norm_h()
        ws = ds.gemm_workspace
        run_linear_into(ms.concat_eh, self.mtp_w.linear, ms.x, workspace=ws)

        self.attn_norm()
        if not cache_only and self.shortcut_norm is not None:
            self.shortcut_norm()

        run_linear_into(ds.mix_in, attn_w.wqkv, ds.mqa_qkv, workspace=ws)
        self.kv_write()
        if not cache_only:
            self.q_in_ln()
            run_linear_into(ds.idx_q_in, attn_w.indexer_wq_b, ds.idx_q_proj, workspace=ws)
        run_linear_into(ds.mix_in, attn_w.indexer_wk_weights, ds.idx_wk_w, workspace=ws)
        self.k_ln()
        if cache_only:
            self.indexer.write_only()
            return ms.h_out
        self.indexer()

        self.sparse_attn(self.k_cache, self.v_cache)
        run_linear_into(ds.mqa_attn_out.view(rows, self.config.n_heads * 256), attn_w.wo, ds.mix_out, workspace=ws)
        ms.x.add_(ds.mix_out)

        self.ffn_norm()
        routed_src = ds.shortcut_in if self.shortcut_norm is not None else ds.ffn_in
        self.routed_moe(routed_src, workspace=ws)
        run_linear_into(ds.ffn_in, moe_w.shared_w1, ds.shared_mid, workspace=ws)
        self.shared_act()
        run_linear_into(
            ds.shared_mid,
            moe_w.shared_w2,
            ds.shared_out,
            x_fp8=ds.shared_mid_q,
            x_sf=ds.shared_mid_sf,
            workspace=ws,
        )
        ms.x.add_(ds.routed_out)
        ms.x.add_(ds.shared_out)
        self.final_norm()
        return ms.h_out

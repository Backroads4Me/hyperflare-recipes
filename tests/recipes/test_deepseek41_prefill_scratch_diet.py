# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for DeepSeek-V4.1 prefill scratch and PeerStorage reductions.

Covers:
1. In-place Engram residual mix custom ops (``flare::engram_mix_inplace``,
   ``flare::engram_mix_blocks4_inplace``) and ``PreparedEngram`` ``inplace=True`` /
   default non-mutating contracts.
2. Per-half resident Engram projection (``projection_half`` + ``project_gathered_half``)
   when ``use_projection_gather=False``.
3. ``compact_oneshot`` on TP4 MXFP4 and ``compact_oneshot`` + ``rs_only_dma`` on
   TP2/TP3 TrellisMX (with ``world=4`` kept ``rs_only_dma=False`` for 5-slot ring safety),
   plus ``bootstrap._collective_runtimes`` compact sizing when ``has_dma_prefill=True``.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.recipes.deepseek41 import bootstrap, engram as engram_mod
from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE
from hyperflare_recipes.recipes.deepseek41.tp3_policy import DeepSeek41TP3Policy


def _reference_engram_mix(
    state: torch.Tensor,
    projected: torch.Tensor,
    norm_weight: torch.Tensor,
    mask: torch.Tensor | None,
    eps: float,
) -> torch.Tensor:
    tokens = state.shape[0]
    hidden = state.shape[1] // 4
    proj = projected.view(tokens, 5, hidden).float()
    h = state.view(tokens, 4, hidden).float()
    w = norm_weight.view(4, hidden).float()
    k = proj[:, :4, :]
    v = proj[:, 4:5, :]
    rstd = torch.rsqrt((h * h).mean(dim=-1) + eps) * torch.rsqrt((k * k).mean(dim=-1) + eps)
    dot = ((h * w.unsqueeze(0)) * k).sum(dim=-1) * rstd * (hidden**-0.5)
    magnitude = torch.sqrt(dot.abs().clamp_min(1.0e-6))
    signed = torch.copysign(magnitude, dot)
    gate = torch.sigmoid(signed)
    if mask is not None:
        gate = torch.where(mask[:, None], gate, torch.zeros_like(gate))
    return (h + gate.unsqueeze(-1) * v).to(state.dtype).view(tokens, 4 * hidden)


@pytest.mark.parametrize("use_mask", [False, True])
def test_engram_mix_inplace_op_matches_reference_and_mutates_in_place(use_mask: bool):
    torch.manual_seed(7)
    tokens, hidden, eps = 12, 64, 1.0e-6
    state_src = torch.randn((tokens, 4 * hidden), dtype=torch.bfloat16) * 0.5
    projected = torch.randn((tokens, 5 * hidden), dtype=torch.bfloat16) * 0.5
    norm_w = torch.randn((4 * hidden,), dtype=torch.float32) * 0.3 + 1.0
    mask = None
    if use_mask:
        mask = torch.ones((tokens,), dtype=torch.bool)
        mask[::3] = False

    expected = _reference_engram_mix(state_src, projected, norm_w, mask, eps)
    state_ip = state_src.clone()
    orig_ptr = state_ip.data_ptr()
    engram_mod._engram_mix_inplace_op(state_ip, projected, norm_w, mask, eps)

    assert state_ip.data_ptr() == orig_ptr
    assert torch.equal(state_ip, expected)


def test_engram_mix_blocks4_inplace_matches_out_of_place_and_mutates_in_place():
    torch.manual_seed(11)
    tokens, hidden, eps = 10, 64, 1.0e-6
    block_out = (5 * hidden) // 4
    state_src = torch.randn((tokens, 4 * hidden), dtype=torch.bfloat16) * 0.5
    blocks = tuple(torch.randn((tokens, block_out), dtype=torch.bfloat16) * 0.5 for _ in range(4))
    norm_w = torch.randn((4 * hidden,), dtype=torch.float32) * 0.25 + 1.0
    mask = torch.ones((tokens,), dtype=torch.bool)
    mask[-2:] = False

    out_oop = engram_mod._engram_mix_blocks4(
        state_src, blocks, norm_w, mask, eps=eps, use_cute=False, inplace=False
    )
    state_ip = state_src.clone()
    orig_ptr = state_ip.data_ptr()
    out_ip = engram_mod._engram_mix_blocks4(
        state_ip, blocks, norm_w, mask, eps=eps, use_cute=False, inplace=True
    )

    assert out_ip is state_ip
    assert out_ip.data_ptr() == orig_ptr
    assert torch.equal(out_ip, out_oop)


def test_prepared_engram_mix_and_mix_half_inplace_contract_and_fallback():
    torch.manual_seed(19)
    tokens, hidden, eps = 8, 64, 1.0e-6
    eng = object.__new__(engram_mod.PreparedEngram)
    eng.row_shard_indices = torch.arange(tokens, dtype=torch.long)
    eng.norm_weight = torch.randn((4 * hidden,), dtype=torch.float32) * 0.2 + 1.0
    eng.eps = eps
    eng.mix_plan = None
    eng.mix_blocks4_plan = None
    eng.use_cute_blocks4_mix = False
    eng.supports_fused_post_mix_half = False
    meta = SimpleNamespace(
        positions=torch.arange(tokens, dtype=torch.int32),
        token_ids=torch.arange(tokens, dtype=torch.int32),
    )
    meta.positions[-1] = -1

    src = torch.randn((tokens, 4, hidden), dtype=torch.bfloat16) * 0.4
    proj = torch.randn((tokens, 5 * hidden), dtype=torch.bfloat16) * 0.4
    mask = (meta.positions >= 0) & (meta.token_ids < 129280)
    expected = _reference_engram_mix(src.view(tokens, -1), proj, eng.norm_weight, mask, eps).view_as(src)

    # inplace=True mutates contiguous BF16 input directly and returns it.
    src_ip = src.clone()
    res_ip = eng.mix(src_ip, proj, meta, inplace=True)
    assert res_ip is src_ip
    assert torch.equal(res_ip, expected)

    # mix_half inplace=True mutates each half directly.
    half = tokens // 2
    for half_idx in (0, 1):
        sl = slice(0, half) if half_idx == 0 else slice(half, tokens)
        h_in = src[sl].clone()
        h_res = eng.mix_half(h_in, proj[sl], meta, half_idx, inplace=True)
        assert h_res is h_in
        assert torch.equal(h_res, expected[sl])


def test_prepared_engram_project_gathered_half_dispatch():
    eng = object.__new__(engram_mod.PreparedEngram)
    eng.projection_half = None
    eng.use_projection_gather = False

    with pytest.raises(RuntimeError, match="half-chunk Engram projection"):
        eng.project_gathered_half(torch.zeros((4, 8)))

    seen = []
    eng.projection_half = lambda x, **kw: (seen.append((tuple(x.shape), kw)), x + 1.0)[1]
    inp = torch.ones((4, 8))
    out = eng.project_gathered_half(inp)
    assert torch.equal(out, inp + 1.0)
    assert seen == [((4, 8), {})]

    # use_projection_gather=True forwards rank_bufs / weight_chunks cleanly.
    eng.use_projection_gather = True
    seen.clear()
    eng.project_gathered_half(inp, rank_bufs="rb")
    eng.project_gathered_half(inp, proj_weight_chunks="wc")
    assert seen == [((4, 8), {"rank_bufs": "rb"}), ((4, 8), {"weight_chunks": "wc"})]


@pytest.mark.parametrize(
    ("world", "chunk", "trellismx", "expect_compact", "expect_rs_only", "expect_non_ar_max"),
    [
        (4, 16384, False, True, False, 2048),  # TP4 MXFP4: compact_oneshot ON, rs_only OFF (5-slot ring)
        (3, 18432, False, True, True, 1024),   # TP3 MXFP4: preserved
        (3, 12288, True, True, True, 1024),    # TP3 TrellisMX: compact_oneshot + rs_only_dma ON
        (2, 8192, True, True, True, 1024),     # TP2 TrellisMX: compact_oneshot + rs_only_dma ON
        (4, 16384, True, True, False, 2048),   # TP4 TrellisMX: compact_oneshot ON, rs_only OFF
        (1, 8192, True, False, False, 2048),   # TP1 TrellisMX: unsharded
    ],
)
def test_compact_oneshot_and_rs_only_dma_policy_matrix(
    world: int,
    chunk: int,
    trellismx: bool,
    expect_compact: bool,
    expect_rs_only: bool,
    expect_non_ar_max: int,
):
    sharded = world > 1
    pol = DeepSeek41TP3Policy.resolve(
        world_size=world,
        prefill_chunk_size=chunk,
        row_shard_prefill=sharded,
        row_shard_attention=sharded,
        trellismx=trellismx,
    )
    assert pol.memory.compact_oneshot is expect_compact
    assert pol.prefill.rs_only_dma is expect_rs_only
    assert pol.prefill.non_ar_packed_prefill_max_tokens == expect_non_ar_max


def test_collective_runtimes_compact_oneshot_works_on_tp4_without_rs_only_dma(monkeypatch: pytest.MonkeyPatch):
    pol_tp4 = DeepSeek41TP3Policy.resolve(
        world_size=4,
        prefill_chunk_size=16384,
        row_shard_prefill=True,
        row_shard_attention=True,
    )
    params = replace(
        RECIPE.parameters,
        prefill_chunk=16384,
        row_shard_prefill=True,
        row_shard_attention=True,
        row_shard_prefill_world_sizes=(2, 3, 4),
    )
    cfg = bootstrap.PreparationConfig(
        devices=(0, 1, 2, 3),
        parameters=params,
        policy=pol_tp4,
    )
    assert cfg.pcie_all_reduce_tokens >= 512

    seen_ar_tokens: list[int] = []
    seen_dma_ar_capable: list[bool] = []

    monkeypatch.setattr(
        bootstrap,
        "create_all_reduce_runtime",
        lambda group, device, *, max_tokens, hidden_size, ipc=None: (
            seen_ar_tokens.append(int(max_tokens)) or SimpleNamespace(max_tokens=max_tokens)
        ),
    )
    monkeypatch.setattr(
        bootstrap,
        "create_dma_all_reduce_runtime",
        lambda group, device, *, max_tokens, hidden_size, ipc=None, **kw: (
            seen_dma_ar_capable.append(True) or SimpleNamespace(max_tokens=max_tokens, all_reduce_capable=True)
        ),
    )
    monkeypatch.setattr(bootstrap, "create_all_gather_runtime", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(bootstrap, "create_result_broadcast_runtime", lambda *a, **kw: SimpleNamespace())

    coord = SimpleNamespace(spans_hosts=False)
    core_storage = SimpleNamespace(peer_storage=None)
    bootstrap._collective_runtimes(
        cfg, None, torch.device("cpu"), coordinator=coord, core_storage=core_storage, verification_samples=1
    )

    assert seen_ar_tokens == [bootstrap.ENGRAM_SINGLE_CHUNK_DECODE_TOKENS]
    assert seen_dma_ar_capable == [True]

    # prompt_logprobs=True must stay conservative and use config.pcie_all_reduce_tokens.
    seen_ar_tokens.clear()
    pl_on = replace(params.prompt_logprobs, enabled=True) if params.prompt_logprobs is not None else SimpleNamespace(enabled=True)
    cfg_pl = replace(cfg, parameters=replace(params, prompt_logprobs=pl_on))
    bootstrap._collective_runtimes(
        cfg_pl, None, torch.device("cpu"), coordinator=coord, core_storage=core_storage, verification_samples=1
    )
    assert seen_ar_tokens == [max(cfg_pl.pcie_all_reduce_tokens, bootstrap.ENGRAM_SINGLE_CHUNK_DECODE_TOKENS)]

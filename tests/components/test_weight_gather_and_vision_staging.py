# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for weight_gather, deepseek_vision staging/bounds, vision_staging, side_streams, and ReadinessTimings."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from hyperflare_recipes.components import (
    deepseek_vision,
    delivered_fp8_projection,
    side_streams,
    sm103_projection,
)
from hyperflare_recipes.components import weight_gather
from hyperflare_recipes.components.deepseek_vision import (
    PrefillVisionInputs,
    PreparedVisionGeneration,
    VisionInputs,
    VisionScratch,
    VisionState,
    _tensors_alias,
    _validate_staged_examples_disjoint,
    carve_examples,
    staging_example_donors,
)
from hyperflare_recipes.components.delivered_fp8_projection import (
    DeliveredFP8Projection,
    _readiness_max_intervals,
)
from hyperflare_recipes.components.collectives import StreamEventSlot
from hyperflare_recipes.components.vision_staging import stage_copies
from hyperflare_recipes.components.weight_gather import (
    BOUND_CUR_LAYER,
    BOUND_NEXT_LAYER,
    DS41AttentionWeightGatherer,
    PendingDS41AllGather,
    PendingDS41QbWoaGather,
    PendingDS41WoaGather,
    PendingDS41WobGather,
    WeightGatherCapabilities,
    WeightGatherPolicy,
    _WeightGatherOp,
    _exec_gather,
    _extract_ds41_shard_views,
    _precompact_wob_config,
    _prepack_pair_u8,
    _resolve_runtime_capabilities,
    _run_on_aux_scratch_views_dma_only,
    _weight_dma_gather_unpack_qb_views,
    _weight_dma_gather_unpack_woa_views,
    _weight_dma_unpack_wob_views_on_aux,
    full_ds41_attention_template,
    is_gatherable_ds41_attention,
    reconstruct_ds41_attention_asymmetric_packed,
    reconstruct_ds41_attention_from_rank_shards,
    reconstruct_ds41_attention_scratch_views,
)
from ignition.preparation.scratch import ScratchArena


def _full_policy_namespace(**overrides):
    defaults = dict(
        weight_prepack=True,
        phased_wg_l1_19=True,
        asym_wg_dma=True,
        asym_wob_phased=True,
        wg_scratch_views=True,
        wg_segmented_dma=True,
        wg_woa_views3=True,
        wg_decouple_wob=True,
        wob_double_buf=True,
        vec_unpack_views3=True,
        direct_dst_wg=False,
        precompact_wob_mode="off",
        unpack_evict_first=False,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def test_weight_gather_policy_typed_mapping_and_validation():
    default = WeightGatherPolicy.from_policy(None)
    assert default == WeightGatherPolicy()
    assert default.direct_dst_wg is False
    assert default.precompact_wob_mode == "off"
    assert default.unpack_evict_first is False
    assert WeightGatherPolicy.from_policy(default) is default

    nested = SimpleNamespace(
        prefill=_full_policy_namespace(
            weight_prepack=False,
            direct_dst_wg=True,
            precompact_wob_mode="l0",
            unpack_evict_first=True,
            vec_unpack_views3=False,
        )
    )
    resolved = WeightGatherPolicy.from_policy(nested)
    assert resolved.weight_prepack is False
    assert resolved.direct_dst_wg is True
    assert resolved.precompact_wob_mode == "l0"
    assert resolved.unpack_evict_first is True
    assert resolved.vec_unpack_views3 is False
    assert resolved.phased_wg_l1_19 is True

    # Missing fields must fail closed instead of silently defaulting.
    incomplete = SimpleNamespace(prefill=SimpleNamespace(weight_prepack=True))
    with pytest.raises(TypeError, match="missing required WeightGatherPolicy fields"):
        WeightGatherPolicy.from_policy(incomplete)

    assert _precompact_wob_config("off", 20) == (frozenset(), False)
    assert _precompact_wob_config("", 20) == (frozenset(), False)
    assert _precompact_wob_config("l0", 20) == (frozenset({0}), True)
    assert _precompact_wob_config("l0", 0) == (frozenset(), True)
    assert _precompact_wob_config("hiprio", 20) == (frozenset(), True)
    assert _precompact_wob_config("all", 3) == (frozenset({0, 1, 2}), False)
    with pytest.raises(ValueError, match="precompact_wob_mode"):
        _precompact_wob_config("bogus", 20)
    with pytest.raises(ValueError, match="precompact_wob_mode"):
        WeightGatherPolicy(precompact_wob_mode="bogus")


def test_runtime_capabilities_explicit_and_fail_closed():
    assert _resolve_runtime_capabilities(None) == WeightGatherCapabilities()
    full_rt = SimpleNamespace(
        all_gather_to_scratch=lambda *a, **kw: (),
        release_all_gather_scratch=lambda *a, **kw: None,
        supports_segmented_all_gather=lambda: True,
        all_gather_segments_to_scratch=lambda *a, **kw: (),
        all_gather_to_dst=lambda *a, **kw: None,
        all_gather_to_dst_targets=lambda *a, **kw: None,
    )
    assert _resolve_runtime_capabilities(full_rt) == WeightGatherCapabilities(
        asym_all_gather=True,
        scratch_views=True,
        segmented_all_gather=True,
        all_gather_to_dst=True,
        direct_dst_targets=True,
    )
    assert (
        _resolve_runtime_capabilities(full_rt, is_roce=True)
        == WeightGatherCapabilities()
    )

    # Probe failures must propagate rather than silently downgrading.
    def _boom():
        raise RuntimeError("driver probe failed")

    broken_rt = SimpleNamespace(
        supports_segmented_all_gather=_boom,
        all_gather_segments_to_scratch=lambda *a, **kw: (),
    )
    with pytest.raises(RuntimeError, match="driver probe failed"):
        _resolve_runtime_capabilities(broken_rt)

    # DS41AttentionWeightGatherer fails closed when requested policy modes are unsupported by runtime.
    from b12x.gemm.blockscaled import MXFP8LinearWeight
    from b12x.gemm.wo_projection import WOProjectionMXFP8Weights
    from b12x.quantization.mxfp8 import MXFP8Rows

    config_text = {
        "num_attention_heads": 2,
        "head_dim": 128,
        "q_lora_rank": 128,
        "o_groups": 2,
        "o_lora_rank": 128,
        "hidden_size": 256,
    }
    qb_w = MXFP8LinearWeight(
        weight=MXFP8Rows(
            values=torch.zeros((128, 128), dtype=torch.uint8).view(torch.float8_e4m3fn),
            scale_rows=None,
            scale_mma=torch.zeros((1, 1, 1, 32, 4, 4), dtype=torch.uint8)
            .view(torch.float8_e8m0fnu)
            .permute(3, 4, 1, 5, 2, 0),
        ),
        in_features=128,
        padded_in_features=128,
        out_features=128,
    )
    wo_a = MXFP8Rows(
        values=torch.zeros((1, 128, 128), dtype=torch.uint8)
        .view(torch.float8_e4m3fn)
        .permute(1, 2, 0),
        scale_rows=None,
        scale_mma=torch.zeros((1, 1, 1, 32, 4, 4), dtype=torch.uint8)
        .view(torch.float8_e8m0fnu)
        .permute(3, 4, 1, 5, 2, 0),
        values_tiled=None,
    )
    wo_b = MXFP8Rows(
        values=torch.zeros((256, 128), dtype=torch.uint8).view(torch.float8_e4m3fn),
        scale_rows=None,
        scale_mma=torch.zeros((1, 2, 1, 32, 4, 4), dtype=torch.uint8)
        .view(torch.float8_e8m0fnu)
        .permute(3, 4, 1, 5, 2, 0),
        values_tiled=None,
    )
    layer_weights = [
        {
            "q_b": qb_w,
            "output": WOProjectionMXFP8Weights(
                wo_a=wo_a,
                wo_b=wo_b,
                groups=1,
                group_width=128,
                rank=128,
                hidden=256,
                sfb_k_replicated=False,
            ),
        }
    ]
    non_dma_rt = SimpleNamespace(
        world_size=2,
        rank=0,
        pipe_bytes=16 << 20,
        all_gather=lambda *a, **kw: None,
    )
    for bad_policy, pattern in (
        (WeightGatherPolicy(direct_dst_wg=True), "direct_dst_wg=True"),
        (
            WeightGatherPolicy(
                asym_wg_dma=True,
                wg_scratch_views=False,
                wg_segmented_dma=False,
                wg_decouple_wob=False,
            ),
            "asym_wg_dma=True",
        ),
        (
            WeightGatherPolicy(
                asym_wg_dma=False,
                wg_scratch_views=True,
                wg_segmented_dma=False,
                wg_decouple_wob=False,
            ),
            "wg_scratch_views=True",
        ),
        (
            WeightGatherPolicy(
                asym_wg_dma=False,
                wg_scratch_views=False,
                wg_segmented_dma=False,
                wg_decouple_wob=True,
            ),
            "wg_decouple_wob=True",
        ),
    ):
        with pytest.raises(RuntimeError, match=pattern):
            DS41AttentionWeightGatherer(
                layer_weights,
                config_text,
                world_size=2,
                runtime=non_dma_rt,
                coordinator=None,
                session=None,
                name="test",
                device=torch.device("cpu"),
                policy=bad_policy,
            )


def test_weight_gather_register_parallel_enforces_default_reserve_sms(monkeypatch):
    monkeypatch.setattr(weight_gather, "_roce_reserve_sms", lambda rt: rt.pipe_blocks)
    gatherer = DS41AttentionWeightGatherer.__new__(DS41AttentionWeightGatherer)
    gatherer.device = torch.device("cpu")
    gatherer.stream_handle = 0
    gatherer.is_roce = False
    gatherer.runtime = SimpleNamespace(pipe_blocks=6)
    gatherer._gathers = [
        SimpleNamespace(single=False, plan=SimpleNamespace(name="wg_plan"))
    ]

    arena = ScratchArena("cpu")
    undersized = SimpleNamespace(name="moe_plan_0")
    arena.register_cooperative_plan(undersized, reserve_sms=0)
    with pytest.raises(ValueError, match="requires at least 2 reserved SMs"):
        gatherer.register_parallel(arena, (undersized,))

    sized = SimpleNamespace(name="moe_plan_2")
    arena.register_cooperative_plan(sized, reserve_sms=2)
    gatherer.register_parallel(arena, (sized,))
    assert arena.reserve_sms_floor == 2

    # RoCE defaults to _roce_reserve_sms(runtime).
    gatherer.is_roce = True
    roce_arena = ScratchArena("cpu")
    roce_small = SimpleNamespace(name="moe_plan_4")
    roce_arena.register_cooperative_plan(roce_small, reserve_sms=4)
    with pytest.raises(ValueError, match="requires at least 6 reserved SMs"):
        gatherer.register_parallel(roce_arena, (roce_small,))
    roce_ok = SimpleNamespace(name="moe_plan_6")
    roce_arena.register_cooperative_plan(roce_ok, reserve_sms=6)
    gatherer.register_parallel(roce_arena, (roce_ok,))
    assert roce_arena.reserve_sms_floor == 6

    # Invalid reserve_sms fails unconditionally.
    for bad in (-1, True, "2"):
        with pytest.raises(ValueError, match="non-negative integer"):
            gatherer.register_parallel(arena, (sized,), reserve_sms=bad)


def test_deferred_wob_unpack_state_machine_and_fail_closed(monkeypatch):
    captured: list[tuple] = []

    def _fake_unpack(*args):
        captured.append(args)

    monkeypatch.setattr(
        weight_gather, "_weight_dma_unpack_wob_views_on_aux", _fake_unpack
    )

    gatherer = DS41AttentionWeightGatherer.__new__(DS41AttentionWeightGatherer)
    gatherer.use_aux_stream = False
    gatherer.stream_handle = 0
    gatherer.policy = WeightGatherPolicy()
    gatherer.geom = SimpleNamespace(
        world=3,
        hidden_size=4,
        local_o_cols=4,
        full_o_cols=4,
        o_groups=1,
        local_groups=1,
        o_lora_rank=4,
        group_width=4,
        wo_a_m_tiles=1,
        wo_a_k_tiles=1,
        wo_b_m_tiles=1,
        local_wo_b_k_tiles=1,
        full_wo_b_k_tiles=1,
        sfb_k_replicated=False,
    )

    # No-op when deferred_unpack_args is None.
    plain = PendingDS41WobGather(
        layer_index=0, wob_vals_bufs=(), wob_sc_bufs=(), done_ev=None
    )
    assert gatherer.start_wo_b_unpack(plain, []) is plain
    assert captured == []

    # Deferred unpack path invokes the custom op and returns a dataclasses.replace copy clearing deferred args.
    wob_pre = torch.zeros((4,), dtype=torch.uint8)
    wob_vals_out = torch.zeros((4, 4), dtype=torch.float8_e4m3fn)
    wob_sc_out = torch.zeros((1, 1, 1, 32, 4, 4), dtype=torch.uint8)
    woa_vals_out = torch.zeros((1, 4, 4), dtype=torch.float8_e4m3fn)
    woa_sc_out = torch.zeros((1, 1, 1, 32, 4, 4), dtype=torch.uint8)
    tok = torch.zeros((1,), dtype=torch.int32)
    dep = torch.zeros((1,), dtype=torch.float32)
    pending = PendingDS41WobGather(
        layer_index=2,
        wob_vals_bufs=(),
        wob_sc_bufs=(),
        done_ev=None,
        wob_vals_out=wob_vals_out,
        wob_sc_out=wob_sc_out,
        woa_vals_out=woa_vals_out,
        woa_sc_out=woa_sc_out,
        wob_packed=True,
        wob_asym=True,
        deferred_unpack_args=(wob_pre, 7, True, tok),
    )

    updated = gatherer.start_wo_b_unpack(pending, [dep])
    assert updated is not pending
    assert updated.deferred_unpack_args is None
    assert updated.layer_index == 2
    assert updated.wob_vals_out is wob_vals_out
    assert pending.deferred_unpack_args is not None
    assert len(captured) == 1
    assert captured[0][5] == 7
    assert captured[0][-1] is True

    # wait_wob, finish_wo, and finish_wo_only all auto-trigger start_wo_b_unpack for deferred PendingDS41WobGather.
    captured.clear()
    gatherer.wait_wob(pending, [dep])
    assert len(captured) == 1

    captured.clear()
    pending_woa = PendingDS41WoaGather(
        layer_index=2,
        woa_vals_bufs=(),
        woa_sc_bufs=(),
        done_ev=None,
        woa_vals_out=woa_vals_out,
        woa_sc_out=woa_sc_out,
    )
    gatherer.finish_wo(pending_woa, pending, [dep])
    assert len(captured) == 1

    captured.clear()
    gatherer.finish_wo_only(pending, [dep])
    assert len(captured) == 1

    # Direct op fails closed when _pending_dma_views is None (no silent fallback to _exec_gather_to_scratch).
    op = _WeightGatherOp(SimpleNamespace(runtime=None, plan=None), (4, 4), (12, 4))
    assert op._pending_dma_views is None
    with pytest.raises(RuntimeError, match="requires pending DMA scratch views"):
        _weight_dma_unpack_wob_views_on_aux(
            wob_pre,
            wob_vals_out,
            wob_sc_out,
            tok,
            [dep],
            op.handle,
            3,
            4,
            4,
            4,
            1,
            1,
            1,
            0,
            -1,
            -1,
            False,
        )

    # Enqueueing dma_only while prior scratch views are still pending fails closed.
    op._pending_dma_views = (torch.zeros((4,), dtype=torch.uint8),)
    with pytest.raises(RuntimeError, match="still pending"):
        _run_on_aux_scratch_views_dma_only(op, wob_pre, None, 0, -1)


def test_vec_unpack_views3_is_per_op_not_process_global():
    assert not hasattr(weight_gather, "_VEC_UNPACK_VIEWS3")
    assert not hasattr(weight_gather, "vec_unpack_views3_enabled")
    assert not hasattr(weight_gather, "_exec_gather_with_compact")

    dummy_gather = SimpleNamespace(runtime=None, plan=None)
    op_vec = _WeightGatherOp(dummy_gather, (4, 4), (12, 4), vec_unpack_views3=True)
    op_narrow = _WeightGatherOp(
        dummy_gather, (4, 4), (12, 4), vec_unpack_views3=False, hiprio_compact=True
    )
    assert op_vec.vec_unpack_views3 is True
    assert op_narrow.vec_unpack_views3 is False
    assert not hasattr(op_vec, "compact_buf")
    assert op_vec._compact_in_ev is None
    assert op_vec._compact_done_ev is None
    assert isinstance(op_narrow._compact_in_ev, StreamEventSlot)
    assert isinstance(op_narrow._compact_done_ev, StreamEventSlot)


def _make_synthetic_ds41_shards(
    *,
    world: int = 3,
    num_heads: int = 5,
    head_dim: int = 128,
    q_lora_rank: int = 128,
    o_groups: int = 5,
    o_lora_rank: int = 128,
    hidden_size: int = 256,
    device: torch.device | str = "cpu",
    seed: int = 17,
):
    """Build synthetic rank-sharded DS41 attention MXFP8 weights and their unsharded ground truth."""
    from b12x.gemm.blockscaled import MXFP8LinearWeight
    from b12x.gemm.wo_projection import WOProjectionMXFP8Weights
    from b12x.quantization.mxfp8 import MXFP8Rows

    dev = torch.device(device)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    config_text = {
        "num_attention_heads": num_heads,
        "head_dim": head_dim,
        "q_lora_rank": q_lora_rank,
        "o_groups": o_groups,
        "o_lora_rank": o_lora_rank,
        "hidden_size": hidden_size,
    }
    full_q_rows = num_heads * head_dim
    group_width = full_q_rows // o_groups
    full_o_cols = o_groups * o_lora_rank
    full_q_m_tiles = full_q_rows // 128
    q_k_tiles = q_lora_rank // 128
    wo_a_m_tiles = o_lora_rank // 128
    wo_a_k_tiles = group_width // 128
    wo_b_m_tiles = hidden_size // 128
    full_wo_b_k_tiles = full_o_cols // 128

    local_q_m_tiles = (full_q_m_tiles + world - 1) // world
    local_q_rows = local_q_m_tiles * 128
    local_groups = (o_groups + world - 1) // world
    local_o_cols = local_groups * o_lora_rank
    local_wo_b_k_tiles = local_o_cols // 128

    def _rand_u8(shape):
        return torch.randint(1, 250, shape, dtype=torch.uint8, generator=gen).to(dev)

    ref_qb_vals = _rand_u8((full_q_rows, q_lora_rank))
    ref_qb_sc = _rand_u8((1, full_q_m_tiles, q_k_tiles, 32, 4, 4))
    ref_woa_vals = _rand_u8((o_groups, o_lora_rank, group_width))
    ref_woa_sc = _rand_u8((o_groups, wo_a_m_tiles, wo_a_k_tiles, 32, 4, 4))
    ref_wob_vals = _rand_u8((hidden_size, full_o_cols))
    ref_wob_sc = _rand_u8((1, wo_b_m_tiles, full_wo_b_k_tiles, 32, 4, 4))

    shards: list[dict[str, object]] = []
    for r in range(world):
        # Poison unused tail padding on the last rank so any padding leakage fails assertions.
        qb_v = torch.full(
            (local_q_rows, q_lora_rank), 0xCC, dtype=torch.uint8, device=dev
        )
        r0 = r * local_q_rows
        r1 = min(r0 + local_q_rows, full_q_rows)
        if r1 > r0:
            qb_v[: r1 - r0].copy_(ref_qb_vals[r0:r1])

        qb_s = torch.full(
            (1, local_q_m_tiles, q_k_tiles, 32, 4, 4),
            0xCD,
            dtype=torch.uint8,
            device=dev,
        )
        t0 = r * local_q_m_tiles
        t1 = min(t0 + local_q_m_tiles, full_q_m_tiles)
        if t1 > t0:
            qb_s[0, : t1 - t0].copy_(ref_qb_sc[0, t0:t1])

        woa_v = torch.full(
            (local_groups, o_lora_rank, group_width),
            0xCE,
            dtype=torch.uint8,
            device=dev,
        )
        woa_s = torch.full(
            (local_groups, wo_a_m_tiles, wo_a_k_tiles, 32, 4, 4),
            0xCF,
            dtype=torch.uint8,
            device=dev,
        )
        g0 = r * local_groups
        g1 = min(g0 + local_groups, o_groups)
        if g1 > g0:
            woa_v[: g1 - g0].copy_(ref_woa_vals[g0:g1])
            woa_s[: g1 - g0].copy_(ref_woa_sc[g0:g1])

        wob_v = torch.full(
            (hidden_size, local_o_cols), 0xD0, dtype=torch.uint8, device=dev
        )
        c0 = r * local_o_cols
        c1 = min(c0 + local_o_cols, full_o_cols)
        if c1 > c0:
            wob_v[:, : c1 - c0].copy_(ref_wob_vals[:, c0:c1])

        wob_s = torch.full(
            (1, wo_b_m_tiles, local_wo_b_k_tiles, 32, 4, 4),
            0xD1,
            dtype=torch.uint8,
            device=dev,
        )
        k0 = r * local_wo_b_k_tiles
        k1 = min(k0 + local_wo_b_k_tiles, full_wo_b_k_tiles)
        if k1 > k0:
            wob_s[0, :, : k1 - k0].copy_(ref_wob_sc[0, :, k0:k1])

        qb_w = MXFP8LinearWeight(
            weight=MXFP8Rows(
                values=qb_v.view(torch.float8_e4m3fn),
                scale_rows=None,
                scale_mma=qb_s.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0),
            ),
            in_features=q_lora_rank,
            padded_in_features=q_lora_rank,
            out_features=local_q_rows,
        )
        woa_vals_view = (
            woa_v[0].view(torch.float8_e4m3fn)
            if local_groups == 1
            else woa_v.view(torch.float8_e4m3fn).permute(1, 2, 0)
        )
        wo_a = MXFP8Rows(
            values=woa_vals_view,
            scale_rows=None,
            scale_mma=woa_s.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0),
            values_tiled=None,
        )
        wo_b = MXFP8Rows(
            values=wob_v.view(torch.float8_e4m3fn),
            scale_rows=None,
            scale_mma=wob_s.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0),
            values_tiled=None,
        )
        shards.append(
            {
                "q_b": qb_w,
                "output": WOProjectionMXFP8Weights(
                    wo_a=wo_a,
                    wo_b=wo_b,
                    groups=local_groups,
                    group_width=group_width,
                    rank=o_lora_rank,
                    hidden=hidden_size,
                    sfb_k_replicated=False,
                ),
            }
        )

    ref = {
        "qb_vals": ref_qb_vals,
        "qb_sc": ref_qb_sc.permute(3, 4, 1, 5, 2, 0),
        "woa_vals": ref_woa_vals.permute(1, 2, 0),
        "woa_sc": ref_woa_sc.permute(3, 4, 1, 5, 2, 0),
        "wob_vals": ref_wob_vals,
        "wob_sc": ref_wob_sc.permute(3, 4, 1, 5, 2, 0),
    }
    return shards, config_text, ref


def _assert_gathered_matches_ref(gathered, ref):
    assert torch.equal(gathered.q_b.weight.values.view(torch.uint8), ref["qb_vals"])
    assert torch.equal(gathered.q_b.weight.scale_mma.view(torch.uint8), ref["qb_sc"])
    assert torch.equal(gathered.output.wo_a.values.view(torch.uint8), ref["woa_vals"])
    assert torch.equal(gathered.output.wo_a.scale_mma.view(torch.uint8), ref["woa_sc"])
    assert torch.equal(gathered.output.wo_b.values.view(torch.uint8), ref["wob_vals"])
    assert torch.equal(gathered.output.wo_b.scale_mma.view(torch.uint8), ref["wob_sc"])


def test_reconstruct_ds41_attention_helpers_cpu_parity():
    shards, cfg, ref = _make_synthetic_ds41_shards(world=3)

    # 1. Pure shard gather reconstruction (single-chunk and forced multi-chunk).
    w_single, counts_single = reconstruct_ds41_attention_from_rank_shards(shards, cfg)
    _assert_gathered_matches_ref(w_single, ref)
    assert all(c == 1 for c in counts_single.values())

    w_chunked, counts_chunked = reconstruct_ds41_attention_from_rank_shards(
        shards, cfg, max_shard_bytes=16384
    )
    _assert_gathered_matches_ref(w_chunked, ref)
    assert any(c > 1 for c in counts_chunked.values())

    # 2. Asymmetric packed reconstruction (both split_woa=True and split_woa=False).
    for split_woa in (True, False):
        w_asym, sb_map = reconstruct_ds41_attention_asymmetric_packed(
            shards, cfg, split_woa=split_woa, poison_byte=0xA5
        )
        _assert_gathered_matches_ref(w_asym, ref)
        assert sb_map["qb"][-1] < sb_map["qb"][0]
        assert sb_map["wob"][-1] < sb_map["wob"][0]

    # 3. Scratch-views reconstruction (asym=True and asym=False).
    for asym in (True, False):
        w_views = reconstruct_ds41_attention_scratch_views(
            shards, cfg, asym=asym, poison_byte=0x5A
        )
        _assert_gathered_matches_ref(w_views, ref)


def _make_stub_dma_runtime(*, world: int = 3, rank: int = 2):
    return SimpleNamespace(
        world_size=world,
        rank=rank,
        pipe_bytes=16 << 20,
        all_gather=lambda *a, **kw: None,
        all_gather_to_dst=lambda *a, **kw: None,
        all_gather_to_scratch=lambda *a, **kw: (),
        release_all_gather_scratch=lambda *a, **kw: None,
        supports_segmented_all_gather=lambda: True,
        all_gather_segments_to_scratch=lambda *a, **kw: (),
    )


class _CpuStubGatherShards:
    def __init__(self, source, output, *, runtime, coordinator, session, name):
        del source, output, coordinator, session, name
        self.runtime = runtime
        self.single = False
        self.pcie = True
        self.dma = True
        self.plan = SimpleNamespace(
            memory_requirements=lambda: SimpleNamespace(scratch_nbytes=0)
        )

    def functional(self, *, session):
        del session
        return self


def test_bound_layer_weight_gather_copies_policy_and_runs_inherited_paths(monkeypatch):
    monkeypatch.setattr(weight_gather, "PreparedGatherShards", _CpuStubGatherShards)
    shards_l0, cfg, _ = _make_synthetic_ds41_shards(world=3, seed=11)
    shards_l1, _, _ = _make_synthetic_ds41_shards(world=3, seed=22)
    policy = WeightGatherPolicy(vec_unpack_views3=False)
    gatherer = DS41AttentionWeightGatherer(
        [shards_l0[2], shards_l1[2]],
        cfg,
        world_size=3,
        runtime=_make_stub_dma_runtime(world=3, rank=2),
        coordinator=None,
        session=None,
        name="bound_test",
        device=torch.device("cpu"),
        policy=policy,
    )
    bound = gatherer.bind_layer(0, 1)
    assert bound.policy is gatherer.policy
    assert bound.policy.vec_unpack_views3 is False

    # Enable decoupled aux flags on the bound facade to reach the start_wo decouple_wob vec_unpack_views3 site.
    bound.use_aux_stream = True
    bound.stream_handle = 1234
    bound._unpack_stream_handle = 2
    bound._wob_double_buf_static = True

    unpack_woa_calls: list[tuple] = []
    unpack_qb_calls: list[tuple] = []
    unpack_wob_calls: list[tuple] = []
    monkeypatch.setattr(
        weight_gather, "_weight_dma_gather_slice", lambda *a, **kw: None
    )
    monkeypatch.setattr(
        weight_gather, "_weight_dma_gather_unpack_wob_views", lambda *a, **kw: None
    )
    monkeypatch.setattr(
        weight_gather, "_weight_dma_unpack_wo_a", lambda *a: unpack_woa_calls.append(a)
    )
    monkeypatch.setattr(
        weight_gather, "_weight_dma_unpack_qb", lambda *a: unpack_qb_calls.append(a)
    )
    monkeypatch.setattr(
        weight_gather, "_weight_dma_unpack_wob", lambda *a: unpack_wob_calls.append(a)
    )
    monkeypatch.setattr(weight_gather, "_weight_event_wait", lambda *a, **kw: None)

    tok = torch.zeros((1,), dtype=torch.int32)
    dep = torch.zeros((1,), dtype=torch.float32)

    # 1. start_wo (decoupled wo_a path on bound facade)
    pending_wo = bound.start_wo(BOUND_CUR_LAYER, [dep], channel_token=tok)
    assert len(unpack_woa_calls) == 1
    assert unpack_woa_calls[-1][-1] is False
    assert pending_wo.layer_index == BOUND_CUR_LAYER

    # 2. unpack_waited_wo_a
    raw_woa = torch.zeros((3, 16), dtype=torch.bfloat16)
    p_woa = PendingDS41WoaGather(
        layer_index=BOUND_CUR_LAYER,
        woa_vals_bufs=(raw_woa,),
        woa_sc_bufs=(),
        done_ev=bound._cur.ev_woa_done,
        woa_packed=True,
    )
    bound.unpack_waited_wo_a(p_woa)
    assert len(unpack_woa_calls) == 2
    assert unpack_woa_calls[-1][-1] is False

    # 3. finish_wo (packed raw wo_a -> routes through _weight_dma_unpack_wo_a with stream=0, done=-1)
    p_wob_done = PendingDS41WobGather(
        layer_index=BOUND_CUR_LAYER,
        wob_vals_bufs=(),
        wob_sc_bufs=(),
        done_ev=bound._cur.ev_wob_done,
        wob_vals_out=torch.zeros(
            (bound.geom.hidden_size, bound.geom.full_o_cols), dtype=torch.float8_e4m3fn
        ),
        wob_sc_out=torch.zeros(
            (1, bound.geom.wo_b_m_tiles, bound.geom.full_wo_b_k_tiles, 32, 4, 4),
            dtype=torch.uint8,
        ),
    )
    bound.finish_wo(p_woa, p_wob_done, [dep])
    assert len(unpack_woa_calls) == 3
    assert unpack_woa_calls[-1][17] == 0
    assert unpack_woa_calls[-1][18] == -1
    assert unpack_woa_calls[-1][-1] is False

    # 4. assemble_wo_a_from_pending
    bound.assemble_wo_a_from_pending(p_woa)
    assert len(unpack_woa_calls) == 4
    assert unpack_woa_calls[-1][17] == 0
    assert unpack_woa_calls[-1][-1] is False

    # 5. finish_all (packed qb/wo_a/wo_b all route through _weight_dma_unpack_* with stream=0, done=-1)
    p_all = PendingDS41AllGather(
        layer_index=BOUND_CUR_LAYER,
        qb_vals_bufs=(raw_woa,),
        qb_sc_bufs=(),
        woa_vals_bufs=(raw_woa,),
        woa_sc_bufs=(),
        wob_vals_bufs=(raw_woa,),
        wob_sc_bufs=(),
        done_ev=bound._cur.ev_all_done,
        qb_packed=True,
        woa_packed=True,
        wob_packed=True,
    )
    bound.finish_all(p_all, [dep])
    assert len(unpack_qb_calls) == 1
    assert unpack_qb_calls[-1][10] == 0
    assert unpack_qb_calls[-1][11] == -1
    assert len(unpack_woa_calls) == 5
    assert unpack_woa_calls[-1][17] == 0
    assert unpack_woa_calls[-1][-1] is False
    assert len(unpack_wob_calls) == 1
    assert unpack_wob_calls[-1][12] == 0
    assert unpack_wob_calls[-1][13] == -1

    # 6. start_wob + unpack_layer on BOUND_NEXT_LAYER
    p_qb_woa = PendingDS41QbWoaGather(
        layer_index=BOUND_NEXT_LAYER,
        qb_vals_bufs=(),
        qb_sc_bufs=(),
        woa_vals_bufs=(raw_woa,),
        woa_sc_bufs=(),
        done_ev=bound._nxt.ev_qb_woa_done,
        qb_packed=True,
        woa_packed=True,
        qb_vals_out=torch.zeros(
            (bound.geom.full_q_rows, bound.geom.q_lora_rank), dtype=torch.float8_e4m3fn
        ),
        qb_sc_out=torch.zeros(
            (1, bound.geom.full_q_m_tiles, bound.geom.q_k_tiles, 32, 4, 4),
            dtype=torch.uint8,
        ),
    )
    bound.start_wob(BOUND_NEXT_LAYER, [dep], channel_token=tok, pending_qb_woa=p_qb_woa)
    assert len(unpack_woa_calls) == 6
    assert unpack_woa_calls[-1][-1] is False

    p_wob_no_out = PendingDS41WobGather(
        layer_index=BOUND_NEXT_LAYER,
        wob_vals_bufs=(),
        wob_sc_bufs=(),
        done_ev=bound._nxt.ev_wob_done,
        woa_vals_bufs=(raw_woa,),
        woa_sc_bufs=(),
        wob_vals_out=p_wob_done.wob_vals_out,
        wob_sc_out=p_wob_done.wob_sc_out,
        woa_packed=True,
    )
    bound.unpack_layer(p_qb_woa, p_wob_no_out)
    assert len(unpack_woa_calls) == 7
    assert unpack_woa_calls[-1][17] == 0
    assert unpack_woa_calls[-1][-1] is False

    # Preparation-time methods fail closed on _BoundLayerWeightGather with a clear TypeError.
    with pytest.raises(TypeError, match="parent DS41AttentionWeightGatherer"):
        bound.functional(session=None)
    with pytest.raises(TypeError, match="parent DS41AttentionWeightGatherer"):
        bound.register_parallel(None)
    with pytest.raises(TypeError, match="parent DS41AttentionWeightGatherer"):
        bound.bind_layer(0)


def test_segmented_dma_views_last_sc_offset_rank0_and_last_rank_cpu():
    """Verify segmented-DMA last_sc_offset_bytes contract on both peer rank 0 and last rank W-1."""
    shards, cfg, ref = _make_synthetic_ds41_shards(
        world=3, num_heads=5, o_groups=5, seed=53
    )
    g = DS41AttentionWeightGatherer._build_geometry(shards[0], cfg, 3)
    rank_views = [_extract_ds41_shard_views(attn, g) for attn in shards]

    qb_uncompacted = [_prepack_pair_u8(rv[0], rv[1]) for rv in rank_views]
    woa_uncompacted = [_prepack_pair_u8(rv[2], rv[3]) for rv in rank_views]

    last_qb_v = (g.full_q_rows - 2 * g.local_q_rows) * g.q_lora_rank
    full_qb_v = g.local_q_rows * g.q_lora_rank
    last_qb_s = (g.full_q_m_tiles - 2 * g.local_q_m_tiles) * g.q_k_tiles * 512
    qb_spec = ("pair_prefix", last_qb_v, full_qb_v, last_qb_s)

    last_woa_v = (g.o_groups - 2 * g.local_groups) * g.o_lora_rank * g.group_width
    full_woa_v = g.local_groups * g.o_lora_rank * g.group_width
    last_woa_s = (
        (g.o_groups - 2 * g.local_groups) * g.wo_a_m_tiles * g.wo_a_k_tiles * 512
    )
    woa_spec = ("pair_prefix", last_woa_v, full_woa_v, last_woa_s)

    def _poisoned_compacted(
        uncompacted_u8: torch.Tensor, spec: tuple[str, int, int, int]
    ) -> torch.Tensor:
        _, lv, fv, ls = spec
        buf = torch.full_like(uncompacted_u8, 0xA5)
        buf[:lv].copy_(uncompacted_u8[:lv])
        buf[lv : lv + ls].copy_(uncompacted_u8[fv : fv + ls])
        return buf.view(torch.bfloat16)

    qb_compacted_last = _poisoned_compacted(qb_uncompacted[2], qb_spec)
    woa_compacted_last = _poisoned_compacted(woa_uncompacted[2], woa_spec)

    for rank in (0, 2):
        releases = []
        seg_calls = []

        class _StubSegRuntime:
            def __init__(
                self, r: int, peer_views: tuple[torch.Tensor, ...], expected_spec
            ):
                self.rank = r
                self.world_size = 3
                self._peer_views = peer_views
                self._expected_spec = expected_spec

            def all_gather_to_scratch(
                self, src_bf16, *, plan, shard_bytes_per_rank=None
            ):
                assert self.rank == 0
                assert src_bf16.data_ptr() == self._peer_views[0].data_ptr()
                return self._peer_views

            def all_gather_segments_to_scratch(
                self,
                segments,
                *,
                shard_shape,
                dtype,
                plan,
                shard_bytes_per_rank=None,
                local_view=None,
            ):
                assert self.rank == 2
                _, lv, fv, ls = self._expected_spec
                assert len(segments) == 2
                assert segments[0].numel() == lv and segments[1].numel() == ls
                assert local_view is not None
                seg_calls.append((lv, fv, ls))
                # Matches b12x pcie_dma.py: views[rank] is uncompacted local_view=src_bf16.
                return (self._peer_views[0], self._peer_views[1], local_view)

            def release_all_gather_scratch(self, *, plan):
                releases.append(plan)

        # 1. q_b segmented DMA views3
        qb_peer_views = (
            qb_uncompacted[0].view(torch.bfloat16),
            qb_uncompacted[1].view(torch.bfloat16),
            qb_compacted_last,
        )
        qb_rt = _StubSegRuntime(rank, qb_peer_views, qb_spec)
        qb_src = qb_uncompacted[rank].view(torch.bfloat16)
        qb_op = _WeightGatherOp(
            SimpleNamespace(
                runtime=qb_rt, plan="qb_plan", single=False, dma=True, pcie=True
            ),
            tuple(qb_src.shape),
            (3, *qb_src.shape),
            compact_spec=qb_spec if rank == 2 else None,
            use_segmented_dma=True,
        )
        qb_v_out = torch.empty(
            (g.full_q_rows, g.q_lora_rank), dtype=torch.float8_e4m3fn
        )
        qb_s_out = torch.empty(
            (1, g.full_q_m_tiles, g.q_k_tiles, 32, 4, 4), dtype=torch.uint8
        )
        tok = torch.zeros((1,), dtype=torch.int32)
        _weight_dma_gather_unpack_qb_views(
            qb_src,
            None,
            qb_v_out,
            qb_s_out,
            tok,
            [],
            qb_op.handle,
            3,
            g.full_q_rows,
            g.local_q_rows,
            g.q_lora_rank,
            g.full_q_m_tiles,
            g.local_q_m_tiles,
            g.q_k_tiles,
            0,
            -1,
            -1,
            True,
        )
        assert torch.equal(qb_v_out.view(torch.uint8), ref["qb_vals"])
        assert torch.equal(qb_s_out.permute(3, 4, 1, 5, 2, 0), ref["qb_sc"])

        # 2. wo_a segmented DMA views3
        woa_peer_views = (
            woa_uncompacted[0].view(torch.bfloat16),
            woa_uncompacted[1].view(torch.bfloat16),
            woa_compacted_last,
        )
        woa_rt = _StubSegRuntime(rank, woa_peer_views, woa_spec)
        woa_src = woa_uncompacted[rank].view(torch.bfloat16)
        woa_op = _WeightGatherOp(
            SimpleNamespace(
                runtime=woa_rt, plan="woa_plan", single=False, dma=True, pcie=True
            ),
            tuple(woa_src.shape),
            (3, *woa_src.shape),
            compact_spec=woa_spec if rank == 2 else None,
            use_segmented_dma=True,
        )
        woa_v_out = torch.empty(
            (g.o_groups, g.o_lora_rank, g.group_width), dtype=torch.float8_e4m3fn
        )
        woa_s_out = torch.empty(
            (g.o_groups, g.wo_a_m_tiles, g.wo_a_k_tiles, 32, 4, 4), dtype=torch.uint8
        )
        _weight_dma_gather_unpack_woa_views(
            woa_src,
            None,
            woa_v_out,
            woa_s_out,
            tok,
            [],
            woa_op.handle,
            3,
            g.o_groups,
            g.local_groups,
            g.o_lora_rank,
            g.group_width,
            g.wo_a_m_tiles,
            g.wo_a_k_tiles,
            0,
            -1,
            -1,
            True,
        )
        assert torch.equal(
            woa_v_out.permute(1, 2, 0).view(torch.uint8), ref["woa_vals"]
        )
        assert torch.equal(woa_s_out.permute(3, 4, 1, 5, 2, 0), ref["woa_sc"])
        assert releases == ["qb_plan", "woa_plan"]
        assert len(seg_calls) == (2 if rank == 2 else 0)


def test_exec_gather_fails_closed_when_compact_buf_missing():
    src = torch.zeros((16,), dtype=torch.bfloat16)
    dst = torch.zeros((48,), dtype=torch.bfloat16)
    op = _WeightGatherOp(
        SimpleNamespace(runtime=None, plan=None, single=True),
        (16,),
        (48,),
        compact_spec=("pair_prefix", 8, 16, 4),
        use_segmented_dma=False,
    )
    with pytest.raises(RuntimeError, match="requires compact_buf"):
        _exec_gather(op, src, dst, compact_buf=None)


def test_is_gatherable_ds41_attention_and_full_template_cpu():
    shards, cfg, _ = _make_synthetic_ds41_shards(
        world=3, num_heads=5, o_groups=5, seed=61
    )
    assert is_gatherable_ds41_attention([]) is False
    assert is_gatherable_ds41_attention(["not-a-dict"]) is False
    assert is_gatherable_ds41_attention([{"q_b": None, "output": None}]) is False
    assert is_gatherable_ds41_attention([shards[0]]) is True
    assert is_gatherable_ds41_attention([SimpleNamespace(attention=shards[0])]) is True

    # Default allocation (examples=None) and shared examples reuse.
    tpl = full_ds41_attention_template(shards[0], cfg, device=torch.device("cpu"))
    assert tuple(tpl["q_b_full"].weight.values.shape) == (5 * 128, 128)
    assert torch.all(tpl["q_b_full"].weight.scale_mma.view(torch.uint8) == 127)
    out_full = tpl["output_full"]
    assert out_full.groups == 5
    assert out_full.group_width == 128
    assert out_full.rank == 128
    assert out_full.hidden == 256
    assert out_full.sfb_k_replicated is False
    assert tuple(out_full.wo_a.values.shape) == (128, 128, 5)
    assert tuple(out_full.wo_b.values.shape) == (256, 5 * 128)
    assert torch.all(out_full.wo_a.scale_mma.view(torch.uint8) == 127)
    assert torch.all(out_full.wo_b.scale_mma.view(torch.uint8) == 127)

    examples: dict[str, torch.Tensor] = {}
    tpl_a = full_ds41_attention_template(
        shards[0], cfg, device=torch.device("cpu"), examples=examples
    )
    examples_after_a = len(examples)
    assert examples_after_a >= 6
    tpl_b = full_ds41_attention_template(
        shards[0], cfg, device=torch.device("cpu"), examples=examples
    )
    assert len(examples) == examples_after_a
    assert (
        tpl_a["q_b_full"].weight.values.data_ptr()
        == tpl_b["q_b_full"].weight.values.data_ptr()
    )
    assert (
        tpl_a["output_full"].wo_b.values.data_ptr()
        == tpl_b["output_full"].wo_b.values.data_ptr()
    )


def test_start_wob_static_wob_woa_w2_zero_orders_and_unpacks_on_main(monkeypatch):
    monkeypatch.setattr(weight_gather, "PreparedGatherShards", _CpuStubGatherShards)
    # o_groups=2 at world=2 => local_groups=1 => woa_w2_groups == 0.
    shards, cfg, _ = _make_synthetic_ds41_shards(
        world=2, num_heads=2, o_groups=2, seed=31
    )
    static_wob = shards[0]["output"].wo_b
    gatherer = DS41AttentionWeightGatherer(
        [shards[0]],
        cfg,
        world_size=2,
        runtime=_make_stub_dma_runtime(world=2, rank=0),
        coordinator=None,
        session=None,
        name="static_wob_w2_zero",
        device=torch.device("cpu"),
        replicated_wob={0: static_wob},
    )
    assert gatherer.woa_w2_groups == 0
    gatherer.use_aux_stream = True
    gatherer.stream_handle = 4321

    events: list[tuple] = []
    monkeypatch.setattr(
        weight_gather,
        "_weight_order_after",
        lambda targets, deps: events.append(("order_after", len(targets), list(deps))),
    )
    monkeypatch.setattr(
        weight_gather,
        "_weight_dma_unpack_wo_a",
        lambda *a: events.append(("unpack_wo_a", a[17], a[18], a[20])),
    )
    monkeypatch.setattr(
        weight_gather,
        "_weight_event_wait",
        lambda *a, **kw: events.append(("event_wait", a)),
    )

    tok = torch.zeros((1,), dtype=torch.int32)
    dep = torch.zeros((1,), dtype=torch.float32)
    raw_woa = torch.zeros((2, 16), dtype=torch.bfloat16)
    p_qb_woa = PendingDS41QbWoaGather(
        layer_index=0,
        qb_vals_bufs=(),
        qb_sc_bufs=(),
        woa_vals_bufs=(raw_woa,),
        woa_sc_bufs=(),
        done_ev=gatherer._ev_qb_woa_done[0],
        woa_packed=True,
    )
    pending = gatherer.start_wob(0, [dep], channel_token=tok, pending_qb_woa=p_qb_woa)
    assert pending.woa_waited is True
    assert pending.extra_raw_bufs == ()
    assert events == [
        ("order_after", 2, [dep]),
        ("unpack_wo_a", 0, -1, -1),
    ]

    # wait_wob must not issue _weight_event_wait on an unrecorded done_ev; it only orders after deps.
    events.clear()
    dep2 = torch.ones((1,), dtype=torch.float32)
    bufs = gatherer.wait_wob(pending, [dep2])
    assert len(bufs) == 2
    assert events == [("order_after", 2, [dep2])]

    # When static_wob is set and woa_w2_groups > 0, pack_bufs/extra_raw route into woa_pack_bufs
    # so raw_woa_buffers keeps them alive for finish_wo_a_only/finish_wo_only as well as wait_wob.
    shards3, cfg3, _ = _make_synthetic_ds41_shards(
        world=3, num_heads=5, o_groups=5, seed=37
    )
    gatherer3 = DS41AttentionWeightGatherer(
        [shards3[0]],
        cfg3,
        world_size=3,
        runtime=_make_stub_dma_runtime(world=3, rank=0),
        coordinator=None,
        session=None,
        name="static_wob_w2_nonzero",
        device=torch.device("cpu"),
        replicated_wob={0: shards3[0]["output"].wo_b},
    )
    assert gatherer3.woa_w2_groups > 0
    gatherer3.use_aux_stream = True
    gatherer3.stream_handle = 6543
    fake_pack = torch.zeros((4,), dtype=torch.uint8)
    fake_w2 = torch.zeros((3, 8), dtype=torch.bfloat16)
    monkeypatch.setattr(
        gatherer3,
        "_launch_group",
        lambda *a, **kw: ({"woa_vals_w2": (fake_w2,)}, {"woa_w2"}, (fake_pack,)),
    )
    p_qb_woa3 = PendingDS41QbWoaGather(
        layer_index=0,
        qb_vals_bufs=(),
        qb_sc_bufs=(),
        woa_vals_bufs=(raw_woa,),
        woa_sc_bufs=(),
        done_ev=gatherer3._ev_qb_woa_done[0],
        woa_packed=True,
    )
    pending3 = gatherer3.start_wob(
        0, [dep], channel_token=tok, pending_qb_woa=p_qb_woa3
    )
    assert pending3.woa_waited is False
    assert pending3.pack_bufs == ()
    assert pending3.extra_raw_bufs == ()
    assert any(t is fake_pack for t in pending3.woa_pack_bufs)
    assert any(t is raw_woa for t in pending3.woa_pack_bufs)
    assert any(t is fake_pack for t in pending3.raw_woa_buffers)
    assert any(t is raw_woa for t in pending3.raw_woa_buffers)
    assert any(t is fake_w2 for t in pending3.raw_woa_buffers)


@pytest.mark.parametrize(
    ("scratch_views", "decouple_wob", "woa_views3"),
    [
        (True, True, False),
        (True, False, True),
        (True, False, False),
        (False, True, False),
    ],
)
def test_start_wo_allocates_wob_buffers_before_step1_handoff(
    monkeypatch, scratch_views: bool, decouple_wob: bool, woa_views3: bool
):
    monkeypatch.setattr(weight_gather, "PreparedGatherShards", _CpuStubGatherShards)
    shards, cfg, _ = _make_synthetic_ds41_shards(world=3, seed=41)
    policy = WeightGatherPolicy(
        weight_prepack=scratch_views,
        wg_scratch_views=scratch_views,
        wg_decouple_wob=decouple_wob,
        wg_woa_views3=woa_views3,
        precompact_wob_mode="off",
    )
    gatherer = DS41AttentionWeightGatherer(
        [shards[2]],
        cfg,
        world_size=3,
        runtime=_make_stub_dma_runtime(world=3, rank=2),
        coordinator=None,
        session=None,
        name="start_wo_order",
        device=torch.device("cpu"),
        policy=policy,
    )
    gatherer.use_aux_stream = True
    gatherer.stream_handle = 5555
    gatherer._unpack_stream_handle = 2
    gatherer._wob_double_buf_static = bool(decouple_wob or woa_views3)
    gatherer._woa_views3_static = bool(woa_views3 and not decouple_wob)
    assert gatherer._wob_compact_bytes(0, gatherer._phased_wob_asym) > 0

    log: list[tuple] = []
    orig_empty = torch.empty

    def _track_empty(*args, **kwargs):
        t = orig_empty(*args, **kwargs)
        log.append(("alloc", id(t), tuple(t.shape), t.dtype))
        return t

    monkeypatch.setattr(torch, "empty", _track_empty)
    monkeypatch.setattr(
        weight_gather,
        "_weight_dma_gather_slice",
        lambda src, cbuf, out, tok, deps, op_h, sh, h_ev, d_ev: log.append(
            ("gather_slice", id(cbuf) if cbuf is not None else None, h_ev)
        ),
    )
    monkeypatch.setattr(
        weight_gather,
        "_weight_dma_gather_packed",
        lambda sv, ss, pbuf, cbuf, out, tok, deps, op_h, sh, h_ev, d_ev: log.append(
            (
                "gather_packed",
                id(pbuf),
                id(cbuf) if cbuf is not None else None,
                h_ev,
            )
        ),
    )
    monkeypatch.setattr(
        weight_gather,
        "_weight_dma_gather_unpack_woa_views",
        lambda src, cbuf, *rest: log.append(
            ("gather_woa_views", id(cbuf) if cbuf is not None else None, rest[13])
        ),
    )
    monkeypatch.setattr(
        weight_gather,
        "_weight_dma_gather_unpack_wob_views",
        lambda src, cbuf, *rest: log.append(
            ("gather_wob_views", id(cbuf) if cbuf is not None else None, rest[13])
        ),
    )
    monkeypatch.setattr(weight_gather, "_weight_dma_unpack_wo_a", lambda *a: None)

    tok = torch.zeros((1,), dtype=torch.int32)
    dep = torch.zeros((1,), dtype=torch.float32)
    pending = gatherer.start_wo(0, [dep], channel_token=tok)

    handoff_h = gatherer._ev_handoff.handle
    op_indices = [
        i
        for i, entry in enumerate(log)
        if entry[0] != "alloc" and entry[-1] == handoff_h
    ]
    assert len(op_indices) == 1
    first_handoff_idx = op_indices[0]
    alloc_pos = {entry[1]: i for i, entry in enumerate(log) if entry[0] == "alloc"}

    # Every buffer in pending.pack_bufs (wob_compact_buf and wob_pack) must be allocated
    # strictly before Step 1's main->aux handoff event.
    assert len(pending.pack_bufs) >= (1 if scratch_views else 2)
    for buf in pending.pack_bufs:
        assert id(buf) in alloc_pos
        assert alloc_pos[id(buf)] < first_handoff_idx

    # Step 2/3 op must follow Step 1 with handoff_ev == -1.
    step3_ops = [entry for entry in log if entry[0] != "alloc"]
    assert len(step3_ops) == 2
    assert step3_ops[0][-1] == handoff_h
    assert step3_ops[1][-1] == -1


@pytest.mark.parametrize("kernel_copy", [False, True])
def test_vision_staging_stage_copies_cpu(kernel_copy: bool):
    token = torch.zeros((1,), dtype=torch.int32)
    src_a = torch.randn((8, 16), dtype=torch.bfloat16)
    src_b = torch.arange(32, dtype=torch.int32).reshape(4, 8)
    sources = {"a": src_a, "b": src_b}

    staged = stage_copies(token, sources, kernel_copy=kernel_copy)
    assert set(staged) == {"a", "b"}
    assert staged["a"].data_ptr() != src_a.data_ptr()
    assert torch.equal(staged["a"], src_a)
    assert torch.equal(staged["b"], src_b)


@pytest.mark.parametrize("shared_slab", [False, True])
def test_vision_carve_examples_disjoint_for_standalone_and_shared_slab(
    shared_slab: bool,
):
    # patches=576 reproduces the exact ~10.9 MiB slab case where wqkv (6.29 MiB) + w2 (5.77 MiB) overflowed one donor.
    scratch = VisionScratch.allocate(
        576, torch.device("cpu"), hidden=5120, shared_slab=shared_slab
    )
    block = {
        "norm1.weight": torch.empty((1024,), dtype=torch.bfloat16),
        "attn.wqkv.weight": torch.empty((3072, 1024), dtype=torch.bfloat16),
        "attn.wqkv.bias": torch.empty((3072,), dtype=torch.bfloat16),
        "attn.wo.weight": torch.empty((1024, 1024), dtype=torch.bfloat16),
        "attn.wo.bias": torch.empty((1024,), dtype=torch.bfloat16),
        "norm2.weight": torch.empty((1024,), dtype=torch.bfloat16),
        "mlp.w1.weight": torch.empty((5632, 1024), dtype=torch.bfloat16),
        "mlp.w2.weight": torch.empty((1024, 2816), dtype=torch.bfloat16),
    }
    resident = {
        "vision.patch_embed.proj.weight": torch.empty(
            (1024, 588), dtype=torch.bfloat16
        ),
        "vision.patch_embed.proj.bias": torch.empty((1024,), dtype=torch.bfloat16),
        "vision.norm.weight": torch.empty((1024,), dtype=torch.bfloat16),
    }
    aligner = {
        "aligner.w1.weight": torch.empty((256, 9216), dtype=torch.bfloat16),
        "aligner.w1.bias": torch.empty((256,), dtype=torch.bfloat16),
        "aligner.w2.weight": torch.empty((256, 256), dtype=torch.bfloat16),
        "aligner.w2.bias": torch.empty((256,), dtype=torch.bfloat16),
    }

    examples: dict[str, torch.Tensor] = {}
    used: dict[tuple, int] = {}
    total_fresh = 0
    for roles, donors in staging_example_donors(scratch, block, resident, aligner):
        if shared_slab:
            assert donors == []
        carved, fresh = carve_examples(roles, donors, used=used)
        examples.update(
            ("vision.staging." + role, value) for role, value in carved.items()
        )
        total_fresh += fresh

    if shared_slab:
        assert total_fresh == sum(
            t.nbytes for d in (block, resident, aligner) for t in d.values()
        )

    # Validation succeeds with zero weight-to-weight or weight-to-activation aliasing.
    _validate_staged_examples_disjoint(
        examples, scratch, block.keys(), resident.keys(), aligner.keys()
    )

    # Passing duplicate views of the same slab to carve_examples must deduplicate by storage identity.
    slab = torch.zeros(1024, dtype=torch.uint8)
    templates = {
        "a": torch.empty((200,), dtype=torch.uint8),
        "b": torch.empty((200,), dtype=torch.uint8),
    }
    carved_dup, fresh_dup = carve_examples(templates, [slab[:512], slab[512:]])
    assert fresh_dup == 0
    assert not _tensors_alias(carved_dup["a"], carved_dup["b"])

    # Validation fails closed when a weight example aliases its scratch or another weight.
    bad_scratch = dict(examples)
    bad_scratch["vision.staging.block.attn.wqkv.bias"] = scratch.qkv[0]
    with pytest.raises(ValueError, match="aliases its projection input/output scratch"):
        _validate_staged_examples_disjoint(
            bad_scratch, scratch, block.keys(), resident.keys(), aligner.keys()
        )

    bad_weight = dict(examples)
    bad_weight["vision.staging.block.norm2.weight"] = examples[
        "vision.staging.block.norm1.weight"
    ]
    with pytest.raises(ValueError, match="alias overlapping storage"):
        _validate_staged_examples_disjoint(
            bad_weight, scratch, block.keys(), resident.keys(), aligner.keys()
        )


def test_prepared_vision_generation_position_limit_and_namespace_exclude(monkeypatch):
    assert PreparedVisionGeneration.compilation_namespace_exclude == (
        "tiered_moe_offload",
        "tiered_moe_weights",
    )

    published: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    class _FakePublish:
        def __init__(self, state, inputs, completion, frame, sequence):
            pass

        def __call__(self, output, num_features, errors):
            published.append((output.clone(), num_features.clone(), errors.clone()))

    monkeypatch.setattr(deepseek_vision, "PreparedFeaturePublication", _FakePublish)

    inputs = VisionInputs.allocate(torch.device("cpu"), patches=18)
    inputs.vision_slot.fill_(0)
    inputs.vision_generation.fill_(1)
    inputs.vision_num_patches.fill_(9)
    inputs.vision_num_features.fill_(1)
    inputs.vision_feature_offset.fill_(0)
    inputs.vision_cu_seqlens.copy_(torch.tensor([0, 9], dtype=torch.int32))
    inputs.vision_merge_indices.fill_(0)

    class _FakeEncoder:
        def __init__(self):
            self.inputs = inputs
            self.capacity = 18
            self.position_limit = 8

        def __call__(self, pixels, positions, cu, merge):
            return torch.zeros((2, 4), dtype=torch.bfloat16)

    state = SimpleNamespace(
        requests=SimpleNamespace(
            capacity=2,
            generation=torch.tensor([1, 0], dtype=torch.int64),
            status=torch.tensor([1, 0], dtype=torch.int32),
        ),
        arena=torch.zeros((1, 8, 4), dtype=torch.bfloat16),
        generation=torch.tensor([1, 0], dtype=torch.int64),
        count=torch.tensor([0, 0], dtype=torch.int32),
        feature_slot=torch.tensor([0], dtype=torch.int32),
    )

    gen = PreparedVisionGeneration(_FakeEncoder(), state, None, None, None)

    # Valid position IDs (< position_limit=8) succeed.
    inputs.vision_position_ids.fill_(7)
    gen()
    assert int(published[-1][2].item()) == 0

    # Position ID == position_limit (8 < capacity=18) must be rejected to protect ReferenceVision RoPE bounds.
    inputs.vision_position_ids[0, 0] = 8
    gen()
    assert int(published[-1][2].item()) != 0


def test_vision_inputs_and_state_persistence_and_inject_validation(monkeypatch):
    calls: list[tuple[tuple[int, ...], torch.dtype]] = []
    orig_pzeros = deepseek_vision.persistent_zeros

    def _track_pzeros(shape, dtype, device):
        assert isinstance(shape, tuple), f"expected tuple shape, got {shape!r}"
        calls.append((shape, dtype))
        return orig_pzeros(shape, dtype, device)

    monkeypatch.setattr(deepseek_vision, "persistent_zeros", _track_pzeros)
    vi = VisionInputs.allocate(torch.device("cpu"), patches=9)
    assert ((9, 588), torch.float32) in calls
    assert ((2,), torch.int32) in calls
    assert vi.vision_pixel_values.shape == (9, 588)

    calls.clear()
    req_inputs = SimpleNamespace(
        token_ids=torch.tensor([7, 101, 100]),
        row_slot_ids=torch.tensor([1]),
        row_generations=torch.tensor([12]),
    )
    weights = {
        name: torch.full((4,), val, dtype=torch.bfloat16)
        for name, val in (("image_start", 11), ("image_newline", 13), ("image_end", 17))
    }
    state = VisionState(
        weights,
        req_inputs,
        PrefillVisionInputs.allocate(3, "cpu"),
        SimpleNamespace(capacity=2),
        features=8,
        token_base=100,
        feature_type=1,
        image_slots=1,
        sentinel_names=("image_start", "image_start", "image_newline", "image_end"),
    )
    assert (tuple(state.arena.shape), torch.bfloat16) in calls
    state.feature_slot.fill_(0)
    state.prefill.vision_token_indices.copy_(
        torch.tensor([-1, 0, -1], dtype=torch.int32)
    )
    state.arena[0, 0].fill_(3)

    # Fallback must handle 2D [N, H], 3D [N, 1, H] (N > 1), and 3D [N, S, H] cleanly.
    expected_2d = torch.tensor([[1] * 4, [3] * 4, [11] * 4], dtype=torch.bfloat16)
    emb_2d = torch.ones((3, 4), dtype=torch.bfloat16)
    state.inject(req_inputs, emb_2d)
    assert torch.equal(emb_2d, expected_2d)

    emb_3d_s1 = torch.ones((3, 1, 4), dtype=torch.bfloat16)
    state.inject(req_inputs, emb_3d_s1)
    assert torch.equal(emb_3d_s1, expected_2d[:, None, :])

    emb_3d_s2 = torch.ones((3, 2, 4), dtype=torch.bfloat16)
    state.inject(req_inputs, emb_3d_s2)
    assert torch.equal(emb_3d_s2, expected_2d[:, None, :].expand(-1, 2, -1))

    emb_rows_3d_s1 = torch.ones((2, 1, 4), dtype=torch.bfloat16)
    state.inject_rows(
        req_inputs, emb_rows_3d_s1, torch.tensor([2, 1], dtype=torch.int64)
    )
    assert torch.equal(
        emb_rows_3d_s1,
        torch.tensor([[[11] * 4], [[3] * 4]], dtype=torch.bfloat16),
    )

    # Fallback matches _vision_inject_kernel on negative/OOB row_indices and empty inputs.
    oob_rows = torch.tensor([-1, 1, 3, 99], dtype=torch.int64)
    emb_oob_2d = torch.full((4, 4), 7, dtype=torch.bfloat16)
    state.inject_rows(req_inputs, emb_oob_2d, oob_rows)
    assert torch.equal(
        emb_oob_2d,
        torch.tensor([[7] * 4, [3] * 4, [7] * 4, [7] * 4], dtype=torch.bfloat16),
    )

    emb_oob_3d = torch.full((4, 2, 4), 7, dtype=torch.bfloat16)
    state.inject_rows(req_inputs, emb_oob_3d, oob_rows)
    assert torch.equal(emb_oob_3d, emb_oob_2d[:, None, :].expand(-1, 2, -1))

    emb_all_oob = torch.full((2, 4), 5, dtype=torch.bfloat16)
    state.inject_rows(req_inputs, emb_all_oob, torch.tensor([-2, 3], dtype=torch.int64))
    assert torch.equal(emb_all_oob, torch.full((2, 4), 5, dtype=torch.bfloat16))

    emb_empty_rows = torch.empty((0, 4), dtype=torch.bfloat16)
    state.inject_rows(req_inputs, emb_empty_rows, torch.empty((0,), dtype=torch.int64))
    empty_inputs = SimpleNamespace(
        token_ids=torch.empty((0,), dtype=torch.int64),
        row_slot_ids=req_inputs.row_slot_ids,
        row_generations=req_inputs.row_generations,
    )
    emb_empty_toks = torch.full((2, 4), 9, dtype=torch.bfloat16)
    state.inject_rows(
        empty_inputs, emb_empty_toks, torch.tensor([0, 1], dtype=torch.int64)
    )
    assert torch.equal(emb_empty_toks, torch.full((2, 4), 9, dtype=torch.bfloat16))

    # _inject_impl validates row_indices and embedding row counts.
    with pytest.raises(ValueError, match="do not match token_ids count"):
        state.inject(req_inputs, torch.zeros((2, 4), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="row_indices must be 1D with 2 entries"):
        state.inject_rows(
            req_inputs,
            torch.zeros((2, 4), dtype=torch.bfloat16),
            torch.tensor([0, 1, 2]),
        )
    with pytest.raises(ValueError, match="row_indices must be 1D with 2 entries"):
        state.inject_rows(
            req_inputs,
            torch.zeros((2, 4), dtype=torch.bfloat16),
            torch.zeros((2, 1), dtype=torch.int64),
        )


def test_side_streams_validation_and_streams_on_cpu():
    with pytest.raises(ValueError, match="low_priority and high_priority"):
        side_streams.side_stream(
            "cuda:0", "unpack", low_priority=True, high_priority=True
        )
    with pytest.raises(ValueError, match="explicit CUDA device index"):
        side_streams.side_stream("cuda", "unpack")
    with pytest.raises(ValueError, match="explicit CUDA device index"):
        side_streams.streams_on("cuda")
    with pytest.raises(ValueError, match="explicit CUDA device index"):
        side_streams.streams_on("cpu")
    assert side_streams.streams_on(torch.device("cuda", 99)) == ()
    assert side_streams.streams_on(torch.device("cuda", 99), purposes=("unpack",)) == ()


def test_readiness_timings_disabled_compat_cpu(monkeypatch):
    monkeypatch.setattr(sm103_projection, "is_sm103", lambda _device: False)
    monkeypatch.setattr(
        delivered_fp8_projection, "record_numeric_tensor", lambda _t: None
    )

    ready_a = SimpleNamespace(cuda_event=101)
    ready_b = SimpleNamespace(cuda_event=102)
    disabled_empty = SimpleNamespace(
        intervals=4, timestamps=torch.empty((0, 0), dtype=torch.int64)
    )
    enabled_exact = SimpleNamespace(
        intervals=4, timestamps=torch.zeros((2, 12), dtype=torch.int64)
    )
    legacy = SimpleNamespace(timestamps=torch.zeros((2, 12), dtype=torch.int64))
    disabled_none = SimpleNamespace(intervals=4, timestamps=None)
    undersized = SimpleNamespace(
        intervals=4, timestamps=torch.zeros((2, 9), dtype=torch.int64)
    )

    assert _readiness_max_intervals(disabled_empty) == 4
    assert _readiness_max_intervals(enabled_exact) == 4
    assert _readiness_max_intervals(legacy) == 4
    with pytest.raises(ValueError, match="tensor timestamps buffer"):
        _readiness_max_intervals(disabled_none)
    with pytest.raises(ValueError, match="too small for the declared intervals"):
        _readiness_max_intervals(undersized)

    with FakeTensorMode():
        weight = (
            torch.empty((16, 128), dtype=torch.float8_e4m3fn, device="cuda:0"),
            torch.empty((16, 1), dtype=torch.int32, device="cuda:0"),
        )
        for timings in (disabled_empty, enabled_exact, legacy):
            proj = DeliveredFP8Projection(
                weight, ready=ready_a, timings=timings, interval=3
            )
            assert proj.interval == 3
            assert proj.intervals == (3,)
            with pytest.raises(ValueError, match="outside readiness storage"):
                DeliveredFP8Projection(
                    weight, ready=ready_a, timings=timings, interval=4
                )

        with pytest.raises(ValueError, match="tensor timestamps buffer"):
            DeliveredFP8Projection(
                weight, ready=ready_a, timings=disabled_none, interval=0
            )
        with pytest.raises(ValueError, match="too small for the declared intervals"):
            DeliveredFP8Projection(
                weight, ready=ready_a, timings=undersized, interval=0
            )

        split = DeliveredFP8Projection(
            weight,
            ready_parts=(ready_a, ready_b),
            timings=disabled_empty,
            intervals=(0, 3),
        )
        assert split.intervals == (0, 3)
        with pytest.raises(
            ValueError, match="distinct intervals within readiness storage"
        ):
            DeliveredFP8Projection(
                weight,
                ready_parts=(ready_a, ready_b),
                timings=disabled_empty,
                intervals=(0, 4),
            )
        with pytest.raises(ValueError, match="tensor timestamps buffer"):
            DeliveredFP8Projection(
                weight,
                ready_parts=(ready_a, ready_b),
                timings=disabled_none,
                intervals=(0, 1),
            )

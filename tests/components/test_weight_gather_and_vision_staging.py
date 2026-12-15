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
from hyperflare_recipes.components.vision_staging import stage_copies
from hyperflare_recipes.components.weight_gather import (
    DS41AttentionWeightGatherer,
    PendingDS41WoaGather,
    PendingDS41WobGather,
    WeightGatherCapabilities,
    WeightGatherPolicy,
    _WeightGatherOp,
    _precompact_wob_config,
    _resolve_runtime_capabilities,
    _run_on_aux_scratch_views_dma_only,
    _weight_dma_unpack_wob_views_on_aux,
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

    dummy_gather = SimpleNamespace(runtime=None, plan=None)
    op_vec = _WeightGatherOp(dummy_gather, (4, 4), (12, 4), vec_unpack_views3=True)
    op_narrow = _WeightGatherOp(dummy_gather, (4, 4), (12, 4), vec_unpack_views3=False)
    assert op_vec.vec_unpack_views3 is True
    assert op_narrow.vec_unpack_views3 is False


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
        calls.append(
            (tuple(shape) if isinstance(shape, (tuple, list)) else (shape,), dtype)
        )
        return orig_pzeros(shape, dtype, device)

    monkeypatch.setattr(deepseek_vision, "persistent_zeros", _track_pzeros)
    vi = VisionInputs.allocate(torch.device("cpu"), patches=9)
    assert ((9, 588), torch.float32) in calls
    assert vi.vision_pixel_values.shape == (9, 588)

    calls.clear()
    req_inputs = SimpleNamespace(
        token_ids=torch.tensor([7, 101, 100]),
        row_slot_ids=torch.tensor([1]),
        row_generations=torch.tensor([12]),
    )
    weights = {
        name: torch.full((4,), 1, dtype=torch.bfloat16)
        for name in ("image_start", "image_newline", "image_end")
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
    disabled_none = SimpleNamespace(intervals=4, timestamps=None)
    legacy = SimpleNamespace(timestamps=torch.zeros((2, 12), dtype=torch.int64))

    assert _readiness_max_intervals(disabled_empty) == 4
    assert _readiness_max_intervals(disabled_none) == 4
    assert _readiness_max_intervals(legacy) == 4

    with FakeTensorMode():
        weight = (
            torch.empty((16, 128), dtype=torch.float8_e4m3fn, device="cuda:0"),
            torch.empty((16, 1), dtype=torch.int32, device="cuda:0"),
        )
        for timings in (disabled_empty, disabled_none, legacy):
            proj = DeliveredFP8Projection(
                weight, ready=ready_a, timings=timings, interval=3
            )
            assert proj.interval == 3
            assert proj.intervals == (3,)
            with pytest.raises(ValueError, match="outside readiness storage"):
                DeliveredFP8Projection(
                    weight, ready=ready_a, timings=timings, interval=4
                )

        split = DeliveredFP8Projection(
            weight,
            ready_parts=(ready_a, ready_b),
            timings=disabled_none,
            intervals=(0, 3),
        )
        assert split.intervals == (0, 3)
        with pytest.raises(
            ValueError, match="distinct intervals within readiness storage"
        ):
            DeliveredFP8Projection(
                weight,
                ready_parts=(ready_a, ready_b),
                timings=disabled_none,
                intervals=(0, 4),
            )

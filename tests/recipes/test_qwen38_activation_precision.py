# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from ignition import planning
from ignition.errors import UsageError
from ignition.parameters import ParameterContext

from hyperflare_recipes.parameters import NativeDenseActivationsParameters
from hyperflare_recipes.recipes.qwen38.bootstrap import PreparationConfig, _identity
from hyperflare_recipes.recipes.qwen38.geometry import QWEN38_GEOMETRY
from hyperflare_recipes.recipes.qwen38.moe import PreparedQwenMoe, QwenMoeWeights
from hyperflare_recipes.recipes.qwen38.recipe import RECIPE
from hyperflare_recipes.recipes.qwen38.tuning import preparation_session
from hyperflare_recipes.recipes.qwen38.weights import QwenWeightLoader


def _gpu(capability: tuple[int, int]) -> planning.Gpu:
    return planning.Gpu(0, "GPU", "GPU-0", 96 << 30, 92 << 30, capability)


def _ctx(*, capability: tuple[int, int] = (12, 0), world_size: int = 1) -> ParameterContext:
    return ParameterContext(
        recipe=RECIPE,
        checkpoint=RECIPE.checkpoints[0],
        gpus=(_gpu(capability),) * world_size,
        world_size=world_size,
        command="export",
    )


@pytest.mark.parametrize("capability", [(12, 0), (12, 1)])
def test_force_dense_a16_validates_on_sm120_and_sm121(capability):
    params = replace(RECIPE.parameters, force_dense_a16=True)
    params.validate(_ctx(capability=capability))


def test_force_dense_a16_rejects_sm103_and_native_dense_activations():
    params = replace(RECIPE.parameters, force_dense_a16=True)
    with pytest.raises(UsageError, match="SM120/121"):
        params.validate(_ctx(capability=(10, 3)))
    conflict = replace(
        params,
        native_dense_activations=NativeDenseActivationsParameters(enabled=True),
    )
    with pytest.raises(UsageError, match="cannot accompany --native-dense-activations"):
        conflict.validate(_ctx(capability=(12, 0)))
    with pytest.raises(ValueError, match="cannot accompany --native-dense-activations"):
        PreparationConfig(parameters=conflict)


@pytest.mark.parametrize("mode", ["a4", "a4-2term", "a16"])
def test_moe_prefill_activation_requires_force_moe_decode_a16(mode):
    base = replace(RECIPE.parameters, moe_prefill_activation=mode)
    with pytest.raises(UsageError, match="requires --force-moe-decode-a16"):
        base.validate(_ctx())
    with pytest.raises(ValueError, match="requires --force-moe-decode-a16"):
        PreparationConfig(parameters=base)
    valid = replace(base, force_moe_decode_a16=True)
    valid.validate(_ctx(capability=(12, 0), world_size=2))
    valid.validate(_ctx(capability=(12, 1), world_size=2))
    PreparationConfig(parameters=valid)


def test_tuning_numerical_policy_and_identity_distinguish_activation_modes():
    manifest = SimpleNamespace(
        geometry=QWEN38_GEOMETRY,
        headers_sha256="headers",
        metadata_sha256={"config.json": "cfg"},
    )
    seen_policies = set()
    seen_identities = set()
    cases = (
        (False, False, None),
        (True, False, None),
        (True, True, None),
        (True, True, "a4-2term"),
        (True, True, "a16"),
    )
    for force_dense, force_moe, prefill_act in cases:
        sess = preparation_session(
            device=torch.device("cpu"),
            checkpoint="test",
            autotune_effort="off",
            force_dense_a16=force_dense,
            moe_prefill_activation=prefill_act,
        )
        seen_policies.add((force_dense, prefill_act, sess.namespace["numerical_policy"]))
        cfg = PreparationConfig(
            parameters=replace(
                PreparationConfig().parameters,
                force_dense_a16=force_dense,
                force_moe_decode_a16=force_moe,
                moe_prefill_activation=prefill_act,
            )
        )
        seen_identities.add(_identity(manifest, world_size=1, config=cfg))

    assert len(seen_identities) == len(cases)
    policy_by_key = {(fd, mpa): pol for fd, mpa, pol in seen_policies}
    assert "dense-mxfp8-auto" in policy_by_key[(False, None)]
    assert "dense-mxfp8-a16" in policy_by_key[(True, None)]
    assert "moe-a16-prefill-a4-2term" in policy_by_key[(True, "a4-2term")]
    assert "moe-a16-route-fp32" in policy_by_key[(True, "a16")]


@pytest.mark.parametrize(
    "prefill_act,expect_a4_prefill,expect_terms,expect_scales",
    [
        (None, True, None, True),
        ("a4", True, None, True),
        ("a4-2term", True, 2, True),
        ("a16", False, None, False),
    ],
)
def test_qwen_weight_loader_and_moe_weights_honor_moe_prefill_activation(
    monkeypatch, prefill_act, expect_a4_prefill, expect_terms, expect_scales,
):
    captured_fp4_calls = []

    class StubLoader(QwenWeightLoader):
        def __init__(self, mode):
            self.device = torch.device("cpu")
            self.shard = SimpleNamespace(
                world_size=1,
                partition=lambda n, alignment=1: (0, n),
            )
            self.force_moe_decode_a16 = True
            self.moe_prefill_activation = mode
            self.expert_scale_compression = None
            self.geometry = QWEN38_GEOMETRY
            self._sources = {}
            self.__dict__["quantization"] = {
                "model.language_model.layers.0.mlp.experts": {
                    "quant_algo": "NVFP4",
                    "group_size": 16,
                }
            }

        def _require_open(self):
            return None

        def load_fp4_experts(self, prefixes, **kwargs):
            captured_fp4_calls.append(kwargs)
            return SimpleNamespace(num_experts=512, hidden_size=2560, intermediate_size=640)

        def load_tensor(self, name, **kwargs):
            if name.endswith("gate.weight"):
                return torch.zeros((512, 2560), dtype=torch.bfloat16)
            return torch.zeros((1, 2560), dtype=torch.bfloat16)

    monkeypatch.setattr(
        "hyperflare_recipes.recipes.qwen38.weights._expert_scale_vectors",
        lambda sources, layer, ids, compressed=False: (
            torch.ones(len(ids)),
            torch.ones(len(ids)),
            torch.ones(len(ids)),
            torch.ones(len(ids)),
        ),
    )
    monkeypatch.setattr(
        "hyperflare_recipes.recipes.qwen38.moe.SharedExpertWeights.load",
        classmethod(lambda cls, loader, layer, gate=None: SimpleNamespace(gate=gate)),
    )

    loader = StubLoader(prefill_act)
    moe_weights = QwenMoeWeights.load(loader, 0)
    assert len(captured_fp4_calls) == 1
    call = captured_fp4_calls[0]
    assert call["activation_mode"] == "a16"
    assert call.get("a4_prefill", False) is expect_a4_prefill
    assert (call["scale_vectors"] is not None) is expect_scales
    assert moe_weights.experts_a4_prefill is expect_a4_prefill
    assert moe_weights.experts_a4_prefill_terms == expect_terms


@pytest.mark.parametrize("prefill", [False, True])
def test_prepared_qwen_moe_threads_a4_prefill_terms_and_dense_a16(monkeypatch, prefill):
    recorded_experts = []
    recorded_shared = []

    class FakeUnquantized:
        def __init__(self, *args, **kwargs):
            self.plan = SimpleNamespace()

    class FakeRouter:
        def __init__(self, *args, **kwargs):
            self.plan = SimpleNamespace()

    class FakeShared:
        def __init__(self, *args, **kwargs):
            recorded_shared.append(kwargs)
            self.gate_projection = None

    class FakeRoutedExperts:
        def __init__(self, *args, **kwargs):
            recorded_experts.append(kwargs)
            self.plan = SimpleNamespace()
            self.supports_a4_prequant = False

    monkeypatch.setattr("hyperflare_recipes.recipes.qwen38.moe.UnquantizedProjection", FakeUnquantized)
    monkeypatch.setattr("hyperflare_recipes.recipes.qwen38.moe.PreparedRouter", FakeRouter)
    monkeypatch.setattr("hyperflare_recipes.recipes.qwen38.moe.PreparedSharedExpert", FakeShared)
    monkeypatch.setattr("hyperflare_recipes.recipes.qwen38.moe.PreparedRoutedExperts", FakeRoutedExperts)

    weights = QwenMoeWeights(
        router=torch.zeros((512, 2560), dtype=torch.bfloat16),
        experts=SimpleNamespace(num_experts=512, hidden_size=2560, intermediate_size=640),
        shared=SimpleNamespace(),
        experts_a4_prefill=True,
        experts_a4_prefill_terms=2,
    )
    PreparedQwenMoe(
        torch.zeros((4, 2560), dtype=torch.bfloat16),
        weights,
        session=SimpleNamespace(),
        name="moe",
        prefill=prefill,
        shared_encoding=object(),
        dense_activation_mode="a16",
    )
    assert recorded_shared[0]["dense_activation_mode"] == "a16"
    assert recorded_shared[0]["encoded"] is None
    assert recorded_experts[0]["a4_prefill"] is prefill
    assert recorded_experts[0]["a4_prefill_terms"] == (2 if prefill else None)

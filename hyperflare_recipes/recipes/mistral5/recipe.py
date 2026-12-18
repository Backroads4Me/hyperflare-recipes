# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Qualified checkpoints, parameters, serving range, and memory costs of the Mistral 5 recipe."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults
from ignition.parameters import (
    RecipeParameters,
    SpeculationParameters,
    VisionParameters,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import NativeDenseActivationsParameters, StreamOverlapParameters

# NemoChonk Nano (95B-A7B): 32 GDP + 8 Sparse MQA/DSA blocks, dim=3072.
_NANO_VISION_BYTES = 3_339_231_232
# Per-request vision feature arena slot: 16,384 merged features * 3,072 hidden * BF16.
_NANO_VISION_SLOT_BYTES = 16_384 * 3_072 * 2
# Fixed per-rank overhead beyond resident weights, continuation rows, and KV pages (scratch, graphs, CUDA context).
_NANO_GRAPH_BYTES = 4 << 30
# Logical 64-token page bytes: 8 Sparse MQA FP8 KV + scale + DSA index planes (+ MTP BF16 KV + index when speculating).
_NANO_PLAIN_PAGE_BYTES = 337_920
_NANO_SPECULATIVE_PAGE_BYTES = 411_904

_NANO_REPO = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
_NANO_REVISION = "9cd610c3f4de49ebdaed5ca745acee74757713d6"
_NANO_SERVED_NAME = "NemoChonk-Nano-95B-A7B-Preview"
_NANO_STORED_BYTES = 63_283_851_710
# Sharded text backbone + MTP bytes; replicated Pixtral vision weights are tracked per rank via RankCosts.vision_bytes.
_NANO_DEVICE_BYTES = 59_944_620_478
_NANO_DRAFT_BYTES = 1_878_470_656

# NemoChonk Flash (422B-A24B): 40 GDP + 12 Sparse MQA/DSA blocks, dim=5632.
_FLASH_VISION_BYTES = 3_394_281_472
# Per-request vision feature arena slot: 16,384 merged features * 5,632 hidden * BF16.
_FLASH_VISION_SLOT_BYTES = 16_384 * 5_632 * 2
# Fixed per-rank overhead beyond sharded device_bytes // world_size, continuation rows, and KV pages:
# ~4 GiB for graphs, scratch, and CUDA context plus ~3.3-3.8 GiB for replicated text weights on TP4/TP8.
_FLASH_GRAPH_BYTES = 8 << 30
# Logical 64-token page bytes: 12 Sparse MQA FP8 KV + scale + DSA index planes (+ MTP BF16 KV + index when speculating).
_FLASH_PLAIN_PAGE_BYTES = 506_880
_FLASH_SPECULATIVE_PAGE_BYTES = 580_864

_FLASH_REPO = "mistralai/NemoChonk-Flash-422B-A24B-Preview"
_FLASH_REVISION = "418b84aa0a1f4c912fe220f544f515a44b259389"
_FLASH_SERVED_NAME = "NemoChonk-Flash-422B-A24B-Preview"
_FLASH_STORED_BYTES = 258_257_436_246
# Text backbone + MTP bytes; replicated Pixtral vision weights are tracked per rank via RankCosts.vision_bytes.
_FLASH_DEVICE_BYTES = 254_863_154_774
_FLASH_DRAFT_BYTES = 6_521_661_952


def _nano_rank_costs(state_row_bytes: int, page_bytes: int) -> RankCosts:
    return RankCosts(
        state_row_bytes=state_row_bytes,
        page_bytes=page_bytes,
        graph_bytes=_NANO_GRAPH_BYTES,
        vision_bytes=_NANO_VISION_BYTES,
        vision_slot_bytes=_NANO_VISION_SLOT_BYTES,
    )


def _flash_rank_costs(state_row_bytes: int, page_bytes: int) -> RankCosts:
    return RankCosts(
        state_row_bytes=state_row_bytes,
        page_bytes=page_bytes,
        graph_bytes=_FLASH_GRAPH_BYTES,
        vision_bytes=_FLASH_VISION_BYTES,
        vision_slot_bytes=_FLASH_VISION_SLOT_BYTES,
    )


_NANO_RANKS = MappingProxyType(
    {
        1: _nano_rank_costs(32_146_176, _NANO_SPECULATIVE_PAGE_BYTES),
        2: _nano_rank_costs(16_319_232, _NANO_SPECULATIVE_PAGE_BYTES),
        4: _nano_rank_costs(8_405_760, _NANO_SPECULATIVE_PAGE_BYTES),
    }
)
_NANO_PLAIN_RANKS = MappingProxyType(
    {
        1: _nano_rank_costs(28_754_176, _NANO_PLAIN_PAGE_BYTES),
        2: _nano_rank_costs(14_549_248, _NANO_PLAIN_PAGE_BYTES),
        4: _nano_rank_costs(7_446_784, _NANO_PLAIN_PAGE_BYTES),
    }
)

_FLASH_RANKS = MappingProxyType(
    {
        4: _flash_rank_costs(17_152_768, _FLASH_SPECULATIVE_PAGE_BYTES),
        8: _flash_rank_costs(8_909_568, _FLASH_SPECULATIVE_PAGE_BYTES),
    }
)
_FLASH_PLAIN_RANKS = MappingProxyType(
    {
        4: _flash_rank_costs(15_315_200, _FLASH_PLAIN_PAGE_BYTES),
        8: _flash_rank_costs(7_921_920, _FLASH_PLAIN_PAGE_BYTES),
    }
)


def _nano_checkpoint(alias: str) -> Checkpoint:
    return Checkpoint(
        alias=alias,
        repository=_NANO_REPO,
        revision=_NANO_REVISION,
        architecture="Mistral5ForConditionalGeneration",
        stored_bytes=_NANO_STORED_BYTES,
        device_bytes=_NANO_DEVICE_BYTES,
        draft_bytes=_NANO_DRAFT_BYTES,
        ranks=_NANO_RANKS,
        plain_ranks=_NANO_PLAIN_RANKS,
        served_model_name=_NANO_SERVED_NAME,
    )


def _flash_checkpoint(alias: str) -> Checkpoint:
    return Checkpoint(
        alias=alias,
        repository=_FLASH_REPO,
        revision=_FLASH_REVISION,
        architecture="Mistral5ForConditionalGeneration",
        stored_bytes=_FLASH_STORED_BYTES,
        device_bytes=_FLASH_DEVICE_BYTES,
        draft_bytes=_FLASH_DRAFT_BYTES,
        ranks=_FLASH_RANKS,
        plain_ranks=_FLASH_PLAIN_RANKS,
        served_model_name=_FLASH_SERVED_NAME,
    )


@dataclass(frozen=True)
class Mistral5Parameters(RecipeParameters):
    """Preparation parameters for Mistral 5."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    stream_overlap: StreamOverlapParameters = StreamOverlapParameters()


def prepare(
    snapshot,
    plan,
    *,
    compile_forwards,
    kernel_cache,
    progress,
    retain_graphs=False,
    core_storage=None,
    ranks=None,
):
    from .bootstrap import PreparationConfig, prepare as prepare_model, prepare_rank

    if plan.world_size not in (1, 2, 4, 8):
        raise ValueError("Mistral 5 preparation requires one, two, four, or eight GPUs")
    if plan.world_size == 1 and ranks is not None:
        raise ValueError("single-rank Mistral 5 preparation does not use a multi-host rendezvous")
    config = PreparationConfig(
        **common_preparation_kwargs(
            plan,
            compile_forwards=compile_forwards,
            kernel_cache=kernel_cache,
            retain_graphs=retain_graphs,
        ),
        devices=tuple(range(plan.world_size)) if ranks is None else (0,) * plan.world_size,
        hosts=None if ranks is None else ranks.hosts,
    )
    if plan.world_size == 1:
        return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)
    from ignition.preparation.rank_group import prepare_group

    return prepare_group(
        snapshot,
        config,
        prepare_rank,
        progress=progress,
        core_storage=core_storage,
        ranks=ranks,
        checkpoint=plan.checkpoint,
    )


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


RECIPE = Recipe(
    name="mistral5",
    served_model_name=_NANO_SERVED_NAME,
    prepare=prepare,
    usage=usage,
    # Sampling defaults verified against the model cards:
    # https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview
    # https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview
    # (temperature=1.0, top_p=1.0, min_p=0.005; no author-published parameter ranges).
    sampling_defaults=SamplingDefaults(
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        min_p=0.005,
        repetition_penalty=1.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
    ),
    checkpoints=(
        _nano_checkpoint("nemochonk-nano"),
        _nano_checkpoint("mistral5"),
        _flash_checkpoint("nemochonk-flash"),
        _flash_checkpoint("mistral5-flash"),
    ),
    context=1_048_576,
    page_tokens=64,
    max_images=4,
    image_bytes=_NANO_VISION_SLOT_BYTES,
    ranks=MappingProxyType(
        {
            **_NANO_RANKS,
            8: _nano_rank_costs(4_449_024, _NANO_SPECULATIVE_PAGE_BYTES),
        }
    ),
    plain_ranks=MappingProxyType(
        {
            **_NANO_PLAIN_RANKS,
            8: _nano_rank_costs(3_899_648, _NANO_PLAIN_PAGE_BYTES),
        }
    ),
    parameters=Mistral5Parameters(
        max_concurrency=8,
        max_concurrency_limit=16,
        prefill_chunk=4096,
        speculation=SpeculationParameters(
            draft_tokens=3,
            max_draft_tokens=3,
            token_capacity=64,
        ),
        vision=VisionParameters(),
    ),
)

__all__ = [
    "Mistral5Parameters",
    "RECIPE",
    "prepare",
    "usage",
]

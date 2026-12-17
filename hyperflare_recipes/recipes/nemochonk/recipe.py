# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Qualified checkpoints, parameters, serving ranges, and memory costs for NemoChonk (Mistral 5)."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from ignition.declaration import (
    Checkpoint,
    RankCosts,
    RankUsage,
    Recipe,
    SamplingDefaults,
)
from ignition.parameters import (
    ParameterScope,
    PromptLogprobsParameters,
    RecipeParameters,
    SpeculationParameters,
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import (
    ExpertScaleCompressionParameters,
    StreamOverlapParameters,
)

# Exact 256-byte-aligned continuation state row and 64-token page costs verified from pool.py:
# - Nano (32 GDP H=24, 8 Sparse MQA + 1 MTP): plain row 28,754,176 B / page 337,920 B;
#   MTP row 28,902,144 B / page 411,904 B.
# - Flash (40 GDP H=40, 12 Sparse MQA + 1 MTP): plain row 59,705,600 B / page 506,880 B;
#   MTP row 59,853,568 B / page 580,864 B.
_NANO_GRAPH_BYTES = 4096 << 20
_FLASH_GRAPH_BYTES = 6144 << 20


@dataclass(frozen=True)
class NemoChonkParameters(RecipeParameters):
    """Preparation parameters for NemoChonk Nano (95B-A7B) and Flash (422B-A24B)."""

    stream_overlap: StreamOverlapParameters = StreamOverlapParameters()
    expert_scale_compression: ExpertScaleCompressionParameters = ExpertScaleCompressionParameters(
        encoding="csf",
        implicit_default=True,
    )
    embedding_storage: str = param(
        "auto",
        flag="--embedding-table-storage",
        choices=("auto", "device", "ram"),
        group="memory options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="auto (ram for Flash, device for Nano)",
        help="place tok_embeddings on GPU device memory or Grace mapped-host RAM (saves 2.75 GiB on Flash)",
        status_label=lambda v: f"embeddings {v}" if v != "auto" else None,
    )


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
    """Prepare a single-GPU SM103 NemoChonk model package."""
    from .bootstrap import PreparationConfig, prepare_rank

    if plan.world_size != 1:
        raise ValueError("NemoChonk SM103 preparation currently supports single-GPU (TP1) ranks")
    if ranks is not None:
        raise ValueError("Single-rank NemoChonk preparation does not use multi-host rendezvous")

    config = PreparationConfig(
        **common_preparation_kwargs(
            plan,
            compile_forwards=compile_forwards,
            kernel_cache=kernel_cache,
            retain_graphs=retain_graphs,
        ),
        devices=(0,),
    )
    return prepare_rank(
        snapshot, config, rank=0, progress=progress, core_storage=core_storage
    )


def usage(prepared):
    report = prepared.memory_report
    return tuple(
        RankUsage(rank["pages"], rank["free_device_bytes"])
        for rank in report.get("ranks", (report,))
    )


RECIPE = Recipe(
    name="nemochonk",
    served_model_name="NemoChonk-Nano-95B-A7B-Preview",
    prepare=prepare,
    usage=usage,
    # Verified against both Nano and Flash model cards (README.md: "Recommended sampling:
    # temperature=1.0, top_p=1.0 and min_p=0.005").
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
        Checkpoint(
            alias="nemochonk-nano-95b",
            repository="mistralai/NemoChonk-Nano-95B-A7B-Preview",
            revision="main",
            architecture="MistralLarge5ForCausalLM",
            served_model_name="NemoChonk-Nano-95B-A7B-Preview",
            stored_bytes=63_290_582_542,
            # Text + MTP with MXFP8 quantized dense projections and uncompressed scales: ~54.7 GiB.
            # With 6.00x lossless 1-bit CSF scales (2.919 GB -> 0.487 GB): measured 52.26 GiB on GB300.
            device_bytes=58_546_000_000,
            draft_bytes=1_878_470_656,
            scale_compressed_device_bytes={"csf": 56_114_000_000},
            ranks={1: RankCosts(28_902_144, 411_904, _NANO_GRAPH_BYTES)},
            plain_ranks={1: RankCosts(28_754_176, 337_920, _NANO_GRAPH_BYTES)},
        ),
        Checkpoint(
            alias="nemochonk-flash-422b",
            repository="mistralai/NemoChonk-Flash-422B-A24B-Preview",
            revision="main",
            architecture="MistralLarge5ForCausalLM",
            served_model_name="NemoChonk-Flash-422B-A24B-Preview",
            stored_bytes=258_266_030_870,
            # Text + MTP raw BF16+MXFP4 = 254.86 GB (237.36 GiB); with 5.29x lossless CSF
            # (-10.57 GB) + Grace mapped-host tok_embeddings (-2.95 GB) = 241.34 GB (224.76 GiB),
            # leaving ~25 GiB free on a 249.83 GiB GB300 for state pool, graphs, and 1M KV cache.
            device_bytes=254_863_154_774,
            draft_bytes=6_521_661_952,
            scale_compressed_device_bytes={"csf": 241_340_000_000},
            ranks={1: RankCosts(59_853_568, 580_864, _FLASH_GRAPH_BYTES)},
            plain_ranks={1: RankCosts(59_705_600, 506_880, _FLASH_GRAPH_BYTES)},
        ),
    ),
    context=1048576,
    page_tokens=64,
    verification_rows=None,
    parameters=NemoChonkParameters(
        max_concurrency=32,
        max_concurrency_limit=32,
        prefill_chunk=8192,
        speculation=SpeculationParameters(
            draft_tokens=3,
            max_draft_tokens=3,
            token_capacity=128,
            packed_verification=False,
            graph_budget=32,
        ),
        prompt_logprobs=PromptLogprobsParameters(),
    ),
    benchmark_world_sizes=(1,),
    ranks=MappingProxyType({1: RankCosts(28_902_144, 411_904, _NANO_GRAPH_BYTES)}),
    plain_ranks=MappingProxyType({1: RankCosts(28_754_176, 337_920, _NANO_GRAPH_BYTES)}),
)

# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Amazon Ergo 1.1T MXFP4 MoE and DSpark recipe declaration for SM103."""

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults
from ignition.parameters import (
    ParameterScope,
    PromptLogprobsParameters,
    RecipeParameters,
    SpeculationParameters,
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import NativeDenseActivationsParameters

# Shared with .config; declared here to keep recipe imports free of torch.
PAGE_TOKENS = 128
DSPARK_DIRECTORY = "dspark"
DSPARK_REPOSITORY = "Amazon-FMR/Ergo-dspark"
DEFAULT_SPLIT_SCALE_MAX_CLAMP_DELTA = 1
DEFAULT_SPLIT_SCALE_MAX_CLAMPED_SCALES = 8


@dataclass(frozen=True)
class ErgoParameters(RecipeParameters):
    """Preparation parameters for Amazon-FMR/Ergo checkpoints on SM103."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    sm103_split_tier: bool = param(
        True,
        flag="--sm103-split-tier",
        group="sm103 parallax options",
        scope=ParameterScope.DEPLOYMENT,
        help="split up_proj and neuron-major sparse ReLU2 down_proj across HBM and Grace without a dynamic mover",
    )
    sm103_split_scale_max_clamp_delta: int | None = param(
        None,
        flag="--sm103-split-scale-max-clamp-delta",
        group="sm103 parallax options",
        scope=ParameterScope.TARGET_WEIGHT,
        value_type=int,
        min_value=0,
        default_label=str(DEFAULT_SPLIT_SCALE_MAX_CLAMP_DELTA),
        help=(
            "maximum UE8M0 exponent step (+1 = 2x scale) allowed when packing split-tier down_proj "
            "scales into 4-bit deltas; 0 enforces strictly lossless packing, 1 allows bounded outlier "
            "clamping for Amazon-FMR/Ergo rev 5700ec7df58ec686f71aff5705e640c03aa530f9"
        ),
    )
    sm103_split_scale_max_clamped_scales: int | None = param(
        None,
        flag="--sm103-split-scale-max-clamped-scales",
        group="sm103 parallax options",
        scope=ParameterScope.TARGET_WEIGHT,
        value_type=int,
        min_value=0,
        default_label=str(DEFAULT_SPLIT_SCALE_MAX_CLAMPED_SCALES),
        help=(
            "maximum cumulative clamped down_proj UE8M0 scales permitted across all routed layers "
            "in split-tier mode (default 8; raises ValueError if exceeded)"
        ),
    )
    sm103_hbm_experts: int = param(
        190,
        flag="--sm103-hbm-experts",
        group="sm103 parallax options",
        scope=ParameterScope.DEPLOYMENT,
        help="number of active HBM expert slots (up_proj in split-tier mode) per MoE layer (default 190)",
    )
    sm103_hbm_down_experts: int = param(
        8,
        flag="--sm103-hbm-down-experts",
        group="sm103 parallax options",
        scope=ParameterScope.DEPLOYMENT,
        help="number of hottest experts whose neuron-major down_proj stays in HBM in split-tier mode (default 8)",
    )
    sm103_dynamic_cache_experts: int = param(
        54,
        flag="--sm103-dynamic-cache-experts",
        group="sm103 parallax options",
        scope=ParameterScope.DEPLOYMENT,
        help="number of dynamic HBM cache slots shared by Grace-resident experts per layer when split-tier is off (default 54)",
    )
    sm103_host_lane_clusters: int = param(
        6,
        flag="--sm103-host-lane-clusters",
        group="sm103 parallax options",
        scope=ParameterScope.DEPLOYMENT,
        help="dedicated MegaMoE CTA clusters for Grace C2C host-resident expert loads (default 6)",
    )
    sm103_inline_csf: bool = param(
        False,
        flag="--sm103-inline-csf",
        group="sm103 parallax options",
        scope=ParameterScope.TARGET_WEIGHT,
        help="compress native UE8M0 expert scales into inline 1-bit CSF packets in HBM (default False; uses native UTCCP scales)",
    )
    sm103_host_embed_tokens: bool = param(
        True,
        flag="--sm103-host-embed-tokens",
        group="sm103 parallax options",
        scope=ParameterScope.DEPLOYMENT,
        help="place BF16 tok_embeddings.weight (4 GiB) in Grace mapped HOST_NUMA memory",
    )
    sm103_online_mxfp8: bool = param(
        True,
        flag="--sm103-online-mxfp8",
        group="sm103 parallax options",
        scope=ParameterScope.TARGET_WEIGHT,
        help="quantize BF16 dense, attention, and draft projections to SM103 MXFP8 at load time",
    )
    sm103_nvfp4_shared: bool = param(
        True,
        flag="--sm103-nvfp4-shared",
        group="sm103 parallax options",
        scope=ParameterScope.TARGET_WEIGHT,
        help="quantize shared ReLU2 expert projections to SM103 NVFP4 in split-tier mode",
    )
    sm103_nvfp4_dspark_mlp: bool = param(
        False,
        flag="--sm103-nvfp4-dspark-mlp",
        group="sm103 parallax options",
        scope=ParameterScope.DRAFT_WEIGHT,
        help="quantize Ergo-dspark draft MLP projections to SM103 NVFP4 (default False; keeps MXFP8 for high draft acceptance)",
    )
    sm103_stream_overlap: bool = param(
        True,
        flag="--sm103-stream-overlap",
        group="sm103 parallax options",
        scope=ParameterScope.DEPLOYMENT,
        help="overlap the shared ReLU2 expert on an auxiliary CUDA stream alongside routed MegaMoE",
    )
    sm103_config: str | None = param(
        None,
        flag="--sm103-config",
        group="sm103 parallax options",
        scope=ParameterScope.DEPLOYMENT,
        help="optional JSON file specifying explicit per-layer SM103 placements and mover tuning",
    )
    draft_checkpoint: str | None = param(
        None,
        flag="--draft-checkpoint",
        group="speculation options",
        scope=ParameterScope.DRAFT_WEIGHT,
        help="local path to Amazon-FMR/Ergo-dspark draft checkpoint",
    )


def _resolve_draft_checkpoint(snapshot: str | Path, plan) -> str | None:
    if plan.speculation is None:
        return None
    params = getattr(plan, "parameters", None)
    explicit = getattr(params, "draft_checkpoint", None)
    if explicit:
        return str(Path(explicit).resolve())
    local = Path(snapshot) / DSPARK_DIRECTORY
    if (local / "config.json").is_file():
        return str(local)
    sibling = Path(snapshot).resolve().parent / "Ergo-dspark"
    if (sibling / "config.json").is_file():
        return str(sibling)
    from huggingface_hub import snapshot_download

    return str(
        snapshot_download(
            DSPARK_REPOSITORY,
            cache_dir=plan.hub_cache,
            allow_patterns=("config.json", "model.safetensors"),
        )
    )


def _load_sm103_config(
    sm103_path: str | Path,
    params: ErgoParameters | None,
    *,
    context: int | None = None,
):
    """Load an explicit SM103 JSON config, applying plan context and split-scale clamp overrides."""
    import json
    from dataclasses import replace

    from .config import ErgoSM103Config

    path = Path(sm103_path).resolve(strict=True)
    raw = json.loads(path.read_text())
    sm103 = ErgoSM103Config.from_dict(raw)
    updates = {}
    if context is not None and sm103.context != context:
        updates["context"] = context
    if params is not None and sm103.split_tier:
        if params.sm103_split_scale_max_clamp_delta is not None:
            next_delta = params.sm103_split_scale_max_clamp_delta
        elif "split_scale_max_clamp_delta" in raw:
            next_delta = sm103.split_scale_max_clamp_delta
        else:
            next_delta = DEFAULT_SPLIT_SCALE_MAX_CLAMP_DELTA

        if params.sm103_split_scale_max_clamped_scales is not None:
            next_count = params.sm103_split_scale_max_clamped_scales
        elif "split_scale_max_clamped_scales" in raw:
            next_count = sm103.split_scale_max_clamped_scales
        else:
            next_count = DEFAULT_SPLIT_SCALE_MAX_CLAMPED_SCALES

        if next_delta != sm103.split_scale_max_clamp_delta:
            updates["split_scale_max_clamp_delta"] = next_delta
        if next_count != sm103.split_scale_max_clamped_scales:
            updates["split_scale_max_clamped_scales"] = next_count
    return replace(sm103, **updates) if updates else sm103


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
    """Prepare Ergo for TP1 SM103 Parallax execution."""
    if plan.world_size != 1 or ranks is not None:
        raise ValueError("Ergo SM103 Parallax preparation currently supports single-GPU TP1 on SM103")
    from .bootstrap import PreparationConfig, prepare as prepare_model

    params = getattr(plan, "parameters", None)
    sm103_path = getattr(params, "sm103_config", None)
    sm103 = (
        _load_sm103_config(sm103_path, params, context=getattr(plan, "context", None))
        if sm103_path
        else None
    )
    draft_checkpoint = _resolve_draft_checkpoint(snapshot, plan)

    config = PreparationConfig(
        **common_preparation_kwargs(
            plan,
            compile_forwards=compile_forwards,
            kernel_cache=kernel_cache,
            retain_graphs=retain_graphs,
        ),
        devices=(0,),
        sm103=sm103,
        draft_checkpoint=draft_checkpoint,
    )
    return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


# 16 global layers * 2 (K,V) * 128 tokens * 8 kv_heads * 128 head_dim * 1B FP8 = 4.00 MiB/page.
_GLOBAL_PAGE_BYTES = 16 * 2 * PAGE_TOKENS * 8 * 128
# Plus 5 paged BF16 Ergo-dspark draft layers * 2 * 128 * 8 * 128 * 2B (+2.50 MiB/page) = 6.50 MiB/page.
_DSPARK_PAGE_BYTES = _GLOBAL_PAGE_BYTES + 5 * 2 * PAGE_TOKENS * 8 * 128 * 2
# 48 local W=512 layers (48 MiB) + 16 global partial-page tails (4 MiB) + metadata -> 52.5 MiB.
_PLAIN_ROW_BYTES = 55_050_240
# 48 local W=512 layers (48 MiB) + 16 global FP8 + 5 draft BF16 partial tails (6.5 MiB) + metadata -> 55.0 MiB.
_DSPARK_ROW_BYTES = 57_671_680

_CHECKPOINTS = (
    Checkpoint(
        alias="ergo-parallax",
        repository="Amazon-FMR/Ergo",
        revision="5700ec7df58ec686f71aff5705e640c03aa530f9",
        architecture="ErgoForCausalLM",
        stored_bytes=626_096_000_000,
        device_bytes=215_000_000_000,
        draft_bytes=3_500_000_000,
        expansion_bytes=4 << 30,
    ),
)

_DEFAULT_PARAMETERS = ErgoParameters(
    max_concurrency=8,
    max_concurrency_limit=64,
    prefill_chunk=4096,
    speculation=SpeculationParameters(
        draft_tokens=7,
        max_draft_tokens=7,
        token_capacity=64,
        packed_verification=True,
        draft_prefix_selection="gpu",
        graph_budget=64,
    ),
    prompt_logprobs=PromptLogprobsParameters(),
)
RECIPE = Recipe(
    name="ergo_parallax",
    served_model_name="Amazon-Ergo",
    sampling_defaults=SamplingDefaults(temperature=1.0, top_p=0.99, top_k=-1),
    prepare=prepare,
    usage=usage,
    checkpoints=_CHECKPOINTS,
    context=1_048_576,
    page_tokens=PAGE_TOKENS,
    verification_rows=0,
    parameters=_DEFAULT_PARAMETERS,
    ranks=MappingProxyType({1: RankCosts(_DSPARK_ROW_BYTES, _DSPARK_PAGE_BYTES, 4 << 30)}),
    plain_ranks=MappingProxyType({1: RankCosts(_PLAIN_ROW_BYTES, _GLOBAL_PAGE_BYTES, 4 << 30)}),
)

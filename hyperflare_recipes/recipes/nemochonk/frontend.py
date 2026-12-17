# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Helios frontend settings and runtime asset declarations for NemoChonk."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

from .config import VOCAB_SIZE
from .tokenizer import NUM_SPECIAL_TOKENS, load_tekken, validate_tekken_metadata

CHAT_TEMPLATE_PATH = (
    Path(__file__).with_name("assets").joinpath("chat_template.jinja").resolve()
)
EOS_TOKEN_ID = 2
_STANDARD_SPECIAL_TOKENS = frozenset({"<unk>", "<s>", "</s>", "<pad>"})


def prepare_frontend(snapshot: str | Path) -> dict[str, Any]:
    """Validate ``tekken.json`` and return Helios ``FrontendSettings`` metadata.

    NemoChonk checkpoints distribute tokenizer definitions in ``tekken.json``
    rather than ``tokenizer_config.json``, so frontend tokenizer settings are
    derived directly from validated Tekken v15 control tokens.
    """
    data = load_tekken(snapshot)
    _, _, _, ordered_special = validate_tekken_metadata(
        data,
        expected_vocab_size=VOCAB_SIZE,
        expected_num_special=NUM_SPECIAL_TOKENS,
    )
    additional = [
        token_str
        for _, token_str in ordered_special
        if token_str not in _STANDARD_SPECIAL_TOKENS
        and not token_str.startswith("<SPECIAL_")
    ]
    return {
        "tokenizer": {
            "bos_token": "<s>",
            "eos_token": "</s>",
            "unk_token": "<unk>",
            "pad_token": "<pad>",
            "additional_special_tokens": {"values": additional},
        },
        "eos_token_ids": [EOS_TOKEN_ID],
    }


def runtime_assets(
    tokenizer: Tokenizer,
    *,
    template: str | Path | None = None,
) -> dict[str, dict[str, str]]:
    """Return runtime asset descriptors for the converted tokenizer and v15 template."""
    template_path = (
        CHAT_TEMPLATE_PATH if template is None else Path(template).resolve()
    )
    return {
        "tokenizer": {"text": tokenizer.to_str()},
        "chat_template": {"path": str(template_path)},
    }

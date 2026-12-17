# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline Tekken v15 to Hugging Face ``tokenizer.json`` converter for Mistral 5."""

from __future__ import annotations

import base64
from collections.abc import Mapping
import json
from pathlib import Path
from typing import Any

import regex as re
from tokenizers import AddedToken, Regex, Tokenizer, decoders, pre_tokenizers, processors
from tokenizers.models import BPE

from hyperflare_recipes.components.frontend_assets import verified_file_asset, verified_text_asset


def _bytes_to_unicode() -> dict[int, str]:
    """Return the canonical GPT-2 invertible bijection from bytes 0..255 to Unicode."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    offset = 0
    for byte in range(256):
        if byte not in bs:
            bs.append(byte)
            cs.append(256 + offset)
            offset += 1
    return {byte: chr(code) for byte, code in zip(bs, cs, strict=True)}


_BYTE_ENCODER: dict[int, str] = _bytes_to_unicode()


def _encode_token_bytes(raw: bytes) -> str:
    return "".join(_BYTE_ENCODER[b] for b in raw)


def _resolve_tekken_path(snapshot: str | Path) -> Path:
    path = Path(snapshot)
    return path / "tekken.json" if path.is_dir() else path


def _load_tekken_payload(snapshot: str | Path) -> dict[str, Any]:
    tekken_path = _resolve_tekken_path(snapshot)
    data = json.loads(tekken_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{tekken_path}: expected a JSON object")
    for key in ("config", "vocab", "special_tokens"):
        if key not in data:
            raise ValueError(f"{tekken_path}: missing required key {key!r}")
    return data


def _parse_tekken_tables(
    data: Mapping[str, Any],
) -> tuple[str, int, int, list[dict[str, Any]], dict[bytes, int]]:
    cfg = data["config"]
    pattern = cfg.get("pattern")
    if not isinstance(pattern, str) or not pattern:
        raise ValueError("Tekken config requires a nonempty regex pattern")
    vocab_size = int(cfg["default_vocab_size"])
    num_special = int(cfg["default_num_special_tokens"])
    special_tokens = list(data["special_tokens"])
    if len(special_tokens) != num_special:
        raise ValueError(
            f"Tekken special_tokens count {len(special_tokens)} differs from default_num_special_tokens={num_special}"
        )
    special_tokens.sort(key=lambda entry: int(entry["rank"]))
    seen_special: set[str] = set()
    for expected_rank, entry in enumerate(special_tokens):
        rank = int(entry["rank"])
        token_str = entry.get("token_str")
        if rank != expected_rank or not isinstance(token_str, str) or not token_str:
            raise ValueError(f"Invalid or non-contiguous Tekken special token entry: {entry!r}")
        if token_str in seen_special:
            raise ValueError(f"Duplicate Tekken special token {token_str!r}")
        seen_special.add(token_str)

    raw_vocab = data["vocab"]
    expected_bpe = vocab_size - num_special
    if len(raw_vocab) != expected_bpe:
        raise ValueError(
            f"Tekken vocab count {len(raw_vocab)} differs from vocab_size - num_special ({expected_bpe})"
        )
    bpe_ranks: dict[bytes, int] = {}
    for expected_rank, entry in enumerate(raw_vocab):
        rank = int(entry["rank"])
        if rank != expected_rank:
            raise ValueError(f"Tekken BPE vocabulary ranks must be contiguous; expected {expected_rank}, got {rank}")
        token_bytes = base64.b64decode(entry["token_bytes"], validate=True)
        if token_bytes in bpe_ranks:
            raise ValueError(f"Duplicate Tekken BPE byte sequence at rank {rank}")
        if rank < 256 and token_bytes != bytes([rank]):
            raise ValueError(f"Tekken base byte rank {rank} must map to byte 0x{rank:02x}")
        bpe_ranks[token_bytes] = rank
    return pattern, vocab_size, num_special, special_tokens, bpe_ranks


def build_tokenizer_config(
    data: Mapping[str, Any],
    *,
    model_max_length: int = 1048576,
) -> dict[str, Any]:
    """Build a Hugging Face ``tokenizer_config.json`` dictionary for Tekken v15."""
    _, _, _, special_tokens, _ = _parse_tekken_tables(data)
    added_tokens_decoder: dict[str, dict[str, Any]] = {}
    for entry in special_tokens:
        rank = int(entry["rank"])
        added_tokens_decoder[str(rank)] = {
            "content": entry["token_str"],
            "lstrip": False,
            "normalized": False,
            "rstrip": False,
            "single_word": False,
            "special": bool(entry.get("is_control", True)),
        }
    return {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "bos_token": special_tokens[1]["token_str"],
        "eos_token": special_tokens[2]["token_str"],
        "unk_token": special_tokens[0]["token_str"],
        "pad_token": special_tokens[11]["token_str"],
        "add_bos_token": False,
        "add_eos_token": False,
        "add_prefix_space": False,
        "clean_up_tokenization_spaces": False,
        "model_max_length": int(model_max_length),
        "tekken_version": data["config"].get("version"),
        "added_tokens_decoder": added_tokens_decoder,
    }


def convert_with_config(
    snapshot: str | Path,
    *,
    model_max_length: int = 1048576,
) -> tuple[Tokenizer, dict[str, Any]]:
    """Convert Mistral 5 ``tekken.json`` into a native Hugging Face ``Tokenizer`` and config dict.

    Special tokens retain IDs ``0..num_special-1`` and Tekken BPE ranks map to
    IDs ``num_special..vocab_size-1``. Control tokens set ``special=True`` while
    non-control markers (``[THINK]`` and ``[/THINK]``) set ``special=False`` so
    ``decode(..., skip_special_tokens=True)`` strips control tokens while
    preserving reasoning delimiters.
    """
    data = _load_tekken_payload(snapshot)
    pattern, vocab_size, num_special, special_tokens, bpe_ranks = _parse_tekken_tables(data)

    vocab: dict[str, int] = {}
    for entry in special_tokens:
        vocab[entry["token_str"]] = int(entry["rank"])

    merges_ranked: list[tuple[bytes, bytes, int]] = []
    for raw_bytes, rank in bpe_ranks.items():
        encoded = _encode_token_bytes(raw_bytes)
        if encoded in vocab:
            raise ValueError(f"Tekken BPE token {encoded!r} collides with special token ID {vocab[encoded]}")
        vocab[encoded] = rank + num_special
        if len(raw_bytes) == 1:
            continue
        local_splits: list[tuple[bytes, bytes, int]] = []
        for split in range(1, len(raw_bytes)):
            left, right = raw_bytes[:split], raw_bytes[split:]
            if left in bpe_ranks and right in bpe_ranks:
                local_splits.append((left, right, rank))
        local_splits.sort(key=lambda item: (bpe_ranks[item[0]], bpe_ranks[item[1]]))
        merges_ranked.extend(local_splits)

    merges_ranked.sort(key=lambda item: item[2])
    merges = [(_encode_token_bytes(left), _encode_token_bytes(right)) for left, right, _ in merges_ranked]

    tokenizer = Tokenizer(BPE(vocab, merges, fuse_unk=False, ignore_merges=True))
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pattern), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)
    tokenizer.add_tokens(
        [
            AddedToken(
                entry["token_str"],
                normalized=False,
                special=bool(entry.get("is_control", True)),
            )
            for entry in special_tokens
        ]
    )

    if tokenizer.get_vocab_size(with_added_tokens=True) != vocab_size:
        raise ValueError(
            f"Converted Mistral 5 tokenizer vocab size {tokenizer.get_vocab_size(with_added_tokens=True)} "
            f"differs from expected {vocab_size}"
        )
    for entry in special_tokens:
        rank = int(entry["rank"])
        if tokenizer.token_to_id(entry["token_str"]) != rank:
            raise ValueError(f"Converted Mistral 5 tokenizer failed to preserve special token ID {rank}")
    for byte in range(256):
        encoded_byte = _BYTE_ENCODER[byte]
        if tokenizer.token_to_id(encoded_byte) != num_special + byte:
            raise ValueError(f"Converted Mistral 5 tokenizer failed to preserve raw byte token ID {num_special + byte}")

    return tokenizer, build_tokenizer_config(data, model_max_length=model_max_length)


def convert(snapshot: str | Path) -> Tokenizer:
    """Convert Mistral 5 ``tekken.json`` into a native Hugging Face ``Tokenizer``."""
    tokenizer, _ = convert_with_config(snapshot)
    return tokenizer


def write_hf_tokenizer(
    snapshot: str | Path,
    output_dir: str | Path,
    *,
    model_max_length: int = 1048576,
) -> tuple[Path, Path]:
    """Write ``tokenizer.json`` and ``tokenizer_config.json`` into ``output_dir``."""
    tokenizer, config = convert_with_config(snapshot, model_max_length=model_max_length)
    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=True)
    tok_path = dest / "tokenizer.json"
    cfg_path = dest / "tokenizer_config.json"
    tok_path.write_text(tokenizer.to_str(pretty=False), encoding="utf-8")
    cfg_path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return tok_path, cfg_path


def runtime_assets(
    tokenizer: Tokenizer,
    *,
    template: str | Path | None = None,
    tokenizer_config: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, str]]:
    """Describe verified inline tokenizer assets and optional chat template for Helios."""
    assets: dict[str, dict[str, str]] = {
        "tokenizer": verified_text_asset(tokenizer.to_str(pretty=False)),
    }
    if tokenizer_config is not None:
        assets["tokenizer_config"] = verified_text_asset(
            json.dumps(dict(tokenizer_config), indent=2, ensure_ascii=False) + "\n"
        )
    if template is not None:
        assets["chat_template"] = verified_file_asset(Path(template))
    return assets


class TekkenOracle:
    """Direct Python Tekken BPE encoder/decoder built from ``tekken.json``."""

    def __init__(self, snapshot: str | Path) -> None:
        data = _load_tekken_payload(snapshot)
        pattern, vocab_size, num_special, special_tokens, bpe_ranks = _parse_tekken_tables(data)
        self.vocab_size = vocab_size
        self.num_special = num_special
        self.pattern = re.compile(pattern)
        self.bpe_ranks = bpe_ranks
        self.special_to_id: dict[str, int] = {entry["token_str"]: int(entry["rank"]) for entry in special_tokens}
        self.id_to_special: dict[int, str] = {int(entry["rank"]): entry["token_str"] for entry in special_tokens}
        self.id_is_control: dict[int, bool] = {
            int(entry["rank"]): bool(entry.get("is_control", True)) for entry in special_tokens
        }
        self.id_to_bytes: dict[int, bytes] = {rank + num_special: raw for raw, rank in bpe_ranks.items()}
        # Longest-first alternation matches Tekken's special-token splitting semantics.
        ordered_specials = sorted(self.special_to_id.keys(), key=len, reverse=True)
        self._special_regex = re.compile("|".join(re.escape(tok) for tok in ordered_specials))

    def _bpe_encode_bytes(self, piece: bytes) -> list[int]:
        if piece in self.bpe_ranks:
            return [self.bpe_ranks[piece] + self.num_special]
        parts = [bytes([b]) for b in piece]
        while len(parts) >= 2:
            best_rank: int | None = None
            best_idx = -1
            for i in range(len(parts) - 1):
                merged = parts[i] + parts[i + 1]
                rank = self.bpe_ranks.get(merged)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_idx = i
            if best_rank is None:
                break
            parts[best_idx : best_idx + 2] = [parts[best_idx] + parts[best_idx + 1]]
        return [self.bpe_ranks[p] + self.num_special for p in parts]

    def encode(self, text: str, *, allow_special: bool = True) -> list[int]:
        if not text:
            return []
        ids: list[int] = []
        pos = 0
        if allow_special:
            for match in self._special_regex.finditer(text):
                if match.start() > pos:
                    for piece in self.pattern.findall(text[pos : match.start()]):
                        ids.extend(self._bpe_encode_bytes(piece.encode("utf-8")))
                ids.append(self.special_to_id[match.group(0)])
                pos = match.end()
        if pos < len(text):
            for piece in self.pattern.findall(text[pos:]):
                ids.extend(self._bpe_encode_bytes(piece.encode("utf-8")))
        return ids

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool = False) -> str:
        out: list[str] = []
        byte_buf = bytearray()

        def flush() -> None:
            if byte_buf:
                out.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for token_id in token_ids:
            if token_id < self.num_special:
                flush()
                if not skip_special_tokens or not self.id_is_control[token_id]:
                    out.append(self.id_to_special[token_id])
            else:
                byte_buf.extend(self.id_to_bytes[token_id])
        flush()
        return "".join(out)

"""Phase 2 tests: Lossless Byte-Level BPE, S1 (Frozen LLM + AC), and S2 (LLM + LoRA + AC)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch

from betterzip.codecs.s1_llm_ac import (
    S1LlmAcCodec,
    decode_ids_to_raw_bytes,
    encode_raw_bytes_to_ids,
)
from betterzip.codecs.s2_lora_ac import S2LoraAcCodec
from betterzip.core.archive import sha256_bytes


@pytest.fixture(scope="module")
def qwen_pair():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for fast Qwen2.5-Coder phase 2 tests")
    return S1LlmAcCodec.load_model_and_tokenizer(S1LlmAcCodec.DEFAULT_MODEL, "cuda")


def test_byte_level_bpe_bijection(qwen_pair) -> None:
    _, tok = qwen_pair
    all_bytes = bytes(range(256))
    rand_bytes = os.urandom(4096)
    exe_head = Path(sys.executable).read_bytes()[:8192]
    code_sample = (Path(__file__).read_bytes() * 4)[:4096]

    for payload in (b"", all_bytes, rand_bytes, exe_head, code_sample):
        ids = encode_raw_bytes_to_ids(tok, payload)
        rec = decode_ids_to_raw_bytes(tok, ids)
        assert rec == payload


def test_s1_roundtrip_text_and_binary(tmp_path: Path, qwen_pair) -> None:
    model, tok = qwen_pair
    s1 = S1LlmAcCodec()

    # 8KB Python text
    text_data = (Path(__file__).resolve().parents[1] / "src" / "betterzip" / "datasets" / "builder.py").read_bytes()[:8192]
    arc_txt = tmp_path / "s1_text.bzip"
    stats_txt = s1.compress_to_archive(
        text_data,
        arc_txt,
        device="cuda",
        block_tokens=256,
        batch_size=8,
        model=model,
        tokenizer=tok,
    )
    assert stats_txt["archive_bytes"] < len(text_data)
    rec_txt = s1.decompress_from_archive(arc_txt, device="cuda", model=model, tokenizer=tok)
    assert sha256_bytes(rec_txt) == sha256_bytes(text_data)

    # 8KB PE binary bytes (tail across blocks)
    bin_data = Path(sys.executable).read_bytes()[:8192]
    arc_bin = tmp_path / "s1_bin.bzip"
    s1.compress_to_archive(
        bin_data,
        arc_bin,
        device="cuda",
        block_tokens=256,
        batch_size=8,
        model=model,
        tokenizer=tok,
    )
    rec_bin = s1.decompress_from_archive(arc_bin, device="cuda", model=model, tokenizer=tok)
    assert sha256_bytes(rec_bin) == sha256_bytes(bin_data)


def test_s2_lora_roundtrip_and_mdl_breakdown(tmp_path: Path, qwen_pair) -> None:
    model, tok = qwen_pair
    s2 = S2LoraAcCodec()

    src_sample = (Path(__file__).resolve().parents[1] / "src" / "betterzip" / "preprocessors" / "pe_bcj.py").read_bytes()
    text_data = (src_sample * 2)[:16384]
    arc_txt = tmp_path / "s2_text.bzip"
    stats = s2.compress_to_archive(
        text_data,
        arc_txt,
        device="cuda",
        block_tokens=256,
        batch_size=8,
        lora_rank=4,
        lora_steps=12,
        model=model,
        tokenizer=tok,
    )
    assert stats["weights_bytes"] > 0
    assert stats["bitstream_bytes"] > 0
    rec_txt = s2.decompress_from_archive(arc_txt, device="cuda", model=model, tokenizer=tok)
    assert sha256_bytes(rec_txt) == sha256_bytes(text_data)

    # Also binary slice
    bin_data = Path(sys.executable).read_bytes()[:8192]
    arc_bin = tmp_path / "s2_bin.bzip"
    s2.compress_to_archive(
        bin_data,
        arc_bin,
        device="cuda",
        block_tokens=256,
        batch_size=8,
        lora_rank=4,
        lora_steps=8,
        model=model,
        tokenizer=tok,
    )
    rec_bin = s2.decompress_from_archive(arc_bin, device="cuda", model=model, tokenizer=tok)
    assert sha256_bytes(rec_bin) == sha256_bytes(bin_data)

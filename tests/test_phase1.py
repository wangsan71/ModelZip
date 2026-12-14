"""Phase 1 unit & roundtrip verification tests."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from betterzip.codecs.baselines import Lzma2Codec, ZstdCodec
from betterzip.core.archive import (
    ArchiveHeader,
    BlockRecord,
    read_archive,
    read_archive_header,
    sha256_bytes,
    write_archive,
)
from betterzip.core.checkpoint import CheckpointManager
from betterzip.core.determinism import configure_determinism, stable_probs_from_logits
from betterzip.core.entropy import (
    RangeCoderDecoder,
    RangeCoderEncoder,
    decode_static_bytes,
    decode_symbols,
    encode_static_bytes,
    encode_symbols,
)
from betterzip.core.openvino_backend import OpenVINOStaticRunner, available_devices
from betterzip.datasets.builder import build_arenas
from betterzip.preprocessors import get_preprocessor
from betterzip.preprocessors.media_pack import pack_rgb_sequence, unpack_rgb_sequence
from betterzip.preprocessors.pe_bcj import PeBcjPreprocessor, bcj_x86_decode, bcj_x86_encode


def test_range_coder_small_and_large_vocab() -> None:
    rng = np.random.default_rng(123)
    for vocab in (256, 151936):
        n = 32 if vocab > 1000 else 256
        logits = rng.normal(0, 2.0, size=(n, vocab)).astype(np.float32)
        probs = stable_probs_from_logits(logits, min_prob=1e-7)
        assert probs.dtype == np.float64
        assert np.allclose(probs.sum(axis=-1), 1.0, atol=1e-9)

        syms = rng.integers(0, vocab, size=n, dtype=np.int32)
        blob = encode_symbols(syms, probs)
        decoded = decode_symbols(blob, probs)
        assert decoded.tolist() == syms.tolist()

    # Step-by-step streaming check
    p1 = stable_probs_from_logits(np.array([2.0, 0.5, -1.0, 0.0]), min_prob=1e-6)
    p2 = stable_probs_from_logits(np.array([-1.0, 3.0, 0.0, 0.5]), min_prob=1e-6)
    enc = RangeCoderEncoder()
    enc.encode_step(0, p1)
    enc.encode_step(1, p2)
    enc.encode_step(2, p1)
    stream = enc.finish()

    dec = RangeCoderDecoder(stream)
    assert [dec.decode_step(p1), dec.decode_step(p2), dec.decode_step(p1)] == [0, 1, 2]


def test_static_bytes_roundtrip() -> None:
    data = (b"BetterZip residual check 0123456789\x00\xff" * 200)
    blob = encode_static_bytes(data)
    assert len(blob) < len(data)
    out = decode_static_bytes(blob, len(data))
    assert out == data
    assert decode_static_bytes(encode_static_bytes(b""), 0) == b""


def test_archive_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    b0 = b"hello world" * 10
    b1 = os.urandom(1024)
    full = b0 + b1
    weights = b"\x01\x02\x03\x04" * 32
    header = ArchiveHeader(
        codec="test",
        preprocess="none",
        orig_size=len(full),
        orig_sha256=sha256_bytes(full),
        base_model="none",
        base_model_bytes=0,
        backend_device="cpu",
        params={"k": 1},
        preprocess_meta={},
        weights_blob_len=len(weights),
        blocks=[],
    )
    arc_path = tmp_path / "sample.bzip"
    total_sz = write_archive(arc_path, header, [b0, b1], weights_blob=weights)
    assert total_sz == arc_path.stat().st_size

    hdr2 = read_archive_header(arc_path)
    assert hdr2.orig_sha256 == sha256_bytes(full)
    hdr3, w_out, blks = read_archive(arc_path)
    assert hdr3.codec == "test"
    assert w_out == weights
    assert blks == [b0, b1]

    # Checkpoint simulated crash & resume
    ckpt_dir = tmp_path / "ckpt"
    cm1 = CheckpointManager(ckpt_dir)
    cm1.save_weights(weights)
    cm1.save_block(0, b0, {"raw_len": len(b0)})
    cm1.save_state({"step": 1})

    cm2 = CheckpointManager(ckpt_dir)
    assert cm2.has_block(0)
    assert not cm2.has_block(1)
    assert cm2.completed_indices() == [0]
    assert cm2.load_weights() == weights
    assert cm2.load_block(0)[0] == b0
    assert cm2.load_state() == {"step": 1}
    cm2.save_block(1, b1, {"raw_len": len(b1)})
    assert cm2.completed_indices() == [0, 1]
    cm2.cleanup()
    assert not ckpt_dir.exists()


def test_bcj_and_pe_preprocessor_real_windows_binaries() -> None:
    rng_bytes = os.urandom(8192)
    assert bcj_x86_decode(bcj_x86_encode(rng_bytes, 0x1000), 0x1000) == rng_bytes

    prep = PeBcjPreprocessor()
    # Test on real Python executable and dlls
    candidates = [Path(sys.executable)]
    dll_dir = Path(sys.base_prefix) / "DLLs"
    if dll_dir.exists():
        candidates.extend(sorted(dll_dir.glob("*.pyd"))[:2])

    for p in candidates:
        raw = p.read_bytes()
        fwd, meta = prep.forward(raw)
        assert len(fwd) == len(raw)
        inv = prep.inverse(fwd, meta)
        assert sha256_bytes(inv) == sha256_bytes(raw)


def test_media_pack_roundtrip() -> None:
    arr = np.random.default_rng(7).integers(0, 256, size=(4, 32, 40, 3), dtype=np.uint8)
    raw = pack_rgb_sequence(arr)
    arr2, info = unpack_rgb_sequence(raw)
    assert info["T"] == 4 and info["H"] == 32 and info["W"] == 40
    assert np.array_equal(arr, arr2)

    mp = get_preprocessor("media")
    fwd, meta = mp.forward(raw)
    assert len(fwd) == len(raw) - 24
    assert mp.inverse(fwd, meta) == raw


def test_openvino_cpu_and_npu_static_runner() -> None:
    devs = available_devices()
    assert "CPU" in devs

    class TinyMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 3))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

    configure_determinism(42)
    m = TinyMLP().eval()
    x_np = np.random.default_rng(9).normal(0, 1, size=(19, 8)).astype(np.float32)
    with torch.no_grad():
        ref = m(torch.from_numpy(x_np)).numpy()

    cpu_runner = OpenVINOStaticRunner(m, example_shape=(8, 8), device="cpu")
    out_cpu = cpu_runner.predict_batched(x_np)
    assert out_cpu.shape == (19, 3)
    assert np.allclose(out_cpu, ref, atol=1e-4)

    if "NPU" in devs:
        npu_runner = OpenVINOStaticRunner(m, example_shape=(8, 8), device="npu")
        out_npu = npu_runner.predict_batched(x_np)
        assert out_npu.shape == (19, 3)
        assert np.allclose(out_npu, ref, atol=2e-2)


def test_arenas_1mb_and_baselines_roundtrip(tmp_path: Path) -> None:
    arenas = build_arenas(tmp_path / "slice_1mb", size_mode="slice", slice_mb=1.0)
    assert len(arenas) == 4
    for name, info in arenas.items():
        data = Path(info.path).read_bytes()
        assert len(data) > 512 * 1024
        assert sha256_bytes(data) == info.sha256

        # Test Zstd & LZMA2 with default preprocessor and none
        for prep_name in ("none", info.preprocess_default):
            prep = get_preprocessor(prep_name)
            fwd, meta = prep.forward(data)

            z_blob = ZstdCodec.compress_bytes(fwd, level=19)
            z_rec = prep.inverse(ZstdCodec.decompress_bytes(z_blob), meta)
            assert sha256_bytes(z_rec) == info.sha256

            l_blob = Lzma2Codec.compress_bytes(fwd, preset=6)
            l_rec = prep.inverse(Lzma2Codec.decompress_bytes(l_blob), meta)
            assert sha256_bytes(l_rec) == info.sha256

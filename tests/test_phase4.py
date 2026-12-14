"""Phase 4 tests: S4 INR pure parameter restoration across CUDA, CPU, and Intel NPU."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from betterzip.codecs.s4_inr_param import S4InrParamCodec
from betterzip.core.archive import sha256_bytes
from betterzip.core.openvino_backend import available_devices
from betterzip.preprocessors.media_pack import pack_rgb_sequence


def _make_smooth_test_media() -> bytes:
    t_d, h_d, w_d = 4, 48, 64
    y = np.linspace(-1, 1, h_d, dtype=np.float32)[:, None]
    x = np.linspace(-1, 1, w_d, dtype=np.float32)[None, :]
    frames = []
    for t in range(t_d):
        ph = t * 0.4
        r = 0.5 + 0.4 * np.sin(2.0 * x + y + ph)
        g = 0.5 + 0.4 * np.cos(1.5 * x - 2.0 * y)
        b = 0.5 + 0.4 * np.sin(3.0 * y + 0.5 * x - ph)
        rgb = np.stack([r, g, b], axis=-1)
        frames.append(np.clip(rgb * 255.0, 0, 255).round().astype(np.uint8))
    return pack_rgb_sequence(np.stack(frames, axis=0))


def test_s4_media_roundtrip_cuda_cpu_npu(tmp_path: Path) -> None:
    s4 = S4InrParamCodec()
    raw = _make_smooth_test_media()
    preview_png = tmp_path / "preview.png"

    devices_to_test = ["cpu"]
    if torch.cuda.is_available():
        devices_to_test.append("cuda")
    if "NPU" in available_devices():
        devices_to_test.append("npu")

    for dev in devices_to_test:
        arc = tmp_path / f"s4_{dev}.bzip"
        stats = s4.compress_to_archive(
            raw,
            arc,
            device=dev,
            preset="tiny",
            preprocess_name="media",
            preview_out=preview_png if dev == devices_to_test[0] else None,
        )
        assert stats["psnr_db"] is not None and stats["psnr_db"] > 24.0
        assert stats["ssim"] is not None and stats["ssim"] > 0.80
        rec = s4.decompress_from_archive(arc, device=dev)
        assert sha256_bytes(rec) == sha256_bytes(raw)

    assert preview_png.exists() and preview_png.stat().st_size > 0


def test_s4_discrete_binary_roundtrip(tmp_path: Path) -> None:
    s4 = S4InrParamCodec()
    bin_data = Path(sys.executable).read_bytes()[:16384]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    arc = tmp_path / "s4_bin.bzip"
    stats = s4.compress_to_archive(bin_data, arc, device=dev, preset="tiny", preprocess_name="none")
    assert stats["weights_bytes"] > 0
    rec = s4.decompress_from_archive(arc, device=dev)
    assert sha256_bytes(rec) == sha256_bytes(bin_data)

"""Phase 3 tests: S3 zero-prior online adaptive 256-byte Transformer."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

from betterzip.codecs.s3_online_nncp import S3OnlineNncpCodec, benchmark_s3_openvino
from betterzip.core.archive import sha256_bytes
from betterzip.core.openvino_backend import available_devices


def test_s3_roundtrip_cpu_small(tmp_path: Path) -> None:
    s3 = S3OnlineNncpCodec()
    data = (Path(__file__).read_bytes() * 2)[:4096]
    arc = tmp_path / "s3_cpu.bzip"
    stats = s3.compress_to_archive(
        data,
        arc,
        device="cpu",
        preset="small",
        num_streams=8,
        micro_chunk=16,
    )
    assert stats["base_model_bytes"] == 0
    assert stats["archive_bytes"] < len(data)
    rec = s3.decompress_from_archive(arc, device="cpu")
    assert sha256_bytes(rec) == sha256_bytes(data)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_s3_roundtrip_cuda_exe_and_text_loss_decreases(tmp_path: Path) -> None:
    s3 = S3OnlineNncpCodec()

    # 32KB Python text
    src = (
        Path(__file__).resolve().parents[1] / "src" / "betterzip" / "datasets" / "builder.py"
    ).read_bytes()
    txt_data = (src * 3)[:32768]
    arc_txt = tmp_path / "s3_txt_cuda.bzip"
    stats_txt = s3.compress_to_archive(
        txt_data,
        arc_txt,
        device="cuda",
        preset="small",
        num_streams=16,
        micro_chunk=16,
    )
    assert stats_txt["last_loss"] < stats_txt["first_loss"]
    assert stats_txt["archive_bytes"] < len(txt_data)
    rec_txt = s3.decompress_from_archive(arc_txt, device="cuda")
    assert sha256_bytes(rec_txt) == sha256_bytes(txt_data)

    # 32KB real Windows PE binary
    bin_data = Path(sys.executable).read_bytes()[:32768]
    arc_bin = tmp_path / "s3_bin_cuda.bzip"
    s3.compress_to_archive(
        bin_data,
        arc_bin,
        device="cuda",
        preset="small",
        num_streams=16,
        micro_chunk=16,
    )
    rec_bin = s3.decompress_from_archive(arc_bin, device="cuda")
    assert sha256_bytes(rec_bin) == sha256_bytes(bin_data)


def test_s3_openvino_cpu_and_npu_probe() -> None:
    res_cpu = benchmark_s3_openvino(preset="small", device="cpu", batch_size=8)
    assert res_cpu["ok"] is True
    assert res_cpu["ms_per_batch"] > 0

    if "NPU" in available_devices():
        res_npu = benchmark_s3_openvino(preset="small", device="npu", batch_size=8)
        assert "ok" in res_npu

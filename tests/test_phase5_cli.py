"""Phase 5 CLI and report generation smoke tests."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from betterzip.benchmark.report import generate_reports
from betterzip.core.archive import sha256_bytes


def test_cli_help_and_compress_decompress_zstd(tmp_path: Path) -> None:
    py = sys.executable
    res_help = subprocess.run(
        [py, "-m", "betterzip.cli", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "prepare-data" in res_help.stdout
    assert "compress" in res_help.stdout
    assert "bench" in res_help.stdout

    src = tmp_path / "sample.py"
    payload = (Path(__file__).read_bytes() * 3)
    src.write_bytes(payload)
    arc = tmp_path / "sample.bzip"
    rec = tmp_path / "restored.py"

    subprocess.run(
        [py, "-m", "betterzip.cli", "compress", str(src), str(arc), "--codec", "zstd", "--preprocess", "none"],
        check=True,
    )
    subprocess.run(
        [py, "-m", "betterzip.cli", "decompress", str(arc), str(rec)],
        check=True,
    )
    assert sha256_bytes(rec.read_bytes()) == sha256_bytes(payload)


def test_report_generation_from_json(tmp_path: Path) -> None:
    sample = {
        "generated_at": "2026-12-15 00:00:00",
        "hardware": {"cuda_device": "RTX 4070 SUPER", "openvino_devices": ["CPU", "NPU"]},
        "config": {"model_name": "Qwen/Qwen2.5-Coder-0.5B"},
        "entries": [
            {
                "arena": "arena1_text_code",
                "suite": "neural_slice",
                "codec": "zstd",
                "preprocess": "none",
                "device": "cpu",
                "orig_bytes": 100000,
                "archive_bytes": 25000,
                "weights_bytes": 0,
                "bitstream_bytes": 25000,
                "base_model": "none",
                "base_model_bytes": 0,
                "standalone_total_bytes": 25000,
                "ratio": 4.0,
                "bits_per_byte": 2.0,
                "compress_s": 0.1,
                "decompress_s": 0.02,
                "compress_kbps": 1000.0,
                "decompress_kbps": 5000.0,
                "peak_vram_mb": 0.0,
                "sha256_ok": True,
                "psnr_db": None,
                "ssim": None,
                "preview_png": None,
                "notes": "",
            },
            {
                "arena": "arena4_raw_media",
                "suite": "cross_device",
                "codec": "s4",
                "preprocess": "media",
                "device": "npu",
                "orig_bytes": 100000,
                "archive_bytes": 50000,
                "weights_bytes": 20000,
                "bitstream_bytes": 30000,
                "base_model": "none",
                "base_model_bytes": 0,
                "standalone_total_bytes": 50000,
                "ratio": 2.0,
                "bits_per_byte": 4.0,
                "compress_s": 1.0,
                "decompress_s": 0.05,
                "compress_kbps": 100.0,
                "decompress_kbps": 2000.0,
                "peak_vram_mb": 10.0,
                "sha256_ok": True,
                "psnr_db": 32.5,
                "ssim": 0.94,
                "preview_png": None,
                "notes": "fourier",
            },
        ],
        "cross_device_probes": [
            {"model": "S3 ByteTransformer (small)", "device": "npu", "ok": True, "ms_per_batch": 12.3, "steps_per_s": 1300.0}
        ],
    }
    rj = tmp_path / "results.json"
    rj.write_text(json.dumps(sample), encoding="utf-8")
    paths = generate_reports(rj, tmp_path / "out")
    assert paths["markdown"].exists()
    assert paths["html"].exists()
    assert "Dashboard" in paths["html"].read_text(encoding="utf-8")

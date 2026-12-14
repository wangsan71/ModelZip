"""Unified SHA-256-verified benchmark suite for BetterZip across all 4 arenas and devices."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from betterzip.codecs.baselines import Lzma2Codec, ZstdCodec
from betterzip.codecs.s1_llm_ac import (
    S1LlmAcCodec,
    benchmark_openvino_lm_step,
)
from betterzip.codecs.s2_lora_ac import S2LoraAcCodec
from betterzip.codecs.s3_online_nncp import S3OnlineNncpCodec, benchmark_s3_openvino
from betterzip.codecs.s4_inr_param import S4InrParamCodec
from betterzip.core.archive import sha256_bytes
from betterzip.core.openvino_backend import available_devices
from betterzip.datasets.builder import ArenaInfo, build_arenas
from betterzip.preprocessors import get_preprocessor
from betterzip.preprocessors.media_pack import BZRAW_MAGIC, pack_rgb_sequence, unpack_rgb_sequence


@dataclass
class BenchEntry:
    """Single verified compression/decompression measurement."""

    arena: str
    suite: str  # "neural_slice" | "full_slice" | "ablation" | "cross_device"
    codec: str
    preprocess: str
    device: str
    orig_bytes: int
    archive_bytes: int
    weights_bytes: int
    bitstream_bytes: int
    base_model: str
    base_model_bytes: int
    standalone_total_bytes: int
    ratio: float
    bits_per_byte: float
    compress_s: float
    decompress_s: float
    compress_kbps: float
    decompress_kbps: float
    peak_vram_mb: float
    sha256_ok: bool
    psnr_db: float | None = None
    ssim: float | None = None
    preview_png: str | None = None
    notes: str = ""


def _slice_arena_bytes(raw: bytes, arena_name: str, max_bytes: int | None) -> bytes:
    """Slice arena data cleanly; for BZRAW media preserve valid BZRAW001 header & frame count."""
    if max_bytes is None or len(raw) <= max_bytes:
        return raw
    if raw[:8] == BZRAW_MAGIC:
        frames, info = unpack_rgb_sequence(raw)
        frame_bytes = info["H"] * info["W"] * info["C"]
        n_frames = max(1, (max_bytes - 24) // max(1, frame_bytes))
        n_frames = min(n_frames, frames.shape[0])
        return pack_rgb_sequence(frames[:n_frames])
    return raw[:max_bytes]


def _peak_vram_mb() -> float:
    if torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated() / (1024 * 1024))
    return 0.0


def _reset_vram_peak() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _bench_baseline(
    arena: str,
    suite: str,
    codec_name: str,
    prep_name: str,
    data: bytes,
) -> BenchEntry:
    prep = get_preprocessor(prep_name)
    t0 = time.perf_counter()
    fwd, meta = prep.forward(data)
    if codec_name == "zstd":
        blob = ZstdCodec.compress_bytes(fwd, level=19)
    elif codec_name == "lzma2":
        blob = Lzma2Codec.compress_bytes(fwd, preset=9)
    else:
        raise ValueError(codec_name)
    c_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    if codec_name == "zstd":
        rec_fwd = ZstdCodec.decompress_bytes(blob)
    else:
        rec_fwd = Lzma2Codec.decompress_bytes(blob)
    rec = prep.inverse(rec_fwd, meta)
    d_time = time.perf_counter() - t1

    ok = sha256_bytes(rec) == sha256_bytes(data)
    if not ok:
        raise RuntimeError(f"Baseline {codec_name} SHA-256 mismatch on {arena}")

    orig = len(data)
    arch = len(blob)
    return BenchEntry(
        arena=arena,
        suite=suite,
        codec=codec_name,
        preprocess=prep_name,
        device="cpu",
        orig_bytes=orig,
        archive_bytes=arch,
        weights_bytes=0,
        bitstream_bytes=arch,
        base_model="none",
        base_model_bytes=0,
        standalone_total_bytes=arch,
        ratio=orig / max(1, arch),
        bits_per_byte=(arch * 8.0) / max(1, orig),
        compress_s=c_time,
        decompress_s=d_time,
        compress_kbps=(orig / 1024.0) / max(1e-6, c_time),
        decompress_kbps=(orig / 1024.0) / max(1e-6, d_time),
        peak_vram_mb=0.0,
        sha256_ok=ok,
    )


def _bench_neural_codec(
    arena: str,
    suite: str,
    codec_name: str,
    prep_name: str,
    device: str,
    data: bytes,
    work_dir: Path,
    *,
    model_name: str = S1LlmAcCodec.DEFAULT_MODEL,
    s1_model=None,
    s1_tok=None,
    s1_batch_size: int = 32,
    s1_block_tokens: int = 512,
    s2_lora_rank: int = 8,
    s2_lora_steps: int = 40,
    s3_preset: str = "small",
    s3_streams: int = 16,
    s4_preset: str = "slice",
    preview_out: Path | None = None,
    ckpt_dir: Path | None = None,
) -> BenchEntry:
    arc_path = work_dir / f"{suite}_{arena}_{codec_name}_{prep_name}_{device}.bzip"
    orig_sha = sha256_bytes(data)
    _reset_vram_peak()

    t0 = time.perf_counter()
    if codec_name == "s1":
        codec = S1LlmAcCodec()
        stats = codec.compress_to_archive(
            data,
            arc_path,
            device=device,
            model_name=model_name,
            block_tokens=s1_block_tokens,
            batch_size=s1_batch_size,
            preprocess_name=prep_name,
            checkpoint_dir=ckpt_dir,
            model=s1_model,
            tokenizer=s1_tok,
        )
        t_comp = time.perf_counter() - t0
        t1 = time.perf_counter()
        rec = codec.decompress_from_archive(
            arc_path, device=device, model=s1_model, tokenizer=s1_tok
        )
        t_dec = time.perf_counter() - t1
        bm = model_name
    elif codec_name == "s2":
        codec = S2LoraAcCodec()
        stats = codec.compress_to_archive(
            data,
            arc_path,
            device=device,
            model_name=model_name,
            block_tokens=s1_block_tokens,
            batch_size=s1_batch_size,
            lora_rank=s2_lora_rank,
            lora_steps=s2_lora_steps,
            preprocess_name=prep_name,
            checkpoint_dir=ckpt_dir,
            model=s1_model,
            tokenizer=s1_tok,
        )
        t_comp = time.perf_counter() - t0
        t1 = time.perf_counter()
        rec = codec.decompress_from_archive(
            arc_path, device=device, model=s1_model, tokenizer=s1_tok
        )
        t_dec = time.perf_counter() - t1
        bm = model_name
    elif codec_name == "s3":
        codec = S3OnlineNncpCodec()
        stats = codec.compress_to_archive(
            data,
            arc_path,
            device=device,
            preset=s3_preset,
            num_streams=s3_streams,
            micro_chunk=16,
            preprocess_name=prep_name,
            checkpoint_dir=ckpt_dir,
        )
        t_comp = time.perf_counter() - t0
        t1 = time.perf_counter()
        rec = codec.decompress_from_archive(arc_path, device=device)
        t_dec = time.perf_counter() - t1
        bm = "none"
    elif codec_name == "s4":
        codec = S4InrParamCodec()
        stats = codec.compress_to_archive(
            data,
            arc_path,
            device=device,
            preset=s4_preset,
            preprocess_name=prep_name,
            preview_out=preview_out,
        )
        t_comp = time.perf_counter() - t0
        t1 = time.perf_counter()
        rec = codec.decompress_from_archive(arc_path, device=device)
        t_dec = time.perf_counter() - t1
        bm = "none"
    else:
        raise ValueError(f"Unknown neural codec: {codec_name!r}")

    ok = sha256_bytes(rec) == orig_sha
    if not ok:
        raise RuntimeError(f"Codec {codec_name} SHA-256 mismatch on {arena}")

    orig = len(data)
    arch = int(stats["archive_bytes"])
    bm_bytes = int(stats.get("base_model_bytes", 0))
    return BenchEntry(
        arena=arena,
        suite=suite,
        codec=codec_name,
        preprocess=prep_name,
        device=device,
        orig_bytes=orig,
        archive_bytes=arch,
        weights_bytes=int(stats.get("weights_bytes", 0)),
        bitstream_bytes=int(stats.get("bitstream_bytes", arch)),
        base_model=bm,
        base_model_bytes=bm_bytes,
        standalone_total_bytes=arch + bm_bytes,
        ratio=orig / max(1, arch),
        bits_per_byte=(arch * 8.0) / max(1, orig),
        compress_s=t_comp,
        decompress_s=t_dec,
        compress_kbps=(orig / 1024.0) / max(1e-6, t_comp),
        decompress_kbps=(orig / 1024.0) / max(1e-6, t_dec),
        peak_vram_mb=_peak_vram_mb(),
        sha256_ok=ok,
        psnr_db=stats.get("psnr_db"),
        ssim=stats.get("ssim"),
        preview_png=str(preview_out) if (preview_out and preview_out.exists()) else None,
        notes=str(stats.get("arch", "")),
    )


def run_benchmark_suite(
    data_dir: str | Path = "data/slice",
    out_dir: str | Path = "reports",
    size_mode: str = "slice",
    slice_mb: float = 4.0,
    neural_bytes: int | None = 512 * 1024,
    codecs: list[str] | None = None,
    model_name: str = S1LlmAcCodec.DEFAULT_MODEL,
    s1_batch_size: int = 32,
    s2_lora_steps: int = 40,
    run_full_slice_fast: bool = True,
    run_cross_device: bool = True,
) -> dict[str, Any]:
    """Execute full BetterZip benchmark matrix, save results.json, and return payload."""
    data_path = Path(data_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    work_dir = out_path / "artifacts"
    work_dir.mkdir(parents=True, exist_ok=True)
    results_json = out_path / "results.json"

    if not (data_path / "manifest.json").exists():
        arenas_info = build_arenas(data_path, size_mode=size_mode, slice_mb=slice_mb)
    else:
        raw_manifest = json.loads((data_path / "manifest.json").read_text(encoding="utf-8"))
        arenas_info = {k: ArenaInfo(**v) for k, v in raw_manifest.items()}

    active_codecs = codecs or ["zstd", "lzma2", "s1", "s2", "s3", "s4"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    s1_model = None
    s1_tok = None
    if any(c in active_codecs for c in ("s1", "s2")):
        s1_model, s1_tok = S1LlmAcCodec.load_model_and_tokenizer(model_name, dev)

    entries: list[BenchEntry] = []

    def _flush() -> None:
        payload = {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "hardware": {
                "cuda_available": torch.cuda.is_available(),
                "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "openvino_devices": available_devices(),
            },
            "config": {
                "size_mode": size_mode,
                "slice_mb": slice_mb,
                "neural_bytes": neural_bytes,
                "model_name": model_name,
            },
            "entries": [asdict(e) for e in entries],
            "cross_device_probes": cross_device_probes,
        }
        results_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    cross_device_probes: list[dict[str, Any]] = []

    # 1. Apples-to-apples matrix on `neural_bytes` slice across all 4 arenas
    for arena_name, info in arenas_info.items():
        full_raw = Path(info.path).read_bytes()
        slice_raw = _slice_arena_bytes(full_raw, arena_name, neural_bytes)
        prep_default = info.preprocess_default

        for c in active_codecs:
            if c in ("zstd", "lzma2"):
                entries.append(_bench_baseline(arena_name, "neural_slice", c, prep_default, slice_raw))
            else:
                prev = (
                    out_path / f"preview_{arena_name}_neural.png"
                    if (c == "s4" and arena_name == "arena4_raw_media")
                    else None
                )
                entries.append(
                    _bench_neural_codec(
                        arena_name,
                        "neural_slice",
                        c,
                        prep_default,
                        dev,
                        slice_raw,
                        work_dir,
                        model_name=model_name,
                        s1_model=s1_model,
                        s1_tok=s1_tok,
                        s1_batch_size=s1_batch_size,
                        s2_lora_steps=s2_lora_steps,
                        s4_preset="slice",
                        preview_out=prev,
                    )
                )
            _flush()

        # Ablation: none vs pe-bcj on binary arenas (for zstd, lzma2, s3)
        if arena_name in ("arena2_win_binaries", "arena3_redundant_binaries"):
            for c in active_codecs:
                if c in ("zstd", "lzma2"):
                    entries.append(_bench_baseline(arena_name, "ablation_none", c, "none", slice_raw))
                elif c == "s3":
                    entries.append(
                        _bench_neural_codec(
                            arena_name,
                            "ablation_none",
                            "s3",
                            "none",
                            dev,
                            slice_raw,
                            work_dir,
                            s3_preset="small",
                        )
                    )
                _flush()

    # 2. Full 4MB slice run for fast codecs (zstd, lzma2, s4)
    if run_full_slice_fast:
        for arena_name, info in arenas_info.items():
            full_raw = Path(info.path).read_bytes()
            prep_default = info.preprocess_default
            for c in ("zstd", "lzma2", "s4"):
                if c not in active_codecs:
                    continue
                if c in ("zstd", "lzma2"):
                    entries.append(_bench_baseline(arena_name, "full_slice", c, prep_default, full_raw))
                else:
                    prev = (
                        out_path / f"preview_{arena_name}_4mb.png"
                        if arena_name == "arena4_raw_media"
                        else None
                    )
                    entries.append(
                        _bench_neural_codec(
                            arena_name,
                            "full_slice",
                            "s4",
                            prep_default,
                            dev,
                            full_raw,
                            work_dir,
                            s4_preset="slice",
                            preview_out=prev,
                        )
                    )
                _flush()

    # 3. Cross-device CUDA vs OpenVINO NPU vs OpenVINO CPU benchmark
    if run_cross_device:
        ov_devs = available_devices()
        media_info = arenas_info["arena4_raw_media"]
        media_slice = _slice_arena_bytes(Path(media_info.path).read_bytes(), "arena4_raw_media", 512 * 1024)
        s4_devs = ["cuda"] if torch.cuda.is_available() else []
        s4_devs.append("cpu")
        if "NPU" in ov_devs:
            s4_devs.append("npu")

        for d in s4_devs:
            prev = out_path / f"preview_media_{d}.png"
            entries.append(
                _bench_neural_codec(
                    "arena4_raw_media",
                    "cross_device",
                    "s4",
                    "media",
                    d,
                    media_slice,
                    work_dir,
                    s4_preset="slice",
                    preview_out=prev,
                )
            )
            _flush()

        for ov_d in (["cpu", "npu"] if "NPU" in ov_devs else ["cpu"]):
            cross_device_probes.append(
                {"model": "S3 ByteTransformer (small)", **benchmark_s3_openvino("small", ov_d, 16)}
            )
            cross_device_probes.append(
                {"model": "S1 Qwen2.5 Tiny Layer", **benchmark_openvino_lm_step(model_name, ov_d, 32)}
            )
        _flush()

    return json.loads(results_json.read_text(encoding="utf-8"))

"""Typer CLI for BetterZip compression, decompression, data preparation, and benchmarking."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from betterzip.benchmark.report import generate_reports
from betterzip.benchmark.runner import run_benchmark_suite
from betterzip.codecs.baselines import Lzma2Codec, ZstdCodec
from betterzip.codecs.s1_llm_ac import S1LlmAcCodec
from betterzip.codecs.s2_lora_ac import S2LoraAcCodec
from betterzip.codecs.s3_online_nncp import S3OnlineNncpCodec
from betterzip.codecs.s4_inr_param import S4InrParamCodec
from betterzip.core.archive import (
    ArchiveHeader,
    BlockRecord,
    crc32_bytes,
    read_archive,
    read_archive_header,
    sha256_bytes,
    write_archive,
)
from betterzip.datasets.builder import build_arenas
from betterzip.preprocessors import get_preprocessor

app = typer.Typer(help="BetterZip: Personal LLM & Neural Parameter Compression Lab")
console = Console()


@app.command("prepare-data")
def prepare_data(
    size: str = typer.Option("slice", help="'slice' (default 4MB) or 'full' (512MB)"),
    slice_mb: float = typer.Option(4.0, help="Target size in MB when size='slice'"),
    out: Path = typer.Option(Path("data/slice"), help="Output directory for generated arenas"),
) -> None:
    """Generate the 4 benchmark arenas (text/code, win binaries, multi-ver binaries, raw media)."""
    arenas = build_arenas(out, size_mode=size, slice_mb=slice_mb)
    table = Table(title=f"Prepared Arenas ({size})")
    table.add_column("Arena")
    table.add_column("Size (MB)", justify="right")
    table.add_column("Preprocess")
    table.add_column("Path")
    for name, info in arenas.items():
        table.add_row(name, f"{info.size_bytes / (1024*1024):.2f}", info.preprocess_default, info.path)
    console.print(table)


@app.command()
def compress(
    input_path: Path = typer.Argument(..., exists=True, help="Input file to compress"),
    output_path: Path = typer.Argument(..., help="Output .bzip archive path"),
    codec: str = typer.Option("s2", help="zstd | lzma2 | s1 | s2 | s3 | s4"),
    preprocess: str = typer.Option("none", help="none | pe-bcj | media"),
    device: str = typer.Option("cuda", help="cuda | cpu | npu"),
    model: str = typer.Option(S1LlmAcCodec.DEFAULT_MODEL, help="HF model for s1/s2"),
    preset: str = typer.Option("slice", help="Preset for s3 (small/medium) or s4 (tiny/slice/full)"),
    lora_rank: int = typer.Option(8, help="LoRA rank for s2"),
    lora_steps: int = typer.Option(60, help="LoRA training steps for s2"),
    batch_size: int = typer.Option(32, help="Lockstep batch size for s1/s2"),
    block_tokens: int = typer.Option(512, help="Tokens per block for s1/s2"),
    resume: bool = typer.Option(False, help="Enable checkpoint/resume directory alongside output"),
) -> None:
    """Compress a file into a .bzip archive using the chosen neural or baseline codec."""
    raw = input_path.read_bytes()
    ckpt_dir = Path(str(output_path) + ".ckpt") if resume else None

    if codec in ("zstd", "lzma2"):
        prep = get_preprocessor(preprocess)
        fwd, pmeta = prep.forward(raw)
        blob = (
            ZstdCodec.compress_bytes(fwd, level=19)
            if codec == "zstd"
            else Lzma2Codec.compress_bytes(fwd, preset=9)
        )
        hdr = ArchiveHeader(
            codec=codec,
            preprocess=preprocess,
            orig_size=len(raw),
            orig_sha256=sha256_bytes(raw),
            base_model="none",
            base_model_bytes=0,
            backend_device="cpu",
            params={},
            preprocess_meta=pmeta,
            weights_blob_len=0,
            blocks=[BlockRecord(0, len(fwd), len(blob), crc32_bytes(blob), 0)],
        )
        total = write_archive(output_path, hdr, [blob])
        stats = {"archive_bytes": total}
    elif codec == "s1":
        stats = S1LlmAcCodec().compress_to_archive(
            raw,
            output_path,
            device=device,
            model_name=model,
            block_tokens=block_tokens,
            batch_size=batch_size,
            preprocess_name=preprocess,
            checkpoint_dir=ckpt_dir,
        )
    elif codec == "s2":
        stats = S2LoraAcCodec().compress_to_archive(
            raw,
            output_path,
            device=device,
            model_name=model,
            block_tokens=block_tokens,
            batch_size=batch_size,
            lora_rank=lora_rank,
            lora_steps=lora_steps,
            preprocess_name=preprocess,
            checkpoint_dir=ckpt_dir,
        )
    elif codec == "s3":
        s3_preset = preset if preset in ("small", "medium") else "small"
        stats = S3OnlineNncpCodec().compress_to_archive(
            raw,
            output_path,
            device=device,
            preset=s3_preset,
            preprocess_name=preprocess,
            checkpoint_dir=ckpt_dir,
        )
    elif codec == "s4":
        s4_preset = preset if preset in ("tiny", "slice", "full") else "slice"
        stats = S4InrParamCodec().compress_to_archive(
            raw,
            output_path,
            device=device,
            preset=s4_preset,
            preprocess_name=preprocess,
        )
    else:
        raise typer.BadParameter(f"Unknown codec: {codec}")

    arch_sz = stats["archive_bytes"]
    console.print(
        f"[green]Compressed[/green] {len(raw):,} B -> {arch_sz:,} B "
        f"({len(raw)/max(1, arch_sz):.2f}x) -> {output_path}"
    )


@app.command()
def decompress(
    archive_path: Path = typer.Argument(..., exists=True, help="Input .bzip archive"),
    output_path: Path = typer.Argument(..., help="Output restored file path"),
    device: Optional[str] = typer.Option(None, help="Override backend device (cuda | cpu | npu)"),
    resume: bool = typer.Option(False, help="Enable checkpoint/resume directory"),
) -> None:
    """Decompress a .bzip archive and verify 100% SHA-256 integrity."""
    hdr = read_archive_header(archive_path)
    ckpt_dir = Path(str(archive_path) + ".dec.ckpt") if resume else None

    if hdr.codec in ("zstd", "lzma2"):
        _, _, blocks = read_archive(archive_path)
        fwd = (
            ZstdCodec.decompress_bytes(blocks[0])
            if hdr.codec == "zstd"
            else Lzma2Codec.decompress_bytes(blocks[0])
        )
        raw = get_preprocessor(hdr.preprocess).inverse(fwd, hdr.preprocess_meta)
    elif hdr.codec == "s1_llm_ac":
        raw = S1LlmAcCodec().decompress_from_archive(archive_path, device=device, checkpoint_dir=ckpt_dir)
    elif hdr.codec == "s2":
        raw = S2LoraAcCodec().decompress_from_archive(archive_path, device=device, checkpoint_dir=ckpt_dir)
    elif hdr.codec == "s3_online_nncp":
        raw = S3OnlineNncpCodec().decompress_from_archive(archive_path, device=device, checkpoint_dir=ckpt_dir)
    elif hdr.codec == "s4_inr_param":
        raw = S4InrParamCodec().decompress_from_archive(archive_path, device=device)
    else:
        raise typer.BadParameter(f"Unsupported archive codec: {hdr.codec}")

    if sha256_bytes(raw) != hdr.orig_sha256:
        raise RuntimeError("SHA-256 verification failed!")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(raw)
    console.print(f"[green]Verified SHA-256 PASS[/green]: restored {len(raw):,} B -> {output_path}")


@app.command()
def bench(
    size: str = typer.Option("slice", help="'slice' or 'full'"),
    slice_mb: float = typer.Option(4.0, help="Slice size in MB"),
    data_dir: Path = typer.Option(Path("data/slice"), help="Arenas directory"),
    out: Path = typer.Option(Path("reports"), help="Output directory for results & reports"),
    neural_kb: int = typer.Option(256, help="Slice KB for unified 6-codec matrix (0 = full file)"),
    codecs: str = typer.Option("zstd,lzma2,s1,s2,s3,s4", help="Comma-separated codecs"),
    model: str = typer.Option(S1LlmAcCodec.DEFAULT_MODEL, help="HF model for s1/s2"),
    s1_batch_size: int = typer.Option(64, help="Lockstep batch size for s1/s2"),
    s2_lora_steps: int = typer.Option(40, help="LoRA steps for s2"),
    skip_full_slice: bool = typer.Option(False, help="Skip full 4MB baseline+S4 pass"),
    skip_cross_device: bool = typer.Option(False, help="Skip CUDA/NPU/CPU cross-device probes"),
) -> None:
    """Run the 4-arena benchmark matrix and automatically generate Markdown + HTML reports."""
    neural_bytes = None if neural_kb <= 0 else neural_kb * 1024
    codec_list = [c.strip() for c in codecs.split(",") if c.strip()]
    payload = run_benchmark_suite(
        data_dir=data_dir,
        out_dir=out,
        size_mode=size,
        slice_mb=slice_mb,
        neural_bytes=neural_bytes,
        codecs=codec_list,
        model_name=model,
        s1_batch_size=s1_batch_size,
        s2_lora_steps=s2_lora_steps,
        run_full_slice_fast=not skip_full_slice,
        run_cross_device=not skip_cross_device,
    )
    paths = generate_reports(payload, out)
    console.print(f"[green]Benchmark complete![/green]\n- Markdown: {paths['markdown']}\n- Dashboard: {paths['html']}")


@app.command()
def report(
    results_json: Path = typer.Argument(..., exists=True, help="Path to results.json"),
    out: Path = typer.Option(Path("reports"), help="Output directory"),
) -> None:
    """Generate Markdown and interactive HTML reports from an existing results.json."""
    paths = generate_reports(results_json, out)
    console.print(f"[green]Reports generated:[/green] {paths['markdown']}, {paths['html']}")


if __name__ == "__main__":
    app()

"""Deterministic 4-arena dataset builder for slice (1-4MB) and full (512MB) benchmarks."""

from __future__ import annotations

import hashlib
import io
import json
import os
import struct
import sys
import tarfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

BZRAW_MAGIC = b"BZRAW001"


@dataclass
class ArenaInfo:
    """Metadata describing a generated benchmark arena file."""

    name: str
    path: str
    size_bytes: int
    sha256: str
    preprocess_default: str
    description: str


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _iter_source_files(roots: Iterable[Path], exts: set[str], max_file_bytes: int) -> list[Path]:
    found: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        for dirpath, _, filenames in os.walk(root):
            # Skip caches / binaries / huge test assets
            low = dirpath.lower()
            if "__pycache__" in low or ".git" in low or "test" in low and "site-packages" in low:
                continue
            for fn in filenames:
                p = Path(dirpath) / fn
                if p.suffix.lower() not in exts:
                    continue
                try:
                    sz = p.stat().st_size
                    if 64 <= sz <= max_file_bytes:
                        found.append(p)
                except OSError:
                    continue
    found.sort(key=lambda p: str(p).lower())
    return found


def _build_tar_from_files(
    out_path: Path,
    files: list[Path],
    target_bytes: int,
    allow_repeat: bool = True,
) -> int:
    if not files:
        raise RuntimeError(f"No source files found to build {out_path.name}")
    written = 0
    pass_idx = 0
    with tarfile.open(out_path, "w", format=tarfile.USTAR_FORMAT) as tf:
        while written < target_bytes:
            added_any = False
            for idx, src in enumerate(files):
                if written >= target_bytes:
                    break
                try:
                    data = src.read_bytes()
                except (PermissionError, OSError):
                    continue
                if not data:
                    continue
                # Keep USTAR path <= 95 chars cleanly
                safe_stem = src.name[:60]
                arcname = f"p{pass_idx:02d}/{idx:05d}_{safe_stem}"
                info = tarfile.TarInfo(name=arcname)
                info.size = len(data)
                info.mtime = 1700000000
                info.mode = 0o644
                tf.addfile(info, io.BytesIO(data))
                written += 512 + ((len(data) + 511) // 512) * 512
                added_any = True
            if not added_any or not allow_repeat:
                break
            pass_idx += 1
    return out_path.stat().st_size


def _build_arena1_text_code(out_dir: Path, target_bytes: int) -> ArenaInfo:
    out_path = out_dir / "arena1_text_code.tar"
    base_prefix = Path(sys.base_prefix)
    roots = [
        base_prefix / "Lib",
        base_prefix / "include",
    ]
    exts = {".py", ".md", ".txt", ".json", ".h", ".c", ".js", ".toml", ".cfg"}
    max_single = min(512 * 1024, max(64 * 1024, target_bytes // 8))
    files = _iter_source_files(roots, exts, max_file_bytes=max_single)
    _build_tar_from_files(out_path, files, target_bytes, allow_repeat=True)
    return ArenaInfo(
        name="arena1_text_code",
        path=str(out_path),
        size_bytes=out_path.stat().st_size,
        sha256=_sha256_file(out_path),
        preprocess_default="none",
        description="Real Python stdlib/site-packages source code, headers & text",
    )


def _iter_pe_binaries(max_file_bytes: int, min_file_bytes: int = 8192) -> list[Path]:
    candidates: list[Path] = []
    base_prefix = Path(sys.base_prefix)
    search_dirs = [
        base_prefix,
        base_prefix / "DLLs",
        base_prefix / "Lib" / "site-packages" / "openvino" / "libs",
        base_prefix / "Lib" / "site-packages" / "torch" / "lib",
        Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32",
    ]
    for d in search_dirs:
        if not d.exists():
            continue
        try:
            entries = sorted(d.iterdir(), key=lambda p: p.name.lower())
        except (PermissionError, OSError):
            continue
        for p in entries:
            if p.suffix.lower() not in {".exe", ".dll", ".pyd"}:
                continue
            try:
                if not p.is_file():
                    continue
                sz = p.stat().st_size
                if min_file_bytes <= sz <= max_file_bytes:
                    with p.open("rb") as f:
                        if f.read(2) == b"MZ":
                            candidates.append(p)
            except (PermissionError, OSError):
                continue
    return candidates


def _build_arena2_win_binaries(out_dir: Path, target_bytes: int) -> ArenaInfo:
    out_path = out_dir / "arena2_win_binaries.tar"
    max_single = min(16 * 1024 * 1024, max(256 * 1024, target_bytes // 3))
    files = _iter_pe_binaries(max_file_bytes=max_single, min_file_bytes=16 * 1024)
    # Prefer heterogeneous mix first without repeating if enough bytes exist
    _build_tar_from_files(out_path, files, target_bytes, allow_repeat=True)
    return ArenaInfo(
        name="arena2_win_binaries",
        path=str(out_path),
        size_bytes=out_path.stat().st_size,
        sha256=_sha256_file(out_path),
        preprocess_default="pe-bcj",
        description="Heterogeneous real Windows PE binaries (.exe/.dll/.pyd)",
    )


def _mutate_binary_version(raw: bytes, version_idx: int) -> bytes:
    """Create a realistic modified version of a real PE binary preserving MZ/PE structure."""
    buf = bytearray(raw)
    # Patch PE TimeDateStamp if valid PE
    if len(buf) > 0x40 and buf[:2] == b"MZ":
        e_lfanew = struct.unpack_from("<I", buf, 0x3C)[0]
        if 0 < e_lfanew + 16 < len(buf) and buf[e_lfanew : e_lfanew + 4] == b"PE\x00\x00":
            struct.pack_into("<I", buf, e_lfanew + 8, 0x67000000 + version_idx * 4096)
    # Deterministic sparse byte mutations across body (simulating patched constants/strings)
    rng = np.random.default_rng(1000 + version_idx)
    n_patches = min(64, max(8, len(buf) // 16384))
    if len(buf) > 4096:
        offsets = rng.integers(1024, len(buf) - 16, size=n_patches)
        for off in offsets:
            # Avoid corrupting MZ/PE header area; flip a constant byte
            buf[int(off)] = (buf[int(off)] ^ ((version_idx * 37 + 13) & 0xFF)) & 0xFF
    return bytes(buf)


def _build_arena3_redundant_binaries(out_dir: Path, target_bytes: int) -> ArenaInfo:
    out_path = out_dir / "arena3_redundant_binaries.tar"
    max_single = min(4 * 1024 * 1024, max(128 * 1024, target_bytes // 6))
    min_single = 32 * 1024
    bases = _iter_pe_binaries(max_file_bytes=max_single, min_file_bytes=min_single)[:4]
    if not bases:
        raise RuntimeError("No PE binaries found for arena3")
    base_blobs = []
    for p in bases:
        try:
            base_blobs.append((p.name, p.read_bytes()))
        except (PermissionError, OSError):
            continue

    written = 0
    ver = 0
    with tarfile.open(out_path, "w", format=tarfile.USTAR_FORMAT) as tf:
        while written < target_bytes:
            for b_idx, (b_name, b_data) in enumerate(base_blobs):
                if written >= target_bytes:
                    break
                mutated = b_data if ver == 0 else _mutate_binary_version(b_data, ver * 10 + b_idx)
                arcname = f"v{ver:03d}/{b_name[:70]}"
                info = tarfile.TarInfo(name=arcname)
                info.size = len(mutated)
                info.mtime = 1700000000 + ver * 3600
                info.mode = 0o644
                tf.addfile(info, io.BytesIO(mutated))
                written += 512 + ((len(mutated) + 511) // 512) * 512
            ver += 1

    return ArenaInfo(
        name="arena3_redundant_binaries",
        path=str(out_path),
        size_bytes=out_path.stat().st_size,
        sha256=_sha256_file(out_path),
        preprocess_default="pe-bcj",
        description="Multi-version PE binaries with wide-distance long-range redundancy",
    )


def _build_arena4_raw_media(out_dir: Path, target_bytes: int) -> ArenaInfo:
    out_path = out_dir / "arena4_raw_media.bzraw"
    preview_path = out_dir / "arena4_preview_ref.png"

    # Choose T, H, W cleanly near target_bytes
    if target_bytes <= 2 * 1024 * 1024:
        T, H, W = 8, 192, 224  # ~1.03 MB
    elif target_bytes <= 8 * 1024 * 1024:
        T, H, W = 16, 256, 341  # ~4.19 MB
    else:
        # Scalable up to 512MB
        T = 64
        pixels_per_frame = max(1, (target_bytes - 24) // (T * 3))
        H = int(np.sqrt(pixels_per_frame * 3 / 4))
        W = max(64, pixels_per_frame // max(1, H))

    # Build coordinate grids once for H x W
    y_base = np.linspace(-1.0, 1.0, H, dtype=np.float32)[:, None]
    x_base = np.linspace(-1.0, 1.0, W, dtype=np.float32)[None, :]

    rng = np.random.default_rng(42)
    header = struct.pack("<8sIIII", BZRAW_MAGIC, T, H, W, 3)

    first_frame = None
    with out_path.open("wb") as f:
        f.write(header)
        for t in range(T):
            phase = (t / max(1, T)) * 2.0 * np.pi
            dx = 0.25 * np.sin(phase)
            dy = 0.18 * np.cos(phase)
            x = x_base + dx
            y = y_base + dy
            r2 = x * x + y * y

            # Rich smooth natural-like gradients + crisp harmonic structures
            r_ch = (
                0.50
                + 0.28 * np.sin(2.4 * x + 1.5 * y + 0.4 * phase)
                + 0.15 * np.cos(6.0 * np.sqrt(r2 + 0.05) - phase)
                + 0.05 * np.sin(14.0 * x - 9.0 * y)
            )
            g_ch = (
                0.48
                + 0.26 * np.cos(1.9 * x - 2.7 * y + 0.3 * phase)
                + 0.18 * np.exp(-3.2 * ((x - 0.2) ** 2 + (y + 0.1) ** 2))
                + 0.05 * np.cos(11.0 * x + 12.0 * y)
            )
            b_ch = (
                0.52
                + 0.25 * np.sin(3.1 * y - 1.2 * x - 0.5 * phase)
                + 0.16 * np.exp(-4.5 * ((x + 0.3) ** 2 + (y - 0.25) ** 2))
                + 0.04 * np.sin(15.0 * r2)
            )

            rgb = np.stack([r_ch, g_ch, b_ch], axis=-1)
            # Subtle realistic 8-bit sensor dither (+-1 level)
            noise = rng.normal(0.0, 0.004, size=rgb.shape).astype(np.float32)
            frame_u8 = np.clip((rgb + noise) * 255.0, 0.0, 255.0).round().astype(np.uint8)
            if first_frame is None:
                first_frame = frame_u8
            f.write(frame_u8.tobytes())

    if first_frame is not None:
        Image.fromarray(first_frame, mode="RGB").save(preview_path)

    return ArenaInfo(
        name="arena4_raw_media",
        path=str(out_path),
        size_bytes=out_path.stat().st_size,
        sha256=_sha256_file(out_path),
        preprocess_default="media",
        description=f"Uncompressed raw RGB sequence BZRAW001 (T={T}, H={H}, W={W})",
    )


def build_arenas(
    out_dir: str | Path,
    size_mode: str = "slice",
    slice_mb: float = 4.0,
) -> dict[str, ArenaInfo]:
    """Generate all 4 benchmark arenas into `out_dir` and write manifest.json."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    if size_mode == "full":
        target_bytes = 512 * 1024 * 1024
    elif size_mode == "slice":
        target_bytes = int(slice_mb * 1024 * 1024)
    else:
        raise ValueError(f"Unsupported size_mode: {size_mode}")

    arenas = {
        "arena1_text_code": _build_arena1_text_code(out_path, target_bytes),
        "arena2_win_binaries": _build_arena2_win_binaries(out_path, target_bytes),
        "arena3_redundant_binaries": _build_arena3_redundant_binaries(out_path, target_bytes),
        "arena4_raw_media": _build_arena4_raw_media(out_path, target_bytes),
    }
    manifest = {k: asdict(v) for k, v in arenas.items()}
    (out_path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return arenas

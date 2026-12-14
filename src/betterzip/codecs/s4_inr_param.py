"""S4 Codec: Pure Parameter Restoration (INR: HashGrid / Fourier MLP) + Lossless Residual."""

from __future__ import annotations

import io
import math
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from betterzip.codecs.baselines import ZstdCodec
from betterzip.core.archive import (
    ArchiveHeader,
    BlockRecord,
    crc32_bytes,
    read_archive,
    sha256_bytes,
    write_archive,
)
from betterzip.core.determinism import configure_determinism
from betterzip.core.entropy import decode_static_bytes, encode_static_bytes
from betterzip.core.openvino_backend import OpenVINOStaticRunner
from betterzip.preprocessors import get_preprocessor
from betterzip.preprocessors.media_pack import BZRAW_MAGIC, unpack_rgb_sequence

_INR_MAGIC = b"INR00001"

S4_PRESETS: dict[str, dict[str, Any]] = {
    "tiny": {
        "hidden_dim": 64,
        "n_layers": 3,
        "n_freqs": 48,
        "table_size": 2048,
        "n_levels": 4,
        "feat_dim": 2,
        "steps": 300,
        "batch_points": 4096,
    },
    "slice": {
        "hidden_dim": 128,
        "n_layers": 4,
        "n_freqs": 72,
        "table_size": 16384,
        "n_levels": 6,
        "feat_dim": 4,
        "steps": 600,
        "batch_points": 16384,
    },
    "full": {
        "hidden_dim": 256,
        "n_layers": 5,
        "n_freqs": 128,
        "table_size": 131072,
        "n_levels": 8,
        "feat_dim": 4,
        "steps": 2500,
        "batch_points": 65536,
    },
}


class FourierMLPInr(nn.Module):
    """NPU-friendly Pure Linear + Multi-Scale Sin/Cos + SiLU Fourier-Feature MLP."""

    def __init__(
        self,
        in_dim: int = 3,
        out_dim: int = 3,
        hidden_dim: int = 128,
        n_layers: int = 4,
        n_freqs: int = 64,
        freq_scales: tuple[float, ...] = (1.0, 3.0, 8.0),
    ) -> None:
        super().__init__()
        rng = np.random.default_rng(42)
        per_band = max(1, n_freqs // len(freq_scales))
        bands = [
            rng.normal(0.0, sc, size=(in_dim, per_band)).astype(np.float32)
            for sc in freq_scales
        ]
        basis = np.concatenate(bands, axis=1)
        actual_freqs = basis.shape[1]
        self.register_buffer("basis", torch.from_numpy(basis))

        layers: list[nn.Module] = [nn.Linear(2 * actual_freqs + in_dim, hidden_dim), nn.SiLU()]
        for _ in range(max(1, n_layers - 2)):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.SiLU()])
        layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        proj = (2.0 * math.pi) * torch.matmul(coords, self.basis)
        feats = torch.cat([coords, torch.sin(proj), torch.cos(proj)], dim=-1)
        return torch.sigmoid(self.net(feats))


class HashGridINR(nn.Module):
    """Multi-resolution 1D/3D HashGrid embeddings + compact SiLU MLP."""

    def __init__(
        self,
        in_dim: int = 3,
        out_dim: int = 3,
        hidden_dim: int = 128,
        n_layers: int = 4,
        table_size: int = 16384,
        n_levels: int = 6,
        feat_dim: int = 4,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.n_levels = n_levels
        self.table_size = table_size
        self.feat_dim = feat_dim
        self.tables = nn.ModuleList(
            [nn.Embedding(table_size, feat_dim) for _ in range(n_levels)]
        )
        for tbl in self.tables:
            nn.init.uniform_(tbl.weight, -1e-4, 1e-4)

        resolutions = [int(round(4 * (1.75**lvl))) for lvl in range(n_levels)]
        self.resolutions = resolutions

        mlp_in = n_levels * feat_dim + in_dim
        layers: list[nn.Module] = [nn.Linear(mlp_in, hidden_dim), nn.SiLU()]
        for _ in range(max(1, n_layers - 2)):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.SiLU()])
        layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        # coords in [-1, 1], shape (B, 3)
        u = (coords * 0.5 + 0.5).clamp(0.0, 0.999999)
        feats: list[torch.Tensor] = [coords]
        p0, p1, p2 = 1, 2654435761, 805459861
        for lvl, tbl in enumerate(self.tables):
            res = float(self.resolutions[lvl])
            g = (u * res).long()
            h = (g[:, 0] * p0 + g[:, 1] * p1 + g[:, 2] * p2) % self.table_size
            feats.append(tbl(h))
        return torch.sigmoid(self.net(torch.cat(feats, dim=-1)))


def _build_inr_model(arch: str, out_dim: int, cfg: dict[str, Any]) -> nn.Module:
    if arch == "fourier":
        return FourierMLPInr(
            in_dim=3,
            out_dim=out_dim,
            hidden_dim=int(cfg["hidden_dim"]),
            n_layers=int(cfg["n_layers"]),
            n_freqs=int(cfg["n_freqs"]),
        )
    if arch == "hashgrid":
        return HashGridINR(
            in_dim=3,
            out_dim=out_dim,
            hidden_dim=int(cfg["hidden_dim"]),
            n_layers=int(cfg["n_layers"]),
            table_size=int(cfg["table_size"]),
            n_levels=int(cfg["n_levels"]),
            feat_dim=int(cfg["feat_dim"]),
        )
    raise ValueError(f"Unknown S4 INR architecture: {arch!r}")


def _resolve_arch(arch: str, device: str) -> str:
    if arch != "auto":
        return arch
    # Multi-scale FourierMLPInr is fast, high-PSNR, and NPU/CPU/CUDA compatible
    return "fourier"


def quantize_pack_inr(model: nn.Module) -> bytes:
    """Quantize INR state_dict tensors (INT8 + FP16 scale) and zstd-pack."""
    buf = bytearray(_INR_MAGIC)
    params = sorted(model.named_parameters(), key=lambda item: item[0])
    buf.extend(struct.pack("<I", len(params)))
    for name, p in params:
        w = p.detach().float().cpu()
        flat = w.view(-1)
        max_abs = float(flat.abs().max().item()) if flat.numel() > 0 else 0.0
        scale = max(max_abs / 127.0, 1e-8)
        scale_f16 = np.float16(scale)
        q = torch.round(w / float(scale_f16)).clamp(-127, 127).to(torch.int8)

        nb = name.encode("utf-8")
        buf.extend(struct.pack("<H", len(nb)))
        buf.extend(nb)
        buf.extend(struct.pack("<B", w.ndim))
        for d in w.shape:
            buf.extend(struct.pack("<I", int(d)))
        buf.extend(np.array([scale_f16], dtype="<f2").tobytes())
        buf.extend(q.contiguous().numpy().astype("i1").tobytes())

    return ZstdCodec.compress_bytes(bytes(buf), level=19)


def unpack_load_inr(model: nn.Module, weights_blob: bytes) -> None:
    """Decompress INT8 INR weights and load deterministically into `model`."""
    raw = ZstdCodec.decompress_bytes(weights_blob)
    if len(raw) < 12 or raw[:8] != _INR_MAGIC:
        raise ValueError("Invalid INR weights blob magic")
    pos = 8
    (num_tensors,) = struct.unpack_from("<I", raw, pos)
    pos += 4

    state: dict[str, torch.Tensor] = {}
    for _ in range(num_tensors):
        (nlen,) = struct.unpack_from("<H", raw, pos)
        pos += 2
        name = raw[pos : pos + nlen].decode("utf-8")
        pos += nlen
        (ndim,) = struct.unpack_from("<B", raw, pos)
        pos += 1
        shape = struct.unpack_from(f"<{ndim}I", raw, pos)
        pos += 4 * ndim
        scale = float(np.frombuffer(raw, dtype="<f2", count=1, offset=pos)[0])
        pos += 2
        numel = int(np.prod(shape))
        q_arr = np.frombuffer(raw, dtype="i1", count=numel, offset=pos).reshape(shape).copy()
        pos += numel
        state[name] = torch.from_numpy(q_arr.astype(np.float32) * scale)

    model.load_state_dict(state, strict=False)


def _make_media_coords(t_dim: int, h_dim: int, w_dim: int) -> np.ndarray:
    ts = np.linspace(-1.0, 1.0, t_dim, dtype=np.float32) if t_dim > 1 else np.zeros(1, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, h_dim, dtype=np.float32) if h_dim > 1 else np.zeros(1, dtype=np.float32)
    xs = np.linspace(-1.0, 1.0, w_dim, dtype=np.float32) if w_dim > 1 else np.zeros(1, dtype=np.float32)
    gt, gy, gx = np.meshgrid(ts, ys, xs, indexing="ij")
    return np.stack([gt.ravel(), gy.ravel(), gx.ravel()], axis=-1).astype(np.float32)


def _make_1d_multiscale_coords(n_groups: int) -> np.ndarray:
    idx = np.arange(n_groups, dtype=np.float32)
    denom = float(max(1, n_groups - 1))
    u = idx / denom
    c0 = u * 2.0 - 1.0
    c1 = ((u * 16.0) % 1.0) * 2.0 - 1.0
    c2 = ((u * 256.0) % 1.0) * 2.0 - 1.0
    return np.stack([c0, c1, c2], axis=-1).astype(np.float32)


def _compute_psnr_ssim(orig_u8: np.ndarray, recon_u8: np.ndarray) -> tuple[float, float]:
    """Compute PSNR (dB) and mean structural SSIM on uint8 frames [T, H, W, 3]."""
    a = orig_u8.astype(np.float64)
    b = recon_u8.astype(np.float64)
    mse = float(np.mean((a - b) ** 2))
    psnr = 99.0 if mse < 1e-12 else float(10.0 * np.log10((255.0 ** 2) / mse))

    # Global/patch SSIM using 8x8 block pooling (fast & exact without scipy)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    t_dim, h_dim, w_dim, c_dim = orig_u8.shape
    bh = max(1, h_dim // 8)
    bw = max(1, w_dim // 8)
    a_crop = a[:, : bh * 8, : bw * 8, :].reshape(t_dim, bh, 8, bw, 8, c_dim)
    b_crop = b[:, : bh * 8, : bw * 8, :].reshape(t_dim, bh, 8, bw, 8, c_dim)
    mu_a = a_crop.mean(axis=(2, 4))
    mu_b = b_crop.mean(axis=(2, 4))
    var_a = a_crop.var(axis=(2, 4))
    var_b = b_crop.var(axis=(2, 4))
    cov_ab = np.mean((a_crop - mu_a[:, :, None, :, None, :]) * (b_crop - mu_b[:, :, None, :, None, :]), axis=(2, 4))
    ssim_map = ((2 * mu_a * mu_b + c1) * (2 * cov_ab + c2)) / (
        (mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2)
    )
    return psnr, float(np.mean(ssim_map))


def _save_media_preview(
    orig_frame: np.ndarray,
    recon_frame: np.ndarray,
    preview_path: str | Path,
) -> None:
    diff = np.clip(np.abs(orig_frame.astype(np.int16) - recon_frame.astype(np.int16)) * 5, 0, 255).astype(np.uint8)
    canvas = np.concatenate([orig_frame, recon_frame, diff], axis=1)
    Path(preview_path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas, mode="RGB").save(preview_path)


def _infer_coords(
    model: nn.Module,
    coords_np: np.ndarray,
    device: str,
    ov_batch: int = 4096,
    torch_batch: int = 65536,
) -> np.ndarray:
    dev_l = device.lower()
    if dev_l in ("npu", "igpu", "ov_cpu"):
        ov_dev = "cpu" if dev_l == "ov_cpu" else dev_l
        runner = OpenVINOStaticRunner(
            model,
            example_shape=(ov_batch, coords_np.shape[1]),
            device=ov_dev,
            input_dtype=torch.float32,
        )
        return runner.predict_batched(coords_np)

    model = model.to(device).eval().float()
    outs: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(coords_np), torch_batch):
            chunk = torch.from_numpy(coords_np[start : start + torch_batch]).to(device)
            outs.append(model(chunk).cpu().numpy())
    return np.concatenate(outs, axis=0) if outs else np.empty((0, 0), dtype=np.float32)


class S4InrParamCodec:
    """Pure parameter restoration (INR) + quantized weights + lossless residual coder."""

    codec_name = "s4_inr_param"

    def compress(
        self,
        data: bytes,
        device: str = "cuda",
        preset: str = "slice",
        arch: str = "auto",
        preprocess_name: str = "none",
        preprocess_meta: dict | None = None,
        preview_out: str | Path | None = None,
    ) -> tuple[ArchiveHeader, list[bytes], bytes, dict]:
        """Fit INR to data on GPU/CPU, quantize weights, and code exact residual on `device`."""
        t0 = time.perf_counter()
        configure_determinism(42)
        if preset not in S4_PRESETS:
            raise ValueError(f"Unknown S4 preset: {preset!r}")
        cfg = S4_PRESETS[preset]
        eff_arch = _resolve_arch(arch, device)

        # Auto-detect BZRAW media even if preprocess_name was 'none'
        prep = get_preprocessor(preprocess_name)
        fwd_data, prep_meta = prep.forward(data)
        stored_meta = dict(prep_meta)
        if preprocess_meta:
            stored_meta.update(preprocess_meta)

        is_media = False
        media_shape: tuple[int, int, int, int] | None = None
        if preprocess_name == "media" and {"T", "H", "W", "C"}.issubset(stored_meta):
            is_media = True
            media_shape = (
                int(stored_meta["T"]),
                int(stored_meta["H"]),
                int(stored_meta["W"]),
                int(stored_meta["C"]),
            )
            payload_u8 = np.frombuffer(fwd_data, dtype=np.uint8)
        elif fwd_data[:8] == BZRAW_MAGIC:
            frames_u8, m_info = unpack_rgb_sequence(fwd_data)
            is_media = True
            media_shape = (m_info["T"], m_info["H"], m_info["W"], m_info["C"])
            payload_u8 = frames_u8.reshape(-1)
        else:
            payload_u8 = np.frombuffer(fwd_data, dtype=np.uint8)

        raw_byte_len = len(fwd_data)
        if is_media and media_shape is not None:
            t_d, h_d, w_d, c_d = media_shape
            coords_np = _make_media_coords(t_d, h_d, w_d)
            out_dim = c_d
            targets_np = (payload_u8.reshape(-1, c_d).astype(np.float32)) / 255.0
            media_offset = 24 if (preprocess_name != "media" and fwd_data[:8] == BZRAW_MAGIC) else 0
        else:
            out_dim = 16
            pad_len = ((raw_byte_len + out_dim - 1) // out_dim) * out_dim
            padded = np.zeros(pad_len, dtype=np.uint8)
            if raw_byte_len > 0:
                padded[:raw_byte_len] = payload_u8
            n_groups = max(1, pad_len // out_dim)
            coords_np = _make_1d_multiscale_coords(n_groups)
            targets_np = (padded.reshape(n_groups, out_dim).astype(np.float32)) / 255.0
            media_offset = 0

        train_dev = "cuda" if torch.cuda.is_available() else "cpu"
        model = _build_inr_model(eff_arch, out_dim=out_dim, cfg=cfg).to(train_dev).float()
        lr_val = 1e-2 if eff_arch == "hashgrid" else 5e-3
        optimizer = torch.optim.Adam(model.parameters(), lr=lr_val)
        steps = int(cfg["steps"])
        batch_pts = min(int(cfg["batch_points"]), len(coords_np))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, steps), eta_min=2e-4
        )

        coords_t = torch.from_numpy(coords_np).to(train_dev)
        targets_t = torch.from_numpy(targets_np).to(train_dev)
        rng = np.random.default_rng(42)
        n_pts = len(coords_np)
        last_loss = 0.0

        model.train()
        for _ in range(steps):
            idx = rng.integers(0, n_pts, size=batch_pts)
            idx_t = torch.from_numpy(idx).to(train_dev, dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            pred = model(coords_t[idx_t])
            loss = F.mse_loss(pred, targets_t[idx_t])
            loss.backward()
            optimizer.step()
            scheduler.step()
            last_loss = float(loss.item())

        weights_blob = quantize_pack_inr(model)

        # Evaluate using the EXACT dequantized weights on the target inference device!
        eval_model = _build_inr_model(eff_arch, out_dim=out_dim, cfg=cfg).eval()
        unpack_load_inr(eval_model, weights_blob)

        ov_batch = 1024 if n_pts < 65536 else 4096
        preds_np = _infer_coords(eval_model, coords_np, device=device, ov_batch=ov_batch)
        pred_u8_flat = np.clip(np.rint(preds_np * 255.0), 0, 255).astype(np.uint8).reshape(-1)

        if is_media and media_offset > 0:
            # Header bytes passed through unchanged + pixel predictions
            orig_pixels = payload_u8
            pred_pixels = pred_u8_flat[: len(orig_pixels)]
            res_pixels = ((orig_pixels.astype(np.int16) - pred_pixels.astype(np.int16)) & 0xFF).astype(np.uint8)
            res_raw = fwd_data[:media_offset] + res_pixels.tobytes()
        else:
            pred_slice = pred_u8_flat[:raw_byte_len]
            res_raw = ((payload_u8.astype(np.int16) - pred_slice.astype(np.int16)) & 0xFF).astype(np.uint8).tobytes()

        res_ac = encode_static_bytes(res_raw)
        res_zstd = ZstdCodec.compress_bytes(res_raw, level=19)
        if len(res_ac) <= len(res_zstd):
            residual_coder = "static_ac"
            res_blob = res_ac
        else:
            residual_coder = "zstd"
            res_blob = res_zstd

        psnr_db = None
        ssim_val = None
        if is_media and media_shape is not None:
            orig_frames = payload_u8.reshape(media_shape)
            recon_frames = pred_u8_flat[: len(payload_u8)].reshape(media_shape)
            psnr_db, ssim_val = _compute_psnr_ssim(orig_frames, recon_frames)
            if preview_out is not None:
                _save_media_preview(orig_frames[0], recon_frames[0], preview_out)

        header = ArchiveHeader(
            codec=self.codec_name,
            preprocess=preprocess_name,
            orig_size=len(data),
            orig_sha256=sha256_bytes(data),
            base_model="none",
            base_model_bytes=0,
            backend_device=device,
            params={
                "preset": preset,
                "arch": eff_arch,
                "is_media": is_media,
                "media_shape": list(media_shape) if media_shape else None,
                "media_offset": media_offset,
                "raw_byte_len": raw_byte_len,
                "out_dim": out_dim,
                "ov_batch": ov_batch,
                "residual_coder": residual_coder,
                "residual_raw_len": len(res_raw),
                "psnr_db": psnr_db,
                "ssim": ssim_val,
            },
            preprocess_meta=stored_meta,
            weights_blob_len=len(weights_blob),
            blocks=[
                BlockRecord(
                    idx=0,
                    raw_len=len(res_raw),
                    comp_len=len(res_blob),
                    crc32=crc32_bytes(res_blob),
                    offset=0,
                )
            ],
        )
        stats = {
            "elapsed_s": time.perf_counter() - t0,
            "weights_bytes": len(weights_blob),
            "bitstream_bytes": len(res_blob),
            "base_model_bytes": 0,
            "train_mse": last_loss,
            "psnr_db": psnr_db,
            "ssim": ssim_val,
            "arch": eff_arch,
        }
        return header, [res_blob], weights_blob, stats

    def decompress(
        self,
        header: ArchiveHeader,
        blocks_data: list[bytes],
        weights_blob: bytes,
        device: str | None = None,
    ) -> bytes:
        """Reconstruct file 100% losslessly on the target device (`cuda`, `cpu`, or `npu`)."""
        configure_determinism(42)
        target_device = device or header.backend_device or "cuda"
        p = header.params
        cfg = S4_PRESETS[str(p["preset"])]
        eff_arch = str(p["arch"])
        is_media = bool(p["is_media"])
        media_shape = tuple(p["media_shape"]) if p.get("media_shape") else None
        media_offset = int(p.get("media_offset", 0))
        raw_byte_len = int(p["raw_byte_len"])
        out_dim = int(p["out_dim"])
        ov_batch = int(p.get("ov_batch", 4096))
        res_coder = str(p["residual_coder"])
        res_raw_len = int(p["residual_raw_len"])

        eval_model = _build_inr_model(eff_arch, out_dim=out_dim, cfg=cfg).eval()
        unpack_load_inr(eval_model, weights_blob)

        if is_media and media_shape is not None:
            coords_np = _make_media_coords(media_shape[0], media_shape[1], media_shape[2])
        else:
            pad_len = ((raw_byte_len + out_dim - 1) // out_dim) * out_dim
            n_groups = max(1, pad_len // out_dim)
            coords_np = _make_1d_multiscale_coords(n_groups)

        preds_np = _infer_coords(eval_model, coords_np, device=target_device, ov_batch=ov_batch)
        pred_u8_flat = np.clip(np.rint(preds_np * 255.0), 0, 255).astype(np.uint8).reshape(-1)

        res_blob = blocks_data[0]
        if res_coder == "static_ac":
            res_raw = decode_static_bytes(res_blob, res_raw_len)
        else:
            res_raw = ZstdCodec.decompress_bytes(res_blob)

        if is_media and media_offset > 0:
            hdr_part = res_raw[:media_offset]
            res_u8 = np.frombuffer(res_raw[media_offset:], dtype=np.uint8)
            recon_u8 = ((pred_u8_flat[: len(res_u8)].astype(np.int16) + res_u8.astype(np.int16)) & 0xFF).astype(np.uint8)
            fwd_data = hdr_part + recon_u8.tobytes()
        else:
            res_u8 = np.frombuffer(res_raw, dtype=np.uint8)
            recon_u8 = ((pred_u8_flat[:raw_byte_len].astype(np.int16) + res_u8.astype(np.int16)) & 0xFF).astype(np.uint8)
            fwd_data = recon_u8.tobytes()

        prep = get_preprocessor(header.preprocess)
        out = bytes(prep.inverse(fwd_data, dict(header.preprocess_meta or {})))
        if len(out) != header.orig_size or sha256_bytes(out) != header.orig_sha256:
            raise ValueError("S4 SHA-256 verification failed after decompression")
        return out

    def compress_to_archive(self, data: bytes, out_path: str | Path, **kwargs) -> dict:
        """Compress bytes with S4 and write a .bzip archive."""
        header, blocks_data, weights_blob, stats = self.compress(data, **kwargs)
        stats["archive_bytes"] = write_archive(
            out_path, header, blocks_data, weights_blob=weights_blob
        )
        return stats

    def decompress_from_archive(self, arc_path: str | Path, device: str | None = None) -> bytes:
        """Read a .bzip archive and decompress via S4."""
        header, weights_blob, blocks_data = read_archive(arc_path)
        return self.decompress(
            header=header,
            blocks_data=blocks_data,
            weights_blob=weights_blob,
            device=device,
        )

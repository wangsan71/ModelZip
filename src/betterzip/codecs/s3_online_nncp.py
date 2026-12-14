"""S3 Codec: Zero-Prior Online Adaptive 256-Byte Transformer + Arithmetic Coding (NNCP-style)."""

from __future__ import annotations

import math
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from betterzip.core.archive import (
    ArchiveHeader,
    BlockRecord,
    crc32_bytes,
    read_archive,
    sha256_bytes,
    write_archive,
)
from betterzip.core.checkpoint import CheckpointManager
from betterzip.core.determinism import configure_determinism, stable_probs_from_logits
from betterzip.core.entropy import RangeCoderDecoder, RangeCoderEncoder
from betterzip.core.openvino_backend import OpenVINOStaticRunner
from betterzip.preprocessors import get_preprocessor

S3_PRESETS: dict[str, dict[str, int]] = {
    "small": {"d_model": 192, "n_heads": 4, "n_layers": 4, "d_ff": 512, "ctx_len": 96},
    "medium": {"d_model": 256, "n_heads": 4, "n_layers": 6, "d_ff": 768, "ctx_len": 128},
}


class CausalSelfAttention(nn.Module):
    """Standard deterministic multi-head causal self-attention (OpenVINO-friendly)."""

    def __init__(self, d_model: int, n_heads: int, ctx_len: int) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        mask = torch.triu(torch.full((ctx_len, ctx_len), -1e9), diagonal=1)
        self.register_buffer("causal_mask", mask.view(1, 1, ctx_len, ctx_len), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        qkv = self.qkv(x).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, T, D)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        scores = scores + self.causal_mask[:, :, :seq_len, :seq_len]
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        return self.proj(out)


class TransformerBlock(nn.Module):
    """Pre-norm causal Transformer block."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, ctx_len: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, ctx_len)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class ByteTransformerLM(nn.Module):
    """Native 256-byte causal Transformer language model with zero external priors."""

    def __init__(
        self,
        d_model: int = 192,
        n_heads: int = 4,
        n_layers: int = 4,
        d_ff: int = 512,
        ctx_len: int = 96,
    ) -> None:
        super().__init__()
        self.ctx_len = ctx_len
        self.tok_emb = nn.Embedding(256, d_model)
        self.pos_emb = nn.Embedding(ctx_len, d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff, ctx_len) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 256, bias=False)
        pos_ids = torch.arange(ctx_len, dtype=torch.long).unsqueeze(0)
        self.register_buffer("pos_ids", pos_ids, persistent=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        _, seq_len = input_ids.shape
        x = self.tok_emb(input_ids) + self.pos_emb(self.pos_ids[:, :seq_len])
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_f(x)
        return self.head(x)


def _pack_superblock(stream_lens: list[int], stream_blobs: list[bytes]) -> bytes:
    buf = bytearray()
    buf.extend(struct.pack("<I", len(stream_blobs)))
    for raw_len, blob in zip(stream_lens, stream_blobs):
        buf.extend(struct.pack("<II", raw_len, len(blob)))
    for blob in stream_blobs:
        buf.extend(blob)
    return bytes(buf)


def _unpack_superblock(blob: bytes) -> tuple[list[int], list[bytes]]:
    pos = 0
    (n_streams,) = struct.unpack_from("<I", blob, pos)
    pos += 4
    stream_lens: list[int] = []
    comp_lens: list[int] = []
    for _ in range(n_streams):
        rl, cl = struct.unpack_from("<II", blob, pos)
        pos += 8
        stream_lens.append(rl)
        comp_lens.append(cl)
    stream_blobs: list[bytes] = []
    for cl in comp_lens:
        stream_blobs.append(blob[pos : pos + cl])
        pos += cl
    return stream_lens, stream_blobs


def _split_into_streams(data: bytes, num_streams: int) -> list[bytes]:
    n = len(data)
    if n == 0:
        return []
    s = min(max(1, num_streams), n)
    base, rem = divmod(n, s)
    streams: list[bytes] = []
    off = 0
    for i in range(s):
        sz = base + (1 if i < rem else 0)
        streams.append(data[off : off + sz])
        off += sz
    return streams


def _build_predict_batch(histories: list[list[int]], ctx_len: int, device: str) -> torch.Tensor:
    s = len(histories)
    arr = np.zeros((s, ctx_len), dtype=np.int64)
    for idx, hist in enumerate(histories):
        tail = hist[-ctx_len:]
        if tail:
            arr[idx, ctx_len - len(tail) :] = tail
    return torch.from_numpy(arr).to(device)


def _build_train_batch(
    histories: list[list[int]],
    new_counts: list[int],
    ctx_len: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    s = len(histories)
    inp = np.zeros((s, ctx_len), dtype=np.int64)
    tgt = np.full((s, ctx_len), -100, dtype=np.int64)
    valid_targets = 0
    for idx, (hist, c_new) in enumerate(zip(histories, new_counts)):
        if c_new <= 0 or len(hist) < 2:
            continue
        seq = hist[-(ctx_len + 1) :]
        inp_seq = seq[:-1]
        tgt_seq = seq[1:]
        w = len(inp_seq)
        off = ctx_len - w
        inp[idx, off:] = inp_seq
        # Only compute loss on the newly coded `c_new` tail bytes
        active_new = min(c_new, w)
        tgt[idx, ctx_len - active_new :] = tgt_seq[-active_new:]
        valid_targets += active_new
    return torch.from_numpy(inp).to(device), torch.from_numpy(tgt).to(device), valid_targets


def _run_superblock(
    *,
    mode: str,
    sb_idx: int,
    sb_bytes: bytes | None,
    sb_blob: bytes | None,
    preset: str,
    num_streams: int,
    micro_chunk: int,
    lr: float,
    min_prob: float,
    device: str,
) -> tuple[bytes, dict[str, Any]]:
    configure_determinism(42 + sb_idx)
    cfg = S3_PRESETS[preset]
    ctx_len = cfg["ctx_len"]
    model = ByteTransformerLM(**cfg).to(device).float()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    if mode == "encode":
        assert sb_bytes is not None
        streams = _split_into_streams(sb_bytes, num_streams)
        stream_lens = [len(st) for st in streams]
        s_cnt = len(streams)
        encoders = [RangeCoderEncoder() for _ in range(s_cnt)]
    else:
        assert sb_blob is not None
        stream_lens, stream_blobs = _unpack_superblock(sb_blob)
        s_cnt = len(stream_lens)
        decoders = [RangeCoderDecoder(b) for b in stream_blobs]
        decoded_streams = [bytearray() for _ in range(s_cnt)]

    if s_cnt == 0:
        out_data = _pack_superblock([], []) if mode == "encode" else b""
        return out_data, {"first_loss": 0.0, "last_loss": 0.0, "steps": 0}

    histories: list[list[int]] = [[0] for _ in range(s_cnt)]
    max_len = max(stream_lens)
    losses: list[float] = []

    for step_start in range(0, max_len, micro_chunk):
        model.eval()
        new_counts = [0] * s_cnt
        with torch.no_grad():
            for t in range(micro_chunk):
                pos = step_start + t
                if pos >= max_len:
                    break
                x = _build_predict_batch(histories, ctx_len, device)
                logits = model(x)[:, -1, :]
                probs = stable_probs_from_logits(logits, min_prob=min_prob)
                for s_i in range(s_cnt):
                    if pos < stream_lens[s_i]:
                        if mode == "encode":
                            sym = int(streams[s_i][pos])
                            encoders[s_i].encode_step(sym, probs[s_i])
                        else:
                            sym = decoders[s_i].decode_step(probs[s_i])
                            decoded_streams[s_i].append(sym)
                        histories[s_i].append(sym)
                        if len(histories[s_i]) > ctx_len + 2:
                            histories[s_i] = histories[s_i][-(ctx_len + 2) :]
                        new_counts[s_i] += 1

        # Synchronized online training step (both encoder and decoder share exact true bytes)
        inp_t, tgt_t, valid = _build_train_batch(histories, new_counts, ctx_len, device)
        if valid > 0:
            model.train()
            optimizer.zero_grad(set_to_none=True)
            logits_tr = model(inp_t)
            loss = F.cross_entropy(logits_tr.view(-1, 256), tgt_t.view(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.item()))

    meta = {
        "first_loss": losses[0] if losses else 0.0,
        "last_loss": losses[-1] if losses else 0.0,
        "mean_loss": float(np.mean(losses)) if losses else 0.0,
        "steps": len(losses),
    }
    if mode == "encode":
        bitstreams = [enc.finish() for enc in encoders]
        return _pack_superblock(stream_lens, bitstreams), meta
    return b"".join(bytes(ds) for ds in decoded_streams), meta


class S3OnlineNncpCodec:
    """Zero-prior online adaptive 256-byte Transformer + range coder."""

    codec_name = "s3_online_nncp"

    def compress(
        self,
        data: bytes,
        device: str = "cuda",
        preset: str = "small",
        num_streams: int = 16,
        micro_chunk: int = 16,
        lr: float = 5e-4,
        min_prob: float = 1e-6,
        superblock_bytes: int = 4 * 1024 * 1024,
        preprocess_name: str = "none",
        preprocess_meta: dict | None = None,
        checkpoint_dir: str | Path | None = None,
    ) -> tuple[ArchiveHeader, list[bytes], bytes, dict]:
        """Compress arbitrary bytes via online adaptation with zero external model."""
        t0 = time.perf_counter()
        if preset not in S3_PRESETS:
            raise ValueError(f"Unknown S3 preset: {preset!r}")

        prep = get_preprocessor(preprocess_name)
        fwd_data, prep_meta = prep.forward(data)
        stored_meta = dict(prep_meta)
        if preprocess_meta:
            stored_meta.update(preprocess_meta)

        if len(fwd_data) == 0:
            sb_slices = [b""]
        else:
            sb_slices = [
                fwd_data[i : i + superblock_bytes]
                for i in range(0, len(fwd_data), superblock_bytes)
            ]

        ckpt = CheckpointManager(checkpoint_dir) if checkpoint_dir is not None else None
        blocks_data: list[bytes] = []
        block_records: list[BlockRecord] = []
        all_first: list[float] = []
        all_last: list[float] = []

        offset = 0
        for sb_idx, sb_bytes in enumerate(sb_slices):
            if ckpt is not None and ckpt.has_block(sb_idx):
                blob, meta = ckpt.load_block(sb_idx)
            else:
                blob, meta = _run_superblock(
                    mode="encode",
                    sb_idx=sb_idx,
                    sb_bytes=sb_bytes,
                    sb_blob=None,
                    preset=preset,
                    num_streams=num_streams,
                    micro_chunk=micro_chunk,
                    lr=lr,
                    min_prob=min_prob,
                    device=device,
                )
                if ckpt is not None:
                    ckpt.save_block(sb_idx, blob, meta)

            blocks_data.append(blob)
            block_records.append(
                BlockRecord(
                    idx=sb_idx,
                    raw_len=len(sb_bytes),
                    comp_len=len(blob),
                    crc32=crc32_bytes(blob),
                    offset=offset,
                )
            )
            offset += len(blob)
            if meta.get("steps", 0) > 0:
                all_first.append(float(meta["first_loss"]))
                all_last.append(float(meta["last_loss"]))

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
                "num_streams": int(num_streams),
                "micro_chunk": int(micro_chunk),
                "lr": float(lr),
                "min_prob": float(min_prob),
                "superblock_bytes": int(superblock_bytes),
            },
            preprocess_meta=stored_meta,
            weights_blob_len=0,
            blocks=block_records,
        )
        stats = {
            "elapsed_s": time.perf_counter() - t0,
            "weights_bytes": 0,
            "bitstream_bytes": sum(len(b) for b in blocks_data),
            "base_model_bytes": 0,
            "first_loss": all_first[0] if all_first else 0.0,
            "last_loss": all_last[-1] if all_last else 0.0,
        }
        return header, blocks_data, b"", stats

    def decompress(
        self,
        header: ArchiveHeader,
        blocks_data: list[bytes],
        weights_blob: bytes = b"",
        device: str | None = None,
        checkpoint_dir: str | Path | None = None,
    ) -> bytes:
        """Decompress S3 archive using the identical online adaptation loop."""
        target_device = device or header.backend_device or "cuda"
        p = header.params
        preset = str(p["preset"])
        num_streams = int(p["num_streams"])
        micro_chunk = int(p["micro_chunk"])
        lr = float(p["lr"])
        min_prob = float(p.get("min_prob", 1e-6))

        ckpt = CheckpointManager(checkpoint_dir) if checkpoint_dir is not None else None
        parts: list[bytes] = []
        for sb_idx, blob in enumerate(blocks_data):
            if ckpt is not None and ckpt.has_block(sb_idx):
                sb_out, _ = ckpt.load_block(sb_idx)
            else:
                sb_out, _ = _run_superblock(
                    mode="decode",
                    sb_idx=sb_idx,
                    sb_bytes=None,
                    sb_blob=blob,
                    preset=preset,
                    num_streams=num_streams,
                    micro_chunk=micro_chunk,
                    lr=lr,
                    min_prob=min_prob,
                    device=target_device,
                )
                if ckpt is not None:
                    ckpt.save_block(sb_idx, sb_out, {"raw_len": len(sb_out)})
            parts.append(sb_out)

        fwd_data = b"".join(parts)
        prep = get_preprocessor(header.preprocess)
        out = bytes(prep.inverse(fwd_data, dict(header.preprocess_meta or {})))
        if len(out) != header.orig_size or sha256_bytes(out) != header.orig_sha256:
            raise ValueError("S3 SHA-256 verification failed after decompression")
        return out

    def compress_to_archive(self, data: bytes, out_path: str | Path, **kwargs) -> dict:
        """Compress bytes with S3 and write a .bzip archive."""
        header, blocks_data, weights_blob, stats = self.compress(data, **kwargs)
        stats["archive_bytes"] = write_archive(
            out_path, header, blocks_data, weights_blob=weights_blob
        )
        return stats

    def decompress_from_archive(
        self,
        arc_path: str | Path,
        device: str | None = None,
        checkpoint_dir: str | Path | None = None,
    ) -> bytes:
        """Read a .bzip archive and decompress via S3."""
        header, weights_blob, blocks_data = read_archive(arc_path)
        return self.decompress(
            header=header,
            blocks_data=blocks_data,
            weights_blob=weights_blob,
            device=device,
            checkpoint_dir=checkpoint_dir,
        )


def benchmark_s3_openvino(
    preset: str = "small",
    device: str = "npu",
    batch_size: int = 16,
) -> dict[str, Any]:
    """Benchmark static-window ByteTransformerLM inference on OpenVINO (NPU/CPU/iGPU)."""
    cfg = S3_PRESETS[preset]
    ctx_len = cfg["ctx_len"]
    configure_determinism(42)
    model = ByteTransformerLM(**cfg).eval()
    try:
        runner = OpenVINOStaticRunner(
            model,
            example_shape=(batch_size, ctx_len),
            device=device,
            input_dtype=torch.long,
        )
        sample = np.random.default_rng(0).integers(
            0, 256, size=(batch_size, ctx_len), dtype=np.int64
        )
        _ = runner.predict_batched(sample)
        latencies_ms: list[float] = []
        for _ in range(5):
            t0 = time.perf_counter()
            _ = runner.predict_batched(sample)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        med = float(np.median(latencies_ms))
        return {
            "device": device,
            "preset": preset,
            "batch_size": batch_size,
            "ctx_len": ctx_len,
            "ok": True,
            "ms_per_batch": med,
            "steps_per_s": float(batch_size * 1000.0 / med) if med > 0 else 0.0,
            "error": None,
        }
    except Exception as exc:
        return {
            "device": device,
            "preset": preset,
            "batch_size": batch_size,
            "ctx_len": ctx_len,
            "ok": False,
            "ms_per_batch": None,
            "steps_per_s": None,
            "error": f"{type(exc).__name__}: {exc}",
        }

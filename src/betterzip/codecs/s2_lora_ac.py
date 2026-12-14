"""S2 Codec: Base LLM + File-Specific INT8 Quantized LoRA + Lockstep Arithmetic Coding."""

from __future__ import annotations

import struct
import time
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model

from betterzip.codecs.baselines import ZstdCodec
from betterzip.codecs.s1_llm_ac import (
    S1LlmAcCodec,
    decode_token_sequence_blocks,
    encode_raw_bytes_to_ids,
    encode_token_sequence_blocks,
    estimate_model_disk_bytes,
)
from betterzip.preprocessors import get_preprocessor
from betterzip.core.archive import (
    ArchiveHeader,
    BlockRecord,
    read_archive,
    sha256_bytes,
    write_archive,
)
from betterzip.core.checkpoint import CheckpointManager
from betterzip.core.determinism import configure_determinism

_LORA_MAGIC = b"LORAQ001"


def _canonical_lora_key(param_name: str) -> tuple[str, str]:
    """Extract (target_module_path, 'A'|'B') from a PEFT parameter name."""
    # Example: base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight
    clean = param_name
    if clean.startswith("base_model.model."):
        clean = clean[len("base_model.model.") :]
    if ".lora_A." in clean:
        mod_path = clean.split(".lora_A.", 1)[0]
        return mod_path, "A"
    if ".lora_B." in clean:
        mod_path = clean.split(".lora_B.", 1)[0]
        return mod_path, "B"
    raise ValueError(f"Unexpected LoRA parameter name: {param_name}")


def quantize_pack_lora(peft_model: torch.nn.Module) -> bytes:
    """Quantize trainable LoRA A/B matrices to per-row symmetric INT8 and zstd-pack."""
    tensors: list[tuple[str, torch.Tensor]] = []
    for name, param in peft_model.named_parameters():
        if param.requires_grad and ("lora_A" in name or "lora_B" in name):
            mod_path, kind = _canonical_lora_key(name)
            tensors.append((f"{mod_path}.{kind}", param.detach().float().cpu()))
    tensors.sort(key=lambda item: item[0])

    buf = bytearray()
    buf.extend(_LORA_MAGIC)
    buf.extend(struct.pack("<I", len(tensors)))

    for full_name, w in tensors:
        if w.ndim != 2:
            raise ValueError(f"Expected 2D LoRA tensor for {full_name}, got shape {w.shape}")
        rows, cols = w.shape
        row_max = w.abs().amax(dim=1, keepdim=True)
        scales_fp16 = (row_max / 127.0).clamp(min=1e-8).to(torch.float16)
        q_int8 = torch.round(w / scales_fp16.float()).clamp(-127, 127).to(torch.int8)

        name_bytes = full_name.encode("utf-8")
        buf.extend(struct.pack("<H", len(name_bytes)))
        buf.extend(name_bytes)
        buf.extend(struct.pack("<II", rows, cols))
        buf.extend(scales_fp16.contiguous().numpy().astype("<f2").tobytes())
        buf.extend(q_int8.contiguous().numpy().astype("i1").tobytes())

    return ZstdCodec.compress_bytes(bytes(buf), level=19)


def unpack_dequantize_lora(weights_blob: bytes) -> dict[str, dict[str, torch.Tensor]]:
    """Decompress and dequantize INT8 LoRA weights into {module_path: {'A': t, 'B': t}}."""
    raw = ZstdCodec.decompress_bytes(weights_blob)
    if len(raw) < 12 or raw[:8] != _LORA_MAGIC:
        raise ValueError("Invalid quantized LoRA weights blob magic")
    pos = 8
    (num_tensors,) = struct.unpack_from("<I", raw, pos)
    pos += 4

    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for _ in range(num_tensors):
        (name_len,) = struct.unpack_from("<H", raw, pos)
        pos += 2
        full_name = raw[pos : pos + name_len].decode("utf-8")
        pos += name_len
        rows, cols = struct.unpack_from("<II", raw, pos)
        pos += 8

        scales_nbytes = rows * 2
        q_nbytes = rows * cols
        scales = np.frombuffer(raw, dtype="<f2", count=rows, offset=pos).copy()
        pos += scales_nbytes
        q_arr = np.frombuffer(raw, dtype="i1", count=q_nbytes, offset=pos).reshape(rows, cols).copy()
        pos += q_nbytes

        deq = torch.from_numpy(q_arr.astype(np.float32)) * torch.from_numpy(
            scales.astype(np.float32)
        )[:, None]
        mod_path, kind = full_name.rsplit(".", 1)
        pairs.setdefault(mod_path, {})[kind] = deq

    return pairs


def apply_quantized_lora_deltas(
    base_model: torch.nn.Module,
    weights_blob: bytes,
    lora_alpha: float,
    lora_rank: int,
    device: str,
) -> list[tuple[torch.nn.Parameter, torch.Tensor]]:
    """Merge dequantized LoRA deltas into base_model in-place; return backups to restore."""
    pairs = unpack_dequantize_lora(weights_blob)
    modules = dict(base_model.named_modules())
    scaling = float(lora_alpha) / float(lora_rank)
    backups: list[tuple[torch.nn.Parameter, torch.Tensor]] = []

    for mod_path in sorted(pairs):
        ab = pairs[mod_path]
        if "A" not in ab or "B" not in ab:
            raise ValueError(f"Incomplete LoRA pair for {mod_path}")
        if mod_path not in modules:
            raise KeyError(f"Target module {mod_path!r} not found in base model")
        mod = modules[mod_path]
        w_param = mod.weight
        backups.append((w_param, w_param.data.detach().clone()))

        a_mat = ab["A"].to(device=device, dtype=torch.float32)
        b_mat = ab["B"].to(device=device, dtype=torch.float32)
        delta = scaling * (b_mat @ a_mat)
        with torch.no_grad():
            w_param.data.copy_((w_param.data.float() + delta).to(w_param.dtype))

    return backups


def restore_model_weights(backups: list[tuple[torch.nn.Parameter, torch.Tensor]]) -> None:
    """Restore saved original weights onto base_model."""
    with torch.no_grad():
        for w_param, orig_data in backups:
            w_param.data.copy_(orig_data)


class S2LoraAcCodec:
    """Base LLM + file-specific quantized LoRA + lockstep arithmetic coding."""

    DEFAULT_MODEL = S1LlmAcCodec.DEFAULT_MODEL

    def _train_lora(
        self,
        base_model: torch.nn.Module,
        token_ids: list[int],
        seed_id: int,
        lora_rank: int,
        lora_alpha: int,
        lora_steps: int,
        train_seq_len: int,
        train_batch_size: int,
        lr: float,
        device: str,
    ) -> tuple[torch.nn.Module, bytes, float]:
        configure_determinism(42)
        lora_cfg = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
        )
        peft_model = get_peft_model(base_model, lora_cfg)
        peft_model.train()

        seq = [seed_id] + token_ids
        n_tok = len(seq)
        seq_len = min(train_seq_len, max(8, n_tok))
        if n_tok <= seq_len:
            windows = [seq]
        else:
            stride = max(1, (n_tok - seq_len) // max(1, lora_steps * train_batch_size))
            starts = list(range(0, n_tok - seq_len + 1, stride))
            if not starts:
                starts = [0]
            windows = [seq[s : s + seq_len] for s in starts]

        trainable = [p for p in peft_model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, lora_steps), eta_min=lr * 0.1
        )

        rng = np.random.default_rng(42)
        last_loss = 0.0
        for _ in range(lora_steps):
            chosen = rng.integers(0, len(windows), size=min(train_batch_size, len(windows)))
            batch = torch.tensor([windows[int(i)] for i in chosen], dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            out = peft_model(input_ids=batch, labels=batch)
            loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            last_loss = float(loss.item())

        weights_blob = quantize_pack_lora(peft_model)
        clean_base = peft_model.unload()
        clean_base.eval()
        return clean_base, weights_blob, last_loss

    def compress(
        self,
        data: bytes,
        device: str = "cuda",
        model_name: str = DEFAULT_MODEL,
        block_tokens: int = 512,
        batch_size: int = 32,
        min_prob: float = 1e-6,
        lora_rank: int = 8,
        lora_alpha: int | None = None,
        lora_steps: int = 60,
        lora_lr: float = 3e-4,
        train_batch_size: int = 4,
        checkpoint_dir: Path | None = None,
        preprocess_name: str = "none",
        preprocess_meta: dict | None = None,
        model=None,
        tokenizer=None,
    ) -> tuple[ArchiveHeader, list[bytes], bytes, dict]:
        """Train file-specific LoRA, INT8-quantize & merge it, then arithmetic-code."""
        t0 = time.perf_counter()
        configure_determinism(42)
        if lora_alpha is None:
            lora_alpha = lora_rank * 2

        if model is None or tokenizer is None:
            model, tokenizer = S1LlmAcCodec.load_model_and_tokenizer(model_name, device)
        else:
            model.eval()

        prep_name = str(preprocess_name or "none")
        prep = get_preprocessor(prep_name)
        fwd_data, prep_meta = prep.forward(data)
        stored_meta = dict(prep_meta)
        if preprocess_meta:
            merged = dict(preprocess_meta)
            merged.update(prep_meta)
            stored_meta = merged

        base_model_bytes = estimate_model_disk_bytes(model_name, model)
        token_ids = encode_raw_bytes_to_ids(tokenizer, fwd_data)
        seed_id = int(tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 151643)

        ckpt_mgr = CheckpointManager(checkpoint_dir) if checkpoint_dir is not None else None
        cached_weights = ckpt_mgr.load_weights() if ckpt_mgr is not None else None

        if cached_weights is not None:
            weights_blob = cached_weights
            train_loss = 0.0
            clean_base = model
        else:
            clean_base, weights_blob, train_loss = self._train_lora(
                base_model=model,
                token_ids=token_ids,
                seed_id=seed_id,
                lora_rank=lora_rank,
                lora_alpha=lora_alpha,
                lora_steps=lora_steps,
                train_seq_len=min(512, max(64, block_tokens)),
                train_batch_size=train_batch_size,
                lr=lora_lr,
                device=device,
            )
            if ckpt_mgr is not None:
                ckpt_mgr.save_weights(weights_blob)

        blocks_tok = [
            token_ids[i : i + block_tokens] for i in range(0, len(token_ids), block_tokens)
        ]
        backups = apply_quantized_lora_deltas(
            clean_base, weights_blob, lora_alpha=lora_alpha, lora_rank=lora_rank, device=device
        )
        try:
            blocks_data = encode_token_sequence_blocks(
                clean_base,
                blocks_tok,
                batch_size=batch_size,
                seed_id=seed_id,
                min_prob=min_prob,
                device=device,
                checkpoint_dir=checkpoint_dir,
                ckpt_kind="s2_bitstream",
            )
        finally:
            restore_model_weights(backups)

        block_records = [
            BlockRecord(idx=i, raw_len=len(bt), comp_len=len(bd), crc32=0, offset=0)
            for i, (bt, bd) in enumerate(zip(blocks_tok, blocks_data))
        ]
        header = ArchiveHeader(
            codec="s2",
            preprocess=prep_name,
            orig_size=len(data),
            orig_sha256=sha256_bytes(data),
            base_model=model_name,
            base_model_bytes=base_model_bytes,
            backend_device=device,
            params={
                "block_tokens": block_tokens,
                "batch_size": batch_size,
                "min_prob": min_prob,
                "seed_id": seed_id,
                "total_tokens": len(token_ids),
                "lora_rank": lora_rank,
                "lora_alpha": lora_alpha,
                "lora_steps": lora_steps,
            },
            preprocess_meta=stored_meta,
            weights_blob_len=len(weights_blob),
            blocks=block_records,
        )
        stats = {
            "elapsed_s": time.perf_counter() - t0,
            "weights_bytes": len(weights_blob),
            "bitstream_bytes": sum(len(b) for b in blocks_data),
            "base_model_bytes": base_model_bytes,
            "tokens_count": len(token_ids),
            "train_loss": train_loss,
        }
        return header, blocks_data, weights_blob, stats

    def decompress(
        self,
        header: ArchiveHeader,
        blocks_data: list[bytes],
        weights_blob: bytes,
        device: str | None = None,
        checkpoint_dir: Path | None = None,
        model=None,
        tokenizer=None,
    ) -> bytes:
        """Dequantize LoRA from archive, merge onto base model, and lockstep-decode."""
        configure_determinism(42)
        target_device = device or header.backend_device or "cuda"
        model_name = header.base_model or self.DEFAULT_MODEL
        if model is None or tokenizer is None:
            model, tokenizer = S1LlmAcCodec.load_model_and_tokenizer(model_name, target_device)
        else:
            model.eval()

        p = header.params
        lora_rank = int(p["lora_rank"])
        lora_alpha = int(p["lora_alpha"])
        batch_size = int(p.get("batch_size", 32))
        min_prob = float(p.get("min_prob", 1e-6))
        seed_id = int(p["seed_id"])
        block_lens = [blk.raw_len for blk in header.blocks]

        backups = apply_quantized_lora_deltas(
            model, weights_blob, lora_alpha=lora_alpha, lora_rank=lora_rank, device=target_device
        )
        try:
            block_bytes = decode_token_sequence_blocks(
                model,
                tokenizer,
                blocks_data,
                block_lens,
                batch_size=batch_size,
                seed_id=seed_id,
                min_prob=min_prob,
                device=target_device,
                checkpoint_dir=checkpoint_dir,
            )
        finally:
            restore_model_weights(backups)

        fwd_data = b"".join(block_bytes)
        prep = get_preprocessor(header.preprocess)
        raw = bytes(prep.inverse(fwd_data, dict(header.preprocess_meta or {})))
        if len(raw) != header.orig_size or sha256_bytes(raw) != header.orig_sha256:
            raise ValueError("S2 SHA-256 verification failed after decompression")
        return raw

    def compress_to_archive(self, data: bytes, out_path: str | Path, **kwargs) -> dict:
        """Compress bytes with S2 and write a .bzip archive."""
        header, blocks_data, weights_blob, stats = self.compress(data, **kwargs)
        archive_bytes = write_archive(out_path, header, blocks_data, weights_blob=weights_blob)
        stats["archive_bytes"] = archive_bytes
        return stats

    def decompress_from_archive(
        self,
        arc_path: str | Path,
        device: str | None = None,
        checkpoint_dir: Path | None = None,
        model=None,
        tokenizer=None,
    ) -> bytes:
        """Read a .bzip archive and decompress via S2."""
        header, weights_blob, blocks_data = read_archive(arc_path)
        return self.decompress(
            header=header,
            blocks_data=blocks_data,
            weights_blob=weights_blob,
            device=device,
            checkpoint_dir=checkpoint_dir,
            model=model,
            tokenizer=tokenizer,
        )

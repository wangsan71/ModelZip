"""S1 codec: frozen causal LLM + arithmetic (range) coding.

The codec is lossless for arbitrary byte strings.  Tokenization uses a direct
bijection between raw bytes and the byte-level BPE vocabulary of the causal LM
(never relying on UTF-8 decoding), and the arithmetic coder runs in a strictly
deterministic lockstep block-batch KV-cache loop so that compress and
decompress evaluate the model with identical tensor shapes and identical
floating-point operations.
"""

from __future__ import annotations

import functools
import gc
import os
import re
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..core.archive import (
    ArchiveHeader,
    BlockRecord,
    crc32_bytes,
    read_archive,
    sha256_bytes,
    write_archive,
)
from ..core.checkpoint import CheckpointManager
from ..core.determinism import configure_determinism
from ..core.entropy import RangeCoderDecoder, RangeCoderEncoder
from ..preprocessors import get_preprocessor

DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-Coder-0.5B"
DEFAULT_SEED_ID = 151643
DEFAULT_BLOCK_TOKENS = 512
DEFAULT_BATCH_SIZE = 32
DEFAULT_MIN_PROB = 1e-6
DEFAULT_TOP_K = 512

# Lazy cache of uniform fallback Categorical models keyed by (hi_bins, lo_bins)
_TAIL_MODEL_CACHE: dict[tuple[int, int], tuple[Any, Any]] = {}


def _get_tail_uniform_models(vocab_size: int, radix: int = 512) -> tuple[Any, Any]:
    import constriction

    hi_bins = (int(vocab_size) + radix - 1) // radix
    key = (hi_bins, radix)
    cached = _TAIL_MODEL_CACHE.get(key)
    if cached is not None:
        return cached
    p_hi = np.full(hi_bins, 1.0 / hi_bins, dtype=np.float64)
    p_lo = np.full(radix, 1.0 / radix, dtype=np.float64)
    m_hi = constriction.stream.model.Categorical(p_hi, perfect=False)
    m_lo = constriction.stream.model.Categorical(p_lo, perfect=False)
    _TAIL_MODEL_CACHE[key] = (m_hi, m_lo)
    return m_hi, m_lo

# Partition raw bytes losslessly.  The final ``.`` alternative (with DOTALL)
# guarantees that every byte belongs to exactly one piece.
_BYTE_PIECE_RE = re.compile(rb" ?[A-Za-z_]+|[0-9]{1,3}|\s+|.", re.DOTALL)
_MAX_PIECE_BYTES = 256


class _HybridMethod:
    """Descriptor allowing a method to be called on a class or an instance.

    ``Codec.compress(data, ...)`` creates a default instance and invokes the
    method; ``Codec(...).compress(data, ...)`` uses that instance's defaults.
    """

    def __init__(self, func):
        self.func = func
        functools.update_wrapper(self, func)

    def __get__(self, obj, objtype=None):
        if obj is None:
            obj = objtype()
        return self.func.__get__(obj, type(obj))


def bytes_to_unicode() -> dict[int, str]:
    """Return the GPT-2 256-entry byte-to-printable-unicode bijection."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {int(b): chr(int(c)) for b, c in zip(bs, cs)}


B2U: dict[int, str] = bytes_to_unicode()
U2B: dict[str, int] = {ch: b for b, ch in B2U.items()}


def _split_byte_pieces(data: bytes) -> list[bytes]:
    """Split bytes into pieces (each <= 256 bytes) covering 100% of input."""
    if not data:
        return []
    pieces: list[bytes] = []
    for match in _BYTE_PIECE_RE.finditer(data):
        piece = match.group(0)
        if len(piece) > _MAX_PIECE_BYTES:
            for start in range(0, len(piece), _MAX_PIECE_BYTES):
                pieces.append(piece[start : start + _MAX_PIECE_BYTES])
        else:
            pieces.append(piece)
    if b"".join(pieces) != data:
        raise RuntimeError("Byte splitting failed to cover input losslessly")
    return pieces


def _get_bpe_model(tokenizer: Any) -> Any:
    """Return the underlying fast-tokenizer BPE model."""
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        backend = getattr(tokenizer, "_tokenizer", None)
    if backend is not None:
        model = getattr(backend, "model", None)
        if model is not None:
            return model
    raise RuntimeError("Tokenizer does not expose a fast ByteLevel BPE model")


def encode_raw_bytes_to_ids(tokenizer: Any, data: bytes) -> list[int]:
    """Bijectively encode arbitrary raw bytes into byte-level BPE token IDs."""
    raw = bytes(data)
    if len(raw) == 0:
        return []
    bpe_model = _get_bpe_model(tokenizer)
    ids: list[int] = []
    for piece in _split_byte_pieces(raw):
        mapped = "".join(B2U[b] for b in piece)
        toks = bpe_model.tokenize(mapped)
        if toks:
            ids.extend(int(tok.id) for tok in toks)
            continue
        # Defensive fallback: tokenize one mapped character at a time.
        for ch in mapped:
            sub = bpe_model.tokenize(ch)
            if not sub:
                raise RuntimeError(
                    f"BPE tokenizer produced no tokens for byte piece {piece!r}"
                )
            ids.extend(int(tok.id) for tok in sub)
    return ids


def decode_ids_to_raw_bytes(tokenizer: Any, token_ids: list[int]) -> bytes:
    """Bijectively decode byte-level BPE token IDs back into raw bytes."""
    ids = [int(t) for t in token_ids]
    if not ids:
        return b""
    tokens = tokenizer.convert_ids_to_tokens(ids)
    if isinstance(tokens, str):
        tokens = [tokens]
    out = bytearray()
    for tok in tokens:
        if tok is None:
            raise ValueError("Unknown token ID while decoding raw bytes")
        for ch in str(tok):
            b = U2B.get(ch)
            if b is None:
                raise ValueError(
                    f"Token {tok!r} contains non-byte-level character {ch!r}"
                )
            out.append(b)
    return bytes(out)


def _sum_weight_file_sizes(root: Path) -> int:
    total = 0
    try:
        if not root.exists():
            return 0
        for path in root.rglob("*"):
            try:
                if not path.is_file():
                    continue
                if path.suffix.lower() in {".safetensors", ".bin"}:
                    total += int(path.stat().st_size)
            except OSError:
                continue
    except OSError:
        return 0
    return int(total)


def estimate_model_disk_bytes(model_name: str, model: torch.nn.Module) -> int:
    """Estimate on-disk size of a HF model from cache, else from parameters."""
    best = 0
    try:
        local_path = Path(str(model_name))
        if local_path.is_dir():
            best = max(best, _sum_weight_file_sizes(local_path))
    except OSError:
        best = 0

    if best == 0:
        repo_name = "models--" + str(model_name).replace("/", "--")
        hub_dirs: list[Path] = []
        hf_home = os.environ.get("HF_HOME")
        if hf_home:
            hub_dirs.append(Path(hf_home) / "hub")
        hub_cache = os.environ.get("HUGGINGFACE_HUB_CACHE")
        if hub_cache:
            hub_dirs.append(Path(hub_cache))
        transformers_cache = os.environ.get("TRANSFORMERS_CACHE")
        if transformers_cache:
            hub_dirs.append(Path(transformers_cache))
        try:
            hub_dirs.append(Path.home() / ".cache" / "huggingface" / "hub")
        except Exception:
            pass

        for hub in hub_dirs:
            try:
                repo_dir = hub / repo_name
                if not repo_dir.is_dir():
                    continue
                snapshots = repo_dir / "snapshots"
                if snapshots.is_dir():
                    for snap in sorted(snapshots.iterdir()):
                        if snap.is_dir():
                            best = max(best, _sum_weight_file_sizes(snap))
                else:
                    best = max(best, _sum_weight_file_sizes(repo_dir))
            except OSError:
                continue

    if best > 0:
        return int(best)

    try:
        return int(
            sum(int(p.numel()) * int(p.element_size()) for p in model.parameters())
        )
    except Exception:
        return 0


def normalize_probs_2d_f64(
    probs_np: np.ndarray | torch.Tensor,
    min_prob: float = DEFAULT_MIN_PROB,
) -> np.ndarray:
    """Clamp probabilities to ``min_prob`` and renormalize rows in float64."""
    if isinstance(probs_np, torch.Tensor):
        arr = probs_np.detach().to(device="cpu", dtype=torch.float64).numpy()
    else:
        arr = np.asarray(probs_np, dtype=np.float64)
    arr = np.array(arr, dtype=np.float64, copy=True)

    was_1d = arr.ndim == 1
    if was_1d:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[-1] == 0:
        raise ValueError(f"Expected 2D non-empty probabilities, got {arr.shape}")

    vocab = arr.shape[-1]
    eps = float(min_prob)
    if not np.isfinite(eps) or eps <= 0.0:
        eps = 1e-12
    if eps * vocab >= 1.0:
        eps = 0.5 / vocab

    arr = np.where(np.isfinite(arr), arr, 0.0)
    arr = np.clip(arr, eps, None)
    sums = arr.sum(axis=1, keepdims=True)
    arr = arr / sums
    if was_1d:
        return np.ascontiguousarray(arr[0], dtype=np.float64)
    return np.ascontiguousarray(arr, dtype=np.float64)


def resolve_model_dtype(device: str) -> torch.dtype:
    """Return ``bfloat16`` on CUDA and ``float32`` on CPU."""
    return torch.bfloat16 if str(device).lower().startswith("cuda") else torch.float32


def load_tokenizer(model_name: str = DEFAULT_MODEL_NAME) -> Any:
    """Load the HuggingFace tokenizer for ``model_name``."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_name)


def load_causal_model(
    model_name: str = DEFAULT_MODEL_NAME,
    device: str = "cuda",
) -> torch.nn.Module:
    """Load a causal LM in eval mode with the required dtype and sdpa impl."""
    from transformers import AutoModelForCausalLM

    dtype = resolve_model_dtype(device)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            attn_implementation="sdpa",
        )
    except (TypeError, ValueError) as exc:
        message = str(exc).lower()
        if (
            "torch_dtype" not in message
            and "dtype" not in message
            and "keyword" not in message
        ):
            raise
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=dtype,
            attn_implementation="sdpa",
        )
    model.to(device)
    model.eval()
    return model


def _get_seed_id(tokenizer: Any) -> int:
    eos = getattr(tokenizer, "eos_token_id", None)
    return int(eos or DEFAULT_SEED_ID)


def _release_cuda_cache(device: str | None = None) -> None:
    try:
        gc.collect()
    except Exception:
        pass
    if device is None or "cuda" in str(device).lower():
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def _split_token_blocks(token_ids: list[int], block_tokens: int) -> list[list[int]]:
    if block_tokens <= 0:
        raise ValueError("block_tokens must be positive")
    return [
        token_ids[start : start + block_tokens]
        for start in range(0, len(token_ids), block_tokens)
    ]


def _make_block_records(
    blocks_tokens: list[list[int]],
    blocks_data: list[bytes],
) -> list[BlockRecord]:
    records: list[BlockRecord] = []
    offset = 0
    for idx, (tokens, blob) in enumerate(zip(blocks_tokens, blocks_data)):
        records.append(
            BlockRecord(
                idx=idx,
                raw_len=len(tokens),
                comp_len=len(blob),
                crc32=crc32_bytes(blob),
                offset=offset,
            )
        )
        offset += len(blob)
    return records


def _run_lockstep_superbatch(
    model: torch.nn.Module,
    block_lens: list[int],
    *,
    mode: str,
    seed_id: int,
    min_prob: float,
    device: str,
    token_chunks: list[list[int]] | None = None,
    bitstreams: list[bytes] | None = None,
) -> list[bytes] | list[list[int]]:
    """Run one lockstep block-batch encode/decode pass over the model.

    Both directions execute the exact same ``(B_cur, 1)`` step-by-step
    KV-cache loop, including identical seeding/padding of inactive positions.
    """
    if mode not in ("encode", "decode"):
        raise ValueError(f"Unknown lockstep mode: {mode!r}")
    bsz = len(block_lens)
    if bsz == 0:
        return []
    lens = [int(x) for x in block_lens]
    if any(x < 0 for x in lens):
        raise ValueError("Block lengths must be non-negative")
    max_len = max(lens) if lens else 0
    seed = int(seed_id)

    encoders: list[RangeCoderEncoder] = []
    decoders: list[RangeCoderDecoder] = []
    work_tokens: list[list[int]] = []
    decoded_tokens: list[list[int]] = []

    if mode == "encode":
        if token_chunks is None or len(token_chunks) != bsz:
            raise ValueError("token_chunks must match block_lens")
        for b in range(bsz):
            if len(token_chunks[b]) != lens[b]:
                raise ValueError("Token chunk length does not match block length")
        encoders = [RangeCoderEncoder() for _ in range(bsz)]
        work_tokens = [[seed] * max_len for _ in range(bsz)]
        for b in range(bsz):
            work_tokens[b][: lens[b]] = [int(t) for t in token_chunks[b]]
    else:
        if bitstreams is None or len(bitstreams) != bsz:
            raise ValueError("bitstreams must match block_lens")
        if max_len > 0:
            decoders = [RangeCoderDecoder(bytes(bitstreams[b])) for b in range(bsz)]
        decoded_tokens = [[seed] * max_len for _ in range(bsz)]

    if max_len == 0:
        if mode == "encode":
            return [enc.finish() for enc in encoders]
        return [[] for _ in range(bsz)]

    dev = torch.device(device)
    prev_input = torch.full((bsz,), seed, dtype=torch.long, device=dev)
    past: Any = None
    top_k = DEFAULT_TOP_K
    tail_hi_model: Any = None
    tail_lo_model: Any = None

    with torch.no_grad():
        for step in range(max_len):
            cur_tok = prev_input.view(bsz, 1)
            cache_pos = torch.tensor([step], dtype=torch.long, device=dev)
            pos_ids = cache_pos.view(1, 1).expand(bsz, 1)
            try:
                out = model(
                    input_ids=cur_tok,
                    past_key_values=past,
                    use_cache=True,
                    cache_position=cache_pos,
                    position_ids=pos_ids,
                )
            except TypeError:
                out = model(
                    input_ids=cur_tok,
                    past_key_values=past,
                    use_cache=True,
                )
            past = getattr(out, "past_key_values", None)

            logits = out.logits[:, 0, :]
            vocab_size = int(logits.shape[-1])
            k_eff = min(top_k, vocab_size)
            if tail_hi_model is None:
                tail_hi_model, tail_lo_model = _get_tail_uniform_models(vocab_size, 512)

            probs_t = torch.softmax(logits.float(), dim=-1)
            top_probs, top_ids = torch.topk(probs_t, k=k_eff, dim=-1, largest=True, sorted=True)
            rest_prob = (1.0 - top_probs.sum(dim=-1, keepdim=True)).clamp(min=min_prob)
            cat_probs = torch.cat([top_probs, rest_prob], dim=-1)

            cat_np = normalize_probs_2d_f64(cat_probs.detach().to("cpu").numpy(), min_prob)
            top_ids_np = top_ids.detach().to("cpu").to(torch.int32).numpy()

            active = [b for b in range(bsz) if step < lens[b]]
            if mode == "encode":
                for b in active:
                    sym = int(work_tokens[b][step])
                    row_ids = top_ids_np[b]
                    matches = np.nonzero(row_ids == sym)[0]
                    if matches.size > 0:
                        encoders[b].encode_step(int(matches[0]), cat_np[b])
                    else:
                        encoders[b].encode_step(k_eff, cat_np[b])
                        encoders[b]._encoder.encode(sym // 512, tail_hi_model)
                        encoders[b]._encoder.encode(sym % 512, tail_lo_model)
            else:
                for b in active:
                    idx_dec = decoders[b].decode_step(cat_np[b])
                    if idx_dec < k_eff:
                        symbol = int(top_ids_np[b, idx_dec])
                    else:
                        hi = int(decoders[b]._decoder.decode(tail_hi_model))
                        lo = int(decoders[b]._decoder.decode(tail_lo_model))
                        symbol = hi * 512 + lo
                    decoded_tokens[b][step] = symbol

            if step + 1 < max_len:
                if mode == "encode":
                    next_vals = [
                        work_tokens[b][step] if step < lens[b] else seed
                        for b in range(bsz)
                    ]
                else:
                    next_vals = [
                        decoded_tokens[b][step] if step < lens[b] else seed
                        for b in range(bsz)
                    ]
                prev_input = torch.tensor(next_vals, dtype=torch.long, device=dev)

    if mode == "encode":
        return [enc.finish() for enc in encoders]
    return [decoded_tokens[b][: lens[b]] for b in range(bsz)]


def _load_ckpt_block(
    ckpt: CheckpointManager | None,
    idx: int,
    kind: str,
) -> bytes | None:
    if ckpt is None or not ckpt.has_block(idx):
        return None
    try:
        data, meta = ckpt.load_block(idx)
    except Exception:
        return None
    meta_kind = meta.get("kind") if isinstance(meta, dict) else None
    if meta_kind is not None and meta_kind != kind:
        return None
    return bytes(data)


def encode_token_sequence_blocks(
    model: torch.nn.Module,
    blocks: list[list[int]],
    *,
    batch_size: int,
    seed_id: int,
    min_prob: float,
    device: str,
    checkpoint_dir: str | Path | None = None,
    ckpt_kind: str = "bitstream",
) -> list[bytes]:
    """Encode all token blocks in deterministic super-batches of ``batch_size``."""
    n_blocks = len(blocks)
    if n_blocks == 0:
        return []
    if int(batch_size) <= 0:
        raise ValueError("batch_size must be positive")
    batch_size = int(batch_size)

    ckpt = CheckpointManager(checkpoint_dir) if checkpoint_dir is not None else None
    out: list[bytes] = [b""] * n_blocks

    for sb_start in range(0, n_blocks, batch_size):
        sb_indices = list(range(sb_start, min(sb_start + batch_size, n_blocks)))
        if ckpt is not None:
            cached: list[bytes] = []
            ready = True
            for idx in sb_indices:
                blob = _load_ckpt_block(ckpt, idx, ckpt_kind)
                if blob is None:
                    ready = False
                    break
                cached.append(blob)
            if ready:
                for idx, blob in zip(sb_indices, cached):
                    out[idx] = blob
                continue

        chunks = [[int(t) for t in blocks[idx]] for idx in sb_indices]
        blobs = _run_lockstep_superbatch(
            model,
            [len(chunk) for chunk in chunks],
            mode="encode",
            seed_id=seed_id,
            min_prob=min_prob,
            device=device,
            token_chunks=chunks,
        )
        assert isinstance(blobs, list)
        for idx, blob in zip(sb_indices, blobs):
            out[idx] = bytes(blob)
            if ckpt is not None:
                ckpt.save_block(
                    idx,
                    bytes(blob),
                    {
                        "kind": ckpt_kind,
                        "raw_len": len(blocks[idx]),
                        "token_count": len(blocks[idx]),
                    },
                )
    return out


def decode_token_sequence_blocks(
    model: torch.nn.Module,
    tokenizer: Any,
    bitstreams: list[bytes],
    block_lens: list[int],
    *,
    batch_size: int,
    seed_id: int,
    min_prob: float,
    device: str,
    checkpoint_dir: str | Path | None = None,
) -> list[bytes]:
    """Decode all block bitstreams into raw preprocessed block bytes."""
    n_blocks = len(block_lens)
    if len(bitstreams) != n_blocks:
        raise ValueError("bitstreams and block_lens must have equal length")
    if n_blocks == 0:
        return []
    if int(batch_size) <= 0:
        raise ValueError("batch_size must be positive")
    batch_size = int(batch_size)

    ckpt = CheckpointManager(checkpoint_dir) if checkpoint_dir is not None else None
    out: list[bytes] = [b""] * n_blocks
    kind = "decoded_bytes"

    for sb_start in range(0, n_blocks, batch_size):
        sb_indices = list(range(sb_start, min(sb_start + batch_size, n_blocks)))
        if ckpt is not None:
            cached_raw: list[bytes] = []
            ready = True
            for idx in sb_indices:
                raw = _load_ckpt_block(ckpt, idx, kind)
                if raw is None:
                    ready = False
                    break
                cached_raw.append(raw)
            if ready:
                for idx, raw in zip(sb_indices, cached_raw):
                    out[idx] = raw
                continue

        lens = [int(block_lens[idx]) for idx in sb_indices]
        sb_bits = [bytes(bitstreams[idx]) for idx in sb_indices]
        token_lists = _run_lockstep_superbatch(
            model,
            lens,
            mode="decode",
            seed_id=seed_id,
            min_prob=min_prob,
            device=device,
            bitstreams=sb_bits,
        )
        assert isinstance(token_lists, list)
        for idx, ids in zip(sb_indices, token_lists):
            raw_bytes = decode_ids_to_raw_bytes(tokenizer, [int(t) for t in ids])
            out[idx] = raw_bytes
            if ckpt is not None:
                ckpt.save_block(
                    idx,
                    raw_bytes,
                    {"kind": kind, "token_count": len(ids)},
                )
    return out


def _extract_archive_coding_params(header: ArchiveHeader) -> dict[str, Any]:
    params = dict(header.params or {})
    return {
        "block_tokens": int(params.get("block_tokens", DEFAULT_BLOCK_TOKENS)),
        "batch_size": int(params.get("batch_size", DEFAULT_BATCH_SIZE)),
        "min_prob": float(params.get("min_prob", DEFAULT_MIN_PROB)),
        "seed_id": params.get("seed_id"),
    }


class S1LlmAcCodec:
    """S1 codec: frozen causal LLM + arithmetic coding."""

    codec_name = "s1_llm_ac"
    DEFAULT_MODEL = DEFAULT_MODEL_NAME

    @staticmethod
    def load_model_and_tokenizer(
        model_name: str = DEFAULT_MODEL_NAME,
        device: str = "cuda",
    ) -> tuple[torch.nn.Module, Any]:
        """Load both causal LM and tokenizer cleanly."""
        return load_causal_model(model_name, device), load_tokenizer(model_name)

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        device: str = "cuda",
        block_tokens: int = DEFAULT_BLOCK_TOKENS,
        batch_size: int = DEFAULT_BATCH_SIZE,
        min_prob: float = DEFAULT_MIN_PROB,
    ) -> None:
        self.model_name = str(model_name)
        self.device = str(device)
        self.block_tokens = int(block_tokens)
        self.batch_size = int(batch_size)
        self.min_prob = float(min_prob)

    @_HybridMethod
    def compress(
        self,
        data: bytes,
        device: str | None = None,
        model_name: str | None = None,
        block_tokens: int | None = None,
        batch_size: int | None = None,
        checkpoint_dir: str | Path | None = None,
        preprocess_name: str = "none",
        preprocess_meta: dict | None = None,
        min_prob: float | None = None,
        model: torch.nn.Module | None = None,
        tokenizer: Any = None,
    ) -> tuple[ArchiveHeader, list[bytes], bytes, dict]:
        t0 = time.perf_counter()
        raw = bytes(data)
        device = self.device if device is None else str(device)
        model_name = self.model_name if model_name is None else str(model_name)
        block_tokens = self.block_tokens if block_tokens is None else int(block_tokens)
        batch_size = self.batch_size if batch_size is None else int(batch_size)
        min_prob = self.min_prob if min_prob is None else float(min_prob)
        if block_tokens <= 0:
            raise ValueError("block_tokens must be positive")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        configure_determinism(42)

        prep_name = str(preprocess_name or "none")
        prep = get_preprocessor(prep_name)
        fwd_data, prep_meta = prep.forward(raw)
        stored_meta = dict(prep_meta)
        if preprocess_meta:
            merged = dict(preprocess_meta)
            merged.update(prep_meta)
            stored_meta = merged

        if tokenizer is None:
            tokenizer = load_tokenizer(model_name)
        token_ids = encode_raw_bytes_to_ids(tokenizer, fwd_data)
        blocks_tokens = _split_token_blocks(token_ids, block_tokens)
        seed_id = _get_seed_id(tokenizer)

        owns_model = model is None
        if model is None:
            model = load_causal_model(model_name, device)
        else:
            model.eval()
        base_model_bytes = estimate_model_disk_bytes(model_name, model)

        blocks_data = encode_token_sequence_blocks(
            model,
            blocks_tokens,
            batch_size=batch_size,
            seed_id=seed_id,
            min_prob=min_prob,
            device=device,
            checkpoint_dir=checkpoint_dir,
            ckpt_kind="s1_bitstream",
        )
        if owns_model:
            del model
            _release_cuda_cache(device)

        header = ArchiveHeader(
            codec=self.codec_name,
            preprocess=prep_name,
            orig_size=len(raw),
            orig_sha256=sha256_bytes(raw),
            base_model=model_name,
            base_model_bytes=int(base_model_bytes),
            backend_device=device,
            params={
                "block_tokens": int(block_tokens),
                "batch_size": int(batch_size),
                "min_prob": float(min_prob),
                "seed_id": int(seed_id),
                "total_tokens": int(len(token_ids)),
                "token_counts": [int(len(b)) for b in blocks_tokens],
                "num_blocks": int(len(blocks_tokens)),
            },
            preprocess_meta=stored_meta,
            weights_blob_len=0,
            blocks=_make_block_records(blocks_tokens, blocks_data),
        )
        stats = {
            "elapsed_s": time.perf_counter() - t0,
            "weights_bytes": 0,
            "bitstream_bytes": sum(len(b) for b in blocks_data),
            "base_model_bytes": int(base_model_bytes),
            "tokens_count": len(token_ids),
        }
        return header, blocks_data, b"", stats

    @_HybridMethod
    def compress_to_archive(
        self,
        data: bytes,
        out_path: str | Path,
        device: str | None = None,
        model_name: str | None = None,
        block_tokens: int | None = None,
        batch_size: int | None = None,
        checkpoint_dir: str | Path | None = None,
        preprocess_name: str = "none",
        preprocess_meta: dict | None = None,
        min_prob: float | None = None,
        model: torch.nn.Module | None = None,
        tokenizer: Any = None,
    ) -> dict:
        header, blocks_data, weights_blob, stats = self.compress(
            data,
            device=device,
            model_name=model_name,
            block_tokens=block_tokens,
            batch_size=batch_size,
            checkpoint_dir=checkpoint_dir,
            preprocess_name=preprocess_name,
            preprocess_meta=preprocess_meta,
            min_prob=min_prob,
            model=model,
            tokenizer=tokenizer,
        )
        stats["archive_bytes"] = write_archive(
            out_path, header, blocks_data, weights_blob=weights_blob
        )
        return stats

    @_HybridMethod
    def decompress_from_archive(
        self,
        arc_path: str | Path,
        device: str | None = None,
        checkpoint_dir: str | Path | None = None,
        model_name: str | None = None,
        model: torch.nn.Module | None = None,
        tokenizer: Any = None,
    ) -> bytes:
        device = self.device if device is None else str(device)
        configure_determinism(42)

        header, _weights_blob, blocks_data = read_archive(arc_path)
        if len(blocks_data) != len(header.blocks):
            raise ValueError("Archive block payload count does not match header")

        use_model = str(model_name) if model_name is not None else header.base_model
        cod_params = _extract_archive_coding_params(header)
        batch_size = int(cod_params["batch_size"])
        min_prob = float(cod_params["min_prob"])

        block_lens = [int(rec.raw_len) for rec in header.blocks]
        if tokenizer is None:
            tokenizer = load_tokenizer(use_model)
        stored_seed = cod_params["seed_id"]
        seed_id = (
            int(stored_seed) if stored_seed is not None else _get_seed_id(tokenizer)
        )

        owns_model = model is None
        if model is None:
            model = load_causal_model(use_model, device)
        else:
            model.eval()
        block_bytes = decode_token_sequence_blocks(
            model,
            tokenizer,
            blocks_data,
            block_lens,
            batch_size=batch_size,
            seed_id=seed_id,
            min_prob=min_prob,
            device=device,
            checkpoint_dir=checkpoint_dir,
        )
        if owns_model:
            del model
            _release_cuda_cache(device)

        fwd_data = b"".join(block_bytes)
        prep = get_preprocessor(header.preprocess)
        out = bytes(prep.inverse(fwd_data, dict(header.preprocess_meta or {})))
        if len(out) != header.orig_size or sha256_bytes(out) != header.orig_sha256:
            raise ValueError("Decompressed data failed SHA-256/length verification")
        return out


class _CausalLogitsWrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        out = self.model(input_ids=input_ids, use_cache=False)
        return out.logits


def _build_tiny_lm(model_name: str, seq_len: int) -> torch.nn.Module:
    from transformers import AutoConfig, AutoModelForCausalLM

    seq_len = max(1, int(seq_len))
    cfg = None
    try:
        cfg = AutoConfig.from_pretrained(model_name, local_files_only=True)
    except Exception:
        cfg = None

    if cfg is not None:
        cfg.num_hidden_layers = 1
        cfg.hidden_size = 128
        cfg.intermediate_size = 256
        cfg.num_attention_heads = 4
        cfg.num_key_value_heads = 2
        cfg.vocab_size = 1024
        cfg.head_dim = 32
        cfg.max_position_embeddings = max(
            int(getattr(cfg, "max_position_embeddings", 128) or 128), seq_len
        )
        try:
            cfg.tie_word_embeddings = False
        except Exception:
            pass
        try:
            cfg.rope_scaling = None
        except Exception:
            pass
        try:
            cfg.sliding_window = None
        except Exception:
            pass
        cfg.use_cache = False
        try:
            return AutoModelForCausalLM.from_config(cfg)
        except Exception:
            pass

    from transformers import Qwen2Config

    fallback_cfg = Qwen2Config(
        vocab_size=1024,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=max(128, seq_len),
        tie_word_embeddings=False,
    )
    return AutoModelForCausalLM.from_config(fallback_cfg)


def benchmark_openvino_lm_step(
    model_name: str = DEFAULT_MODEL_NAME,
    device: str = "cpu",
    seq_len: int = 64,
) -> dict[str, Any]:
    """Benchmark a tiny single-layer static-shape LM step under OpenVINO.

    This builds a tiny single-layer slice with the same architecture family as
    ``model_name`` and measures one static forward pass on the requested
    OpenVINO device (CPU/NPU/GPU).  Unsupported devices or ops are reported
    gracefully instead of raising.
    """
    result: dict[str, Any] = {
        "model_name": str(model_name),
        "device": str(device),
        "ov_device": None,
        "seq_len": int(seq_len),
        "status": "not_run",
        "ok": False,
        "latency_ms": None,
        "median_latency_ms": None,
        "latencies_ms": [],
        "output_shape": None,
        "available_devices": [],
        "error": None,
        "kind": "tiny_single_layer",
    }
    try:
        import openvino as ov
    except Exception as exc:
        result["status"] = "unavailable"
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result

    try:
        core = ov.Core()
        available = [str(d) for d in core.available_devices]
        result["available_devices"] = available
        dev_map = {
            "cpu": "CPU",
            "npu": "NPU",
            "gpu": "GPU",
            "igpu": "GPU",
        }
        ov_device = dev_map.get(str(device).lower(), str(device))
        result["ov_device"] = ov_device
        if ov_device not in available:
            result["status"] = "unavailable_device"
            result["error"] = (
                f"Requested OpenVINO device {ov_device!r} not in {available!r}"
            )
            return result

        seq_len_i = max(1, int(seq_len))
        tiny_lm = _build_tiny_lm(model_name, seq_len_i)
        tiny_lm.eval()
        wrapper = _CausalLogitsWrapper(tiny_lm).eval()
        example = torch.zeros((1, seq_len_i), dtype=torch.long)
        with torch.no_grad():
            ov_model = ov.convert_model(
                wrapper,
                example_input=example,
                input=ov.PartialShape([1, seq_len_i]),
            )
        compiled = core.compile_model(ov_model, ov_device)
        input_np = example.numpy()

        compiled([input_np])[0]  # warm-up
        latencies: list[float] = []
        output_shape: list[int] | None = None
        for _ in range(3):
            start = time.perf_counter()
            out = compiled([input_np])[0]
            latencies.append((time.perf_counter() - start) * 1000.0)
            output_shape = [int(x) for x in np.asarray(out).shape]

        latencies_sorted = sorted(latencies)
        median = latencies_sorted[len(latencies_sorted) // 2]
        result.update(
            {
                "status": "ok",
                "ok": True,
                "latency_ms": float(median),
                "median_latency_ms": float(median),
                "latencies_ms": [float(x) for x in latencies],
                "output_shape": output_shape,
            }
        )
        return result
    except Exception as exc:
        result["status"] = "unsupported"
        result["ok"] = False
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result


__all__ = [
    "B2U",
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_BLOCK_TOKENS",
    "DEFAULT_MIN_PROB",
    "DEFAULT_MODEL_NAME",
    "DEFAULT_SEED_ID",
    "S1LlmAcCodec",
    "U2B",
    "benchmark_openvino_lm_step",
    "bytes_to_unicode",
    "decode_ids_to_raw_bytes",
    "decode_token_sequence_blocks",
    "encode_raw_bytes_to_ids",
    "encode_token_sequence_blocks",
    "estimate_model_disk_bytes",
    "load_causal_model",
    "load_tokenizer",
    "normalize_probs_2d_f64",
    "resolve_model_dtype",
]

"""Range-coding entropy backend built on ``constriction`` 0.5.0."""

from __future__ import annotations

import constriction
import numpy as np

_STATIC_CHUNK_SIZE = 4096
_MIN_PROB = 1e-12


def _normalize_prob_rows(probs: np.ndarray, ndim: int) -> np.ndarray:
    """Return contiguous float64 probabilities normalized along the last axis."""
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != ndim:
        raise ValueError(f"Expected {ndim}D probabilities, got shape {arr.shape}")
    if arr.shape[-1] == 0:
        raise ValueError("Probability arrays must have a non-empty vocabulary axis")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Probabilities must be finite")

    arr = np.clip(arr, _MIN_PROB, None)
    sums = arr.sum(axis=-1, keepdims=True)
    if not np.all(sums > 0.0):
        raise ValueError("Probability rows must have a positive sum")
    arr = arr / sums
    return np.ascontiguousarray(arr, dtype=np.float64)


def _as_symbols(symbols: np.ndarray) -> np.ndarray:
    """Return contiguous int32 symbols after validating their shape."""
    arr = np.ascontiguousarray(symbols, dtype=np.int32)
    if arr.ndim != 1:
        raise ValueError(f"Symbols must be 1D, got shape {arr.shape}")
    return arr


def _validate_symbol_range(symbols: np.ndarray, vocab_size: int) -> None:
    if symbols.size and (
        np.any(symbols < 0) or np.any(symbols >= vocab_size)
    ):
        raise ValueError("Symbol out of range for the given probabilities")


def _static_probs(counts: np.ndarray) -> np.ndarray:
    """Build the normalized static-byte probability row from 256 counts."""
    probs = counts.astype(np.float64) + 1e-6
    probs = np.clip(probs, _MIN_PROB, None)
    probs = probs / probs.sum()
    return np.ascontiguousarray(probs, dtype=np.float64)


def _tile_probs(probs_1d: np.ndarray, count: int) -> np.ndarray:
    """Repeat a 1D probability row ``count`` times as contiguous float64 rows."""
    return np.ascontiguousarray(np.tile(probs_1d, (int(count), 1)), dtype=np.float64)


class RangeCoderEncoder:
    """Stateful range encoder supporting single-symbol and batched encoding."""

    def __init__(self) -> None:
        self._encoder = constriction.stream.queue.RangeEncoder()
        self._finished: bytes | None = None

    def _ensure_open(self) -> None:
        if self._finished is not None:
            raise RuntimeError("RangeCoderEncoder has already been finished")

    def encode_step(self, symbol: int, probs_1d: np.ndarray) -> None:
        """Encode a single symbol using a 1D probability vector."""
        self._ensure_open()
        probs = _normalize_prob_rows(probs_1d, 1)
        sym = int(symbol)
        if sym < 0 or sym >= probs.shape[0]:
            raise ValueError("Symbol out of range for the given probabilities")
        model = constriction.stream.model.Categorical(probs, perfect=False)
        self._encoder.encode(sym, model)

    def encode_batch(self, symbols: np.ndarray, probs_2d: np.ndarray) -> None:
        """Encode a batch of symbols with per-symbol probability rows."""
        self._ensure_open()
        syms = _as_symbols(symbols)
        probs = _normalize_prob_rows(probs_2d, 2)
        if probs.shape[0] != syms.shape[0]:
            raise ValueError(
                "Number of symbols must match number of probability rows"
            )
        _validate_symbol_range(syms, probs.shape[-1])
        if syms.size == 0:
            return
        model = constriction.stream.model.Categorical(perfect=False)
        self._encoder.encode(syms, model, probs)

    def finish(self) -> bytes:
        """Finalize the stream and return its serialized bytes."""
        if self._finished is None:
            self._finished = self._encoder.get_compressed().tobytes()
        return self._finished


class RangeCoderDecoder:
    """Stateful range decoder consuming a serialized bitstream."""

    def __init__(self, bitstream: bytes) -> None:
        self._bitstream = bytes(bitstream)
        self._empty = len(self._bitstream) == 0
        if self._empty:
            self._decoder = None
        else:
            buf = np.frombuffer(self._bitstream, dtype=np.uint32)
            self._decoder = constriction.stream.queue.RangeDecoder(buf)

    def decode_step(self, probs_1d: np.ndarray) -> int:
        """Decode a single symbol using a 1D probability vector."""
        if self._decoder is None:
            raise ValueError("Cannot decode a symbol from an empty bitstream")
        probs = _normalize_prob_rows(probs_1d, 1)
        model = constriction.stream.model.Categorical(probs, perfect=False)
        return int(self._decoder.decode(model))

    def decode_batch(self, probs_2d: np.ndarray) -> np.ndarray:
        """Decode one symbol per row of ``probs_2d``."""
        probs = _normalize_prob_rows(probs_2d, 2)
        count = probs.shape[0]
        if count == 0:
            return np.empty((0,), dtype=np.int32)
        if self._decoder is None:
            raise ValueError("Cannot decode symbols from an empty bitstream")
        model = constriction.stream.model.Categorical(perfect=False)
        decoded = self._decoder.decode(model, probs)
        return np.ascontiguousarray(decoded, dtype=np.int32)


def encode_symbols(symbols: np.ndarray, probs_2d: np.ndarray) -> bytes:
    """Encode 1D symbols with matching 2D probability rows."""
    syms = _as_symbols(symbols)
    raw_probs = np.asarray(probs_2d, dtype=np.float64)
    if raw_probs.ndim != 2:
        raise ValueError(f"Expected 2D probabilities, got shape {raw_probs.shape}")
    if raw_probs.shape[0] != syms.shape[0]:
        raise ValueError("Number of symbols must match number of probability rows")
    if syms.size == 0:
        return b""
    encoder = RangeCoderEncoder()
    encoder.encode_batch(syms, raw_probs)
    return encoder.finish()


def decode_symbols(bitstream: bytes, probs_2d: np.ndarray) -> np.ndarray:
    """Decode one symbol per row of ``probs_2d`` from ``bitstream``."""
    raw_probs = np.asarray(probs_2d, dtype=np.float64)
    if raw_probs.ndim != 2:
        raise ValueError(f"Expected 2D probabilities, got shape {raw_probs.shape}")
    count = raw_probs.shape[0]
    if count == 0:
        return np.empty((0,), dtype=np.int32)
    if len(bitstream) == 0:
        raise ValueError("Cannot decode symbols from an empty bitstream")
    decoder = RangeCoderDecoder(bitstream)
    return decoder.decode_batch(raw_probs)


def encode_static_bytes(data: bytes) -> bytes:
    """Encode bytes with a 256-bin static symbol distribution."""
    raw = bytes(data)
    if len(raw) == 0:
        return b""

    symbols_u8 = np.frombuffer(raw, dtype=np.uint8)
    counts = np.bincount(symbols_u8, minlength=256).astype(np.uint32)
    header = counts.astype("<u4").tobytes()
    probs = _static_probs(counts)

    encoder = RangeCoderEncoder()
    total = symbols_u8.size
    for start in range(0, total, _STATIC_CHUNK_SIZE):
        chunk = symbols_u8[start : start + _STATIC_CHUNK_SIZE].astype(np.int32)
        encoder.encode_batch(chunk, _tile_probs(probs, chunk.size))
    bitstream = encoder.finish()
    return header + bitstream


def decode_static_bytes(blob: bytes, expected_len: int) -> bytes:
    """Decode a static-byte blob produced by :func:`encode_static_bytes`."""
    expected_len = int(expected_len)
    if expected_len == 0:
        return b""
    if expected_len < 0:
        raise ValueError("expected_len must be non-negative")

    raw_blob = bytes(blob)
    if len(raw_blob) < 1024:
        raise ValueError("Static-byte blob is missing its 1024-byte counts header")

    counts = np.frombuffer(raw_blob[:1024], dtype="<u4")
    bitstream = raw_blob[1024:]
    if len(bitstream) == 0:
        raise ValueError("Static-byte blob is missing its compressed bitstream")

    probs = _static_probs(counts)
    decoder = RangeCoderDecoder(bitstream)
    parts: list[bytes] = []
    remaining = expected_len
    while remaining > 0:
        chunk_len = min(_STATIC_CHUNK_SIZE, remaining)
        decoded = decoder.decode_batch(_tile_probs(probs, chunk_len))
        parts.append(np.asarray(decoded, dtype=np.uint8).tobytes())
        remaining -= chunk_len
    return b"".join(parts)

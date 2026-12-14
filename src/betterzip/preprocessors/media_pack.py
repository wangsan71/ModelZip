"""Reversible preprocessor for raw RGB frame sequences (BZRAW container)."""

from __future__ import annotations

import base64
import struct

import numpy as np

from .base import Preprocessor

BZRAW_MAGIC = b"BZRAW001"
_HEADER_FMT = "<8sIIII"
HEADER_LEN = struct.calcsize(_HEADER_FMT)  # 24 bytes


def pack_rgb_sequence(frames_u8: np.ndarray) -> bytes:
    """Serialize a ``(T, H, W, 3)`` uint8 RGB frame stack into BZRAW bytes."""
    if not isinstance(frames_u8, np.ndarray):
        raise TypeError("frames_u8 must be a numpy.ndarray")
    if frames_u8.dtype != np.uint8:
        raise ValueError(f"frames_u8 must have dtype uint8, got {frames_u8.dtype}")
    if frames_u8.ndim != 4 or frames_u8.shape[3] != 3:
        raise ValueError(f"frames_u8 must have shape (T, H, W, 3), got {frames_u8.shape}")
    t, h, w, c = (int(x) for x in frames_u8.shape)
    if t < 0 or h < 0 or w < 0:
        raise ValueError("Negative frame dimensions are not allowed")
    arr = np.ascontiguousarray(frames_u8)
    header = struct.pack(_HEADER_FMT, BZRAW_MAGIC, t, h, w, c)
    return header + arr.tobytes()


def _parse_header(data: bytes) -> tuple[int, int, int, int] | None:
    if len(data) < HEADER_LEN:
        return None
    magic, t, h, w, c = struct.unpack(_HEADER_FMT, data[:HEADER_LEN])
    if magic != BZRAW_MAGIC:
        return None
    if c == 0:
        return None
    expected = HEADER_LEN + t * h * w * c
    if expected != len(data):
        return None
    return t, h, w, c


def unpack_rgb_sequence(data: bytes) -> tuple[np.ndarray, dict]:
    """Parse BZRAW bytes into a ``(T, H, W, C)`` uint8 array and metadata."""
    if len(data) < HEADER_LEN:
        raise ValueError("BZRAW data too short for header")
    magic, t, h, w, c = struct.unpack(_HEADER_FMT, data[:HEADER_LEN])
    if magic != BZRAW_MAGIC:
        raise ValueError("Invalid BZRAW magic")
    if c == 0:
        raise ValueError("Invalid BZRAW channel count: 0")
    expected = HEADER_LEN + t * h * w * c
    if len(data) != expected:
        raise ValueError(f"BZRAW payload length mismatch: expected {expected}, got {len(data)}")
    frames = np.frombuffer(data, dtype=np.uint8, offset=HEADER_LEN).reshape(t, h, w, c).copy()
    meta = {"T": t, "H": h, "W": w, "C": c, "header_len": HEADER_LEN}
    return frames, meta


class MediaPreprocessor(Preprocessor):
    """Strips the BZRAW header so compression operates on the raw payload."""

    name = "media"

    def forward(self, data: bytes) -> tuple[bytes, dict]:
        parsed = _parse_header(data)
        if parsed is None:
            return data, {"passthrough": True}
        t, h, w, c = parsed
        header = data[:HEADER_LEN]
        meta = {
            "media": True,
            "header_b64": base64.b64encode(header).decode("ascii"),
            "T": t,
            "H": h,
            "W": w,
            "C": c,
            "header_len": HEADER_LEN,
        }
        return data[HEADER_LEN:], meta

    def inverse(self, data: bytes, meta: dict) -> bytes:
        if not meta.get("media"):
            return data
        header_b64 = meta.get("header_b64")
        if isinstance(header_b64, str):
            header = base64.b64decode(header_b64.encode("ascii"))
        else:
            header = meta.get("header")
        if not isinstance(header, (bytes, bytearray)) or len(header) != HEADER_LEN:
            raise ValueError("Missing or invalid media header in metadata")
        return bytes(header) + data

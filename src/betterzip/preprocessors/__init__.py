"""Reversible preprocessors for BetterZip."""

from __future__ import annotations

from .base import NoopPreprocessor, Preprocessor
from .media_pack import (
    BZRAW_MAGIC,
    HEADER_LEN,
    MediaPreprocessor,
    pack_rgb_sequence,
    unpack_rgb_sequence,
)
from .pe_bcj import PeBcjPreprocessor, bcj_x86_decode, bcj_x86_encode

_PREPROCESSORS: dict[str, type[Preprocessor]] = {
    "none": NoopPreprocessor,
    "pe-bcj": PeBcjPreprocessor,
    "media": MediaPreprocessor,
}


def get_preprocessor(name: str) -> Preprocessor:
    """Return a preprocessor instance by name (``none``, ``pe-bcj``, ``media``)."""
    key = (name or "").strip().lower()
    try:
        cls = _PREPROCESSORS[key]
    except KeyError:
        available = ", ".join(sorted(_PREPROCESSORS))
        raise ValueError(f"Unknown preprocessor {name!r}; available: {available}") from None
    return cls()


__all__ = [
    "BZRAW_MAGIC",
    "HEADER_LEN",
    "MediaPreprocessor",
    "NoopPreprocessor",
    "PeBcjPreprocessor",
    "Preprocessor",
    "bcj_x86_decode",
    "bcj_x86_encode",
    "get_preprocessor",
    "pack_rgb_sequence",
    "unpack_rgb_sequence",
]

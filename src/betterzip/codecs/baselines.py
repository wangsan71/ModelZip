"""Baseline byte-oriented codecs (zstd and raw LZMA2)."""

from __future__ import annotations

import lzma

import zstandard

_LARGE_THRESHOLD = 8 * 1024 * 1024
_LZMA2_MAX_DICT = 64 * 1024 * 1024


class ZstdCodec:
    """Zstandard codec with checksum-enabled frames."""

    @staticmethod
    def compress_bytes(data: bytes, level: int = 19) -> bytes:
        """Compress ``data`` with zstd at ``level``."""
        if len(data) > _LARGE_THRESHOLD:
            params = zstandard.ZstdCompressionParameters.from_level(level, window_log=27)
            cctx = zstandard.ZstdCompressor(compression_params=params, write_checksum=True)
        else:
            cctx = zstandard.ZstdCompressor(level=level, write_checksum=True)
        return cctx.compress(data)

    @staticmethod
    def decompress_bytes(blob: bytes) -> bytes:
        """Decompress a zstd frame produced by :meth:`compress_bytes`."""
        try:
            return zstandard.ZstdDecompressor().decompress(blob)
        except zstandard.ZstdError:
            # Fall back to streaming for frames without a content-size field.
            import io

            with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(blob)) as reader:
                return reader.read()


class Lzma2Codec:
    """Raw LZMA2 codec (no container header, fixed filter configuration)."""

    @staticmethod
    def compress_bytes(data: bytes, preset: int = 9) -> bytes:
        """Compress ``data`` with raw LZMA2 using ``preset | PRESET_EXTREME``."""
        if len(data) > _LARGE_THRESHOLD:
            dict_size = _LZMA2_MAX_DICT
        else:
            dict_size = min(max(len(data), 4096), 16 * 1024 * 1024)
        filters = [
            {
                "id": lzma.FILTER_LZMA2,
                "preset": preset | lzma.PRESET_EXTREME,
                "dict_size": dict_size,
            }
        ]
        return lzma.compress(data, format=lzma.FORMAT_RAW, filters=filters)

    @staticmethod
    def decompress_bytes(blob: bytes) -> bytes:
        """Decompress a raw LZMA2 stream produced by :meth:`compress_bytes`."""
        filters = [{"id": lzma.FILTER_LZMA2, "dict_size": _LZMA2_MAX_DICT}]
        return lzma.decompress(blob, format=lzma.FORMAT_RAW, filters=filters)

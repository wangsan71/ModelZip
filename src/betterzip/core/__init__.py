"""Core infrastructure for BetterZip."""

from .archive import (
    MAGIC,
    ArchiveHeader,
    BlockRecord,
    crc32_bytes,
    read_archive,
    read_archive_header,
    sha256_bytes,
    write_archive,
)
from .checkpoint import CheckpointManager
from .determinism import configure_determinism, stable_probs_from_logits
from .entropy import (
    RangeCoderDecoder,
    RangeCoderEncoder,
    decode_static_bytes,
    decode_symbols,
    encode_static_bytes,
    encode_symbols,
)
from .openvino_backend import (
    DEVICE_MAP,
    OpenVINOStaticRunner,
    available_devices,
)

__all__ = [
    "MAGIC",
    "ArchiveHeader",
    "BlockRecord",
    "crc32_bytes",
    "read_archive",
    "read_archive_header",
    "sha256_bytes",
    "write_archive",
    "CheckpointManager",
    "configure_determinism",
    "stable_probs_from_logits",
    "RangeCoderDecoder",
    "RangeCoderEncoder",
    "decode_static_bytes",
    "decode_symbols",
    "encode_static_bytes",
    "encode_symbols",
    "DEVICE_MAP",
    "OpenVINOStaticRunner",
    "available_devices",
]

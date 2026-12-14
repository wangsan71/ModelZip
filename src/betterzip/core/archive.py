"""BetterZip archive container format and serialization helpers."""

from __future__ import annotations

import hashlib
import json
import os
import struct
import tempfile
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path

MAGIC = b"BZIP0001"


def sha256_bytes(data: bytes) -> str:
    """Return the lowercase hexadecimal SHA-256 digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def crc32_bytes(data: bytes) -> int:
    """Return the unsigned 32-bit CRC-32 checksum of ``data``."""
    return zlib.crc32(data) & 0xFFFFFFFF


@dataclass
class BlockRecord:
    """Metadata describing one compressed block payload."""

    idx: int
    raw_len: int
    comp_len: int
    crc32: int
    offset: int


@dataclass
class ArchiveHeader:
    """Serializable metadata placed at the start of a BetterZip archive."""

    codec: str
    preprocess: str
    orig_size: int
    orig_sha256: str
    base_model: str
    base_model_bytes: int
    backend_device: str
    params: dict = field(default_factory=dict)
    preprocess_meta: dict = field(default_factory=dict)
    weights_blob_len: int = 0
    blocks: list[BlockRecord] = field(default_factory=list)


def _atomic_write_chunks(path: Path, chunks: list[bytes]) -> int:
    """Write chunks to ``path`` atomically and return total bytes written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    total = 0
    try:
        with os.fdopen(fd, "wb") as handle:
            for chunk in chunks:
                handle.write(chunk)
                total += len(chunk)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return total


def _header_to_json_bytes(header: ArchiveHeader) -> bytes:
    return json.dumps(
        asdict(header),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def _parse_header_json(raw: bytes) -> ArchiveHeader:
    try:
        obj = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Invalid archive header JSON") from exc

    if not isinstance(obj, dict):
        raise ValueError("Archive header must be a JSON object")

    try:
        blocks = [
            BlockRecord(
                idx=int(item["idx"]),
                raw_len=int(item["raw_len"]),
                comp_len=int(item["comp_len"]),
                crc32=int(item["crc32"]),
                offset=int(item["offset"]),
            )
            for item in obj.get("blocks", [])
        ]
        return ArchiveHeader(
            codec=str(obj["codec"]),
            preprocess=str(obj["preprocess"]),
            orig_size=int(obj["orig_size"]),
            orig_sha256=str(obj["orig_sha256"]),
            base_model=str(obj["base_model"]),
            base_model_bytes=int(obj["base_model_bytes"]),
            backend_device=str(obj["backend_device"]),
            params=dict(obj.get("params") or {}),
            preprocess_meta=dict(obj.get("preprocess_meta") or {}),
            weights_blob_len=int(obj.get("weights_blob_len", 0)),
            blocks=blocks,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Invalid or incomplete archive header") from exc


def write_archive(
    path: str | Path,
    header: ArchiveHeader,
    blocks_data: list[bytes],
    weights_blob: bytes = b"",
) -> int:
    """Write an archive file and return its total size in bytes.

    Updates ``header.weights_blob_len``, block records, offsets, and payload
    checksums before serialization. Existing block ``raw_len`` values are
    preserved when available.
    """
    target = Path(path)
    weights = bytes(weights_blob)
    payload_blocks = [bytes(block) for block in blocks_data]

    header.weights_blob_len = len(weights)
    existing_by_idx = {block.idx: block for block in header.blocks}

    records: list[BlockRecord] = []
    offset = 0
    for idx, payload in enumerate(payload_blocks):
        previous = existing_by_idx.get(idx)
        raw_len = previous.raw_len if previous is not None else len(payload)
        records.append(
            BlockRecord(
                idx=idx,
                raw_len=raw_len,
                comp_len=len(payload),
                crc32=crc32_bytes(payload),
                offset=offset,
            )
        )
        offset += len(payload)
    header.blocks = records

    header_json = _header_to_json_bytes(header)
    chunks: list[bytes] = [
        MAGIC,
        struct.pack("<I", len(header_json)),
        header_json,
        weights,
        *payload_blocks,
    ]
    return _atomic_write_chunks(target, chunks)


def read_archive(
    path: str | Path,
) -> tuple[ArchiveHeader, bytes, list[bytes]]:
    """Read and validate an archive, returning header, weights, and blocks."""
    data = Path(path).read_bytes()
    if len(data) < 12 or data[:8] != MAGIC:
        raise ValueError("Invalid BetterZip archive magic")

    header_len = struct.unpack("<I", data[8:12])[0]
    header_start = 12
    header_end = header_start + header_len
    if header_end > len(data):
        raise ValueError("Truncated archive header")

    header = _parse_header_json(data[header_start:header_end])
    if header.weights_blob_len < 0:
        raise ValueError("Invalid negative weights_blob_len")

    weights_end = header_end + header.weights_blob_len
    if weights_end > len(data):
        raise ValueError("Truncated weights blob")

    weights_blob = data[header_end:weights_end]
    block_base = weights_end
    blocks: list[bytes] = []

    for record in header.blocks:
        if record.offset < 0 or record.comp_len < 0:
            raise ValueError(f"Invalid block bounds for block {record.idx}")
        start = block_base + record.offset
        end = start + record.comp_len
        if start < block_base or end > len(data):
            raise ValueError(f"Truncated payload for block {record.idx}")
        payload = data[start:end]
        if crc32_bytes(payload) != record.crc32:
            raise ValueError(f"CRC32 mismatch for block {record.idx}")
        blocks.append(payload)

    return header, weights_blob, blocks


def read_archive_header(path: str | Path) -> ArchiveHeader:
    """Read only the header portion of a BetterZip archive."""
    with open(path, "rb") as handle:
        magic = handle.read(8)
        if magic != MAGIC:
            raise ValueError("Invalid BetterZip archive magic")
        length_raw = handle.read(4)
        if len(length_raw) != 4:
            raise ValueError("Truncated archive header length")
        header_len = struct.unpack("<I", length_raw)[0]
        raw_header = handle.read(header_len)
        if len(raw_header) != header_len:
            raise ValueError("Truncated archive header")
    return _parse_header_json(raw_header)

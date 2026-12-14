"""PE-aware x86 BCJ preprocessor with span grouping.

The BCJ filter is a strictly bijective transform: whenever an ``0xE8``
(CALL rel32) or ``0xE9`` (JMP rel32) opcode is seen at position ``i``, the
following 4-byte little-endian immediate is adjusted by ``start_ip + i + 5``
and the scanner advances by 5 bytes.  Because the opcode byte itself is never
modified and both directions advance identically, the mapping is a bijection
on all byte strings, so the roundtrip is exact even on arbitrary noise.
"""

from __future__ import annotations

import base64
import json

import pefile
import zstandard

from .base import Preprocessor

# Span group order used when concatenating transformed PE bytes.
GROUPS = ("text", "rdata", "data", "reloc", "rsrc", "other")
_GROUP_ID = {name: idx for idx, name in enumerate(GROUPS)}

# PE section characteristic flags.
_IMAGE_SCN_CNT_CODE = 0x00000020
_IMAGE_SCN_MEM_EXECUTE = 0x20000000
_IMAGE_SCN_MEM_WRITE = 0x80000000

_TAR_BLOCK = 512
_MANIFEST_VERSION = 1


def _bcj_x86(buf: bytes, start_ip: int, encode: bool) -> bytes:
    n = len(buf)
    if n < 5:
        return bytes(buf)
    out = bytearray(buf)
    i = 0
    limit = n - 5
    while i <= limit:
        op = out[i]
        if op == 0xE8 or op == 0xE9:
            val = out[i + 1] | (out[i + 2] << 8) | (out[i + 3] << 16) | (out[i + 4] << 24)
            delta = (start_ip + i + 5) & 0xFFFFFFFF
            if encode:
                new_val = (val + delta) & 0xFFFFFFFF
            else:
                new_val = (val - delta) & 0xFFFFFFFF
            out[i + 1] = new_val & 0xFF
            out[i + 2] = (new_val >> 8) & 0xFF
            out[i + 3] = (new_val >> 16) & 0xFF
            out[i + 4] = (new_val >> 24) & 0xFF
            i += 5
        else:
            i += 1
    return bytes(out)


def bcj_x86_encode(buf: bytes, start_ip: int = 0) -> bytes:
    """Apply the reversible x86/x86-64 CALL/JMP BCJ transform."""
    return _bcj_x86(buf, start_ip, encode=True)


def bcj_x86_decode(buf: bytes, start_ip: int = 0) -> bytes:
    """Invert :func:`bcj_x86_encode`."""
    return _bcj_x86(buf, start_ip, encode=False)


def _compress_manifest(manifest: dict) -> str:
    raw = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
    blob = zstandard.ZstdCompressor(level=19).compress(raw)
    return base64.b64encode(blob).decode("ascii")


def _decompress_manifest(encoded: str) -> dict:
    blob = base64.b64decode(encoded.encode("ascii"))
    raw = zstandard.ZstdDecompressor().decompress(blob)
    manifest = json.loads(raw.decode("utf-8"))
    if not isinstance(manifest, dict) or manifest.get("v") != _MANIFEST_VERSION:
        raise ValueError("Unsupported or malformed PE preprocessor manifest")
    return manifest


def _classify_section(name: str, characteristics: int) -> str:
    lname = name.lower()
    if lname == ".text":
        return "text"
    if lname in (".rdata", ".rodata"):
        return "rdata"
    if lname in (".data", ".bss", ".pdata"):
        return "data"
    if lname == ".reloc":
        return "reloc"
    if lname == ".rsrc":
        return "rsrc"
    if (characteristics & _IMAGE_SCN_CNT_CODE) and not (characteristics & _IMAGE_SCN_MEM_WRITE):
        return "text"
    if (characteristics & _IMAGE_SCN_MEM_EXECUTE) and not (characteristics & _IMAGE_SCN_MEM_WRITE):
        return "text"
    return "other"


def _partition_pe(pe_bytes: bytes) -> list[list] | None:
    """Return PE spans ``[[start, length, group_id, start_ip], ...]`` or ``None``.

    Spans are listed in original file order and form a disjoint, contiguous
    partition of ``[0, len(pe_bytes))``.
    """
    try:
        pe = pefile.PE(data=pe_bytes, fast_load=True)
    except Exception:
        return None
    extracted: list[tuple[str, int, int, int, int]] = []
    try:
        for sec in pe.sections:
            name_raw = getattr(sec, "Name", b"") or b""
            if isinstance(name_raw, bytes):
                name = name_raw.split(b"\x00", 1)[0].decode("latin-1", errors="replace")
            else:
                name = str(name_raw).split("\x00", 1)[0]
            extracted.append(
                (
                    name,
                    int(sec.PointerToRawData),
                    int(sec.SizeOfRawData),
                    int(sec.VirtualAddress),
                    int(sec.Characteristics),
                )
            )
    except Exception:
        return None
    finally:
        try:
            pe.close()
        except Exception:
            pass

    if not extracted:
        return None

    total = len(pe_bytes)
    raw_sections: list[tuple[int, int, str, int]] = []
    has_content = False
    for name, raw_off, raw_size, va, chars in extracted:
        if raw_size == 0:
            continue
        if raw_off < 0 or raw_size < 0:
            return None
        raw_end = raw_off + raw_size
        if raw_end > total or raw_off >= total:
            # Section extends beyond file bounds: fall back to passthrough.
            return None
        has_content = True
        group = _classify_section(name, chars)
        raw_sections.append((raw_off, raw_size, group, va))

    if not has_content:
        return None

    raw_sections.sort(key=lambda item: item[0])
    # Reject overlapping section raw ranges.
    for idx in range(1, len(raw_sections)):
        prev_off, prev_size, _, _ = raw_sections[idx - 1]
        cur_off = raw_sections[idx][0]
        if cur_off < prev_off + prev_size:
            return None

    spans: list[list] = []
    cursor = 0
    for raw_off, raw_size, group, va in raw_sections:
        if raw_off > cursor:
            spans.append([cursor, raw_off - cursor, _GROUP_ID["other"], 0])
        spans.append([raw_off, raw_size, _GROUP_ID[group], va if group == "text" else 0])
        cursor = raw_off + raw_size
    if cursor < total:
        spans.append([cursor, total - cursor, _GROUP_ID["other"], 0])

    if not spans:
        return None
    return spans


def _forward_pe(pe_bytes: bytes) -> tuple[bytes, list[list] | None]:
    spans = _partition_pe(pe_bytes)
    if spans is None:
        return pe_bytes, None
    n = len(pe_bytes)
    if sum(span[1] for span in spans) != n:
        return pe_bytes, None

    # Bucket spans by group, preserving original order within each group.
    buckets: list[list[tuple[int, int, int, int]]] = [[] for _ in GROUPS]
    for start, length, gid, ip in spans:
        buckets[gid].append((start, length, gid, ip))

    out = bytearray()
    for bucket in buckets:
        for start, length, gid, ip in bucket:
            chunk = pe_bytes[start : start + length]
            if gid == _GROUP_ID["text"]:
                chunk = bcj_x86_encode(chunk, start_ip=ip)
            out.extend(chunk)
    if len(out) != n:
        return pe_bytes, None
    return bytes(out), spans


def _inverse_pe(pe_bytes: bytes, spans: list[list]) -> bytes:
    n = len(pe_bytes)
    ordered: list[tuple[int, int, int, int, int]] = []
    for orig_idx, span in enumerate(spans):
        if not isinstance(span, (list, tuple)) or len(span) != 4:
            raise ValueError("Malformed PE span entry")
        start, length, gid, ip = (int(x) for x in span)
        if start < 0 or length < 0 or start + length > n or not 0 <= gid < len(GROUPS):
            raise ValueError("PE span out of bounds")
        ordered.append((gid, orig_idx, start, length, ip))
    ordered.sort(key=lambda item: (item[0], item[1]))
    if sum(item[3] for item in ordered) != n:
        raise ValueError("PE spans do not cover the stream")
    by_start = sorted((item[2], item[2] + item[3]) for item in ordered)
    cursor = 0
    for s_start, s_end in by_start:
        if s_start != cursor:
            raise ValueError("PE spans are not a contiguous partition")
        cursor = s_end
    if cursor != n:
        raise ValueError("PE spans do not cover the stream")

    out = bytearray(n)
    pos = 0
    for gid, _orig_idx, start, length, ip in ordered:
        chunk = pe_bytes[pos : pos + length]
        pos += length
        if gid == _GROUP_ID["text"]:
            chunk = bcj_x86_decode(chunk, start_ip=ip)
        out[start : start + length] = chunk
    if pos != n:
        raise ValueError("PE spans length mismatch")
    return bytes(out)


def _parse_octal(field: bytes) -> int:
    if not field:
        return 0
    if field[0] & 0x80:
        # GNU base-256 encoding.
        val = field[0] & 0x7F
        for b in field[1:]:
            val = (val << 8) | b
        return val
    text = field.split(b"\x00", 1)[0].strip()
    if not text:
        return 0
    return int(text, 8)


def _tar_header_valid(header: bytes) -> bool:
    if len(header) != _TAR_BLOCK:
        return False
    if header == b"\x00" * _TAR_BLOCK:
        return False
    stored_field = header[148:156]
    try:
        stored = _parse_octal(stored_field)
    except ValueError:
        return False
    unsigned_sum = sum(header[:148]) + 8 * 32 + sum(header[156:])
    signed_sum = (
        sum(b if b < 128 else b - 256 for b in header[:148]) + 8 * 32
        + sum(b if b < 128 else b - 256 for b in header[156:])
    )
    return stored in (unsigned_sum, signed_sum)


def _parse_tar(data: bytes) -> list[tuple[int, int]] | None:
    """Return ``[(payload_offset, payload_size), ...]`` for tar members."""
    n = len(data)
    if n < _TAR_BLOCK:
        return None
    pos = 0
    members: list[tuple[int, int]] = []
    saw_header = False
    while pos + _TAR_BLOCK <= n:
        header = data[pos : pos + _TAR_BLOCK]
        if header == b"\x00" * _TAR_BLOCK:
            break
        if not _tar_header_valid(header):
            if not saw_header:
                return None
            break
        saw_header = True
        try:
            size = _parse_octal(header[124:136])
        except ValueError:
            if not members:
                return None
            break
        if size < 0:
            break
        payload_off = pos + _TAR_BLOCK
        padded = (size + _TAR_BLOCK - 1) // _TAR_BLOCK * _TAR_BLOCK
        if payload_off + size > n:
            # Truncated member: leave everything after this point untouched.
            break
        if size > 0:
            members.append((payload_off, size))
        next_pos = payload_off + padded
        if next_pos > n:
            break
        pos = next_pos
    if not saw_header:
        return None
    return members


class PeBcjPreprocessor(Preprocessor):
    """Reversible PE section grouping + x86 BCJ preprocessor.

    Handles a single PE executable and USTAR ``.tar`` archives containing PE
    members.  Non-PE input passes through untouched.
    """

    name = "pe-bcj"

    def forward(self, data: bytes) -> tuple[bytes, dict]:
        try:
            if data[:2] == b"MZ":
                transformed, spans = _forward_pe(data)
                if spans is None:
                    return data, {"passthrough": True}
                manifest = {"v": _MANIFEST_VERSION, "kind": "pe", "sz": len(data), "s": spans}
                return transformed, {"manifest_zstd_b64": _compress_manifest(manifest)}

            members = _parse_tar(data)
            if members:
                out = bytearray(data)
                tar_manifest: list[list] = []
                for payload_off, size in members:
                    member_bytes = bytes(data[payload_off : payload_off + size])
                    if member_bytes[:2] != b"MZ":
                        continue
                    transformed, spans = _forward_pe(member_bytes)
                    if spans is None:
                        continue
                    out[payload_off : payload_off + size] = transformed
                    tar_manifest.append([payload_off, size, spans])
                if tar_manifest:
                    manifest = {
                        "v": _MANIFEST_VERSION,
                        "kind": "tar",
                        "sz": len(data),
                        "m": tar_manifest,
                    }
                    return bytes(out), {"manifest_zstd_b64": _compress_manifest(manifest)}
                return data, {"passthrough": True}
        except Exception:
            return data, {"passthrough": True}
        return data, {"passthrough": True}

    def inverse(self, data: bytes, meta: dict) -> bytes:
        encoded = meta.get("manifest_zstd_b64")
        if not encoded:
            if meta.get("passthrough"):
                return data
            raise ValueError("Missing pe-bcj manifest")
        manifest = _decompress_manifest(encoded)
        kind = manifest.get("kind")
        if manifest.get("sz") != len(data):
            raise ValueError("pe-bcj input length does not match manifest")
        if kind == "pe":
            return _inverse_pe(data, manifest["s"])
        if kind == "tar":
            out = bytearray(data)
            for entry in manifest.get("m", []):
                if not isinstance(entry, (list, tuple)) or len(entry) != 3:
                    raise ValueError("Malformed tar manifest entry")
                payload_off, size, spans = int(entry[0]), int(entry[1]), entry[2]
                if payload_off < 0 or size < 0 or payload_off + size > len(out):
                    raise ValueError("Tar member out of bounds")
                member = bytes(out[payload_off : payload_off + size])
                out[payload_off : payload_off + size] = _inverse_pe(member, spans)
            return bytes(out)
        raise ValueError(f"Unknown pe-bcj manifest kind: {kind!r}")

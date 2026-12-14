"""Persistent per-block checkpoint manager for resumable compression."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` using a temporary file and atomic replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


class CheckpointManager:
    """Manage per-block checkpoints, weights, and resumable pipeline state."""

    def __init__(self, work_dir: str | Path) -> None:
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.work_dir / "manifest.json"
        self.weights_path = self.work_dir / "weights.bin"
        self.state_path = self.work_dir / "state.json"
        if not self.manifest_path.exists():
            self._save_manifest(self._empty_manifest())

    @staticmethod
    def _empty_manifest() -> dict:
        return {"version": 1, "blocks": {}}

    def _block_data_path(self, idx: int) -> Path:
        return self.work_dir / f"blk_{int(idx):06d}.bin"

    def _block_meta_path(self, idx: int) -> Path:
        return self.work_dir / f"blk_{int(idx):06d}.json"

    def _load_manifest(self) -> dict:
        if not self.manifest_path.exists():
            return self._empty_manifest()
        try:
            with open(self.manifest_path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, json.JSONDecodeError):
            return self._empty_manifest()
        if not isinstance(data, dict):
            return self._empty_manifest()
        if not isinstance(data.get("blocks"), dict):
            data["blocks"] = {}
        data.setdefault("version", 1)
        return data

    def _save_manifest(self, manifest: dict) -> None:
        raw = json.dumps(
            manifest, indent=2, sort_keys=True, ensure_ascii=False
        ).encode("utf-8")
        _atomic_write_bytes(self.manifest_path, raw)

    def has_block(self, idx: int) -> bool:
        """Return whether both the data and metadata files for block exist."""
        idx = int(idx)
        return (
            self._block_data_path(idx).is_file()
            and self._block_meta_path(idx).is_file()
        )

    def save_block(
        self,
        idx: int,
        data: bytes,
        meta: dict | None = None,
    ) -> None:
        """Persist block data, its metadata, and update the manifest."""
        idx = int(idx)
        if idx < 0:
            raise ValueError("Block index must be non-negative")
        metadata = {} if meta is None else dict(meta)
        data_bytes = bytes(data)
        meta_bytes = json.dumps(
            metadata, indent=2, sort_keys=True, ensure_ascii=False
        ).encode("utf-8")

        data_path = self._block_data_path(idx)
        meta_path = self._block_meta_path(idx)
        _atomic_write_bytes(data_path, data_bytes)
        _atomic_write_bytes(meta_path, meta_bytes)

        manifest = self._load_manifest()
        manifest["blocks"][str(idx)] = {
            "data_file": data_path.name,
            "meta_file": meta_path.name,
            "size": len(data_bytes),
        }
        self._save_manifest(manifest)

    def load_block(self, idx: int) -> tuple[bytes, dict]:
        """Load a saved block's bytes and metadata."""
        idx = int(idx)
        data_path = self._block_data_path(idx)
        meta_path = self._block_meta_path(idx)
        if not data_path.is_file() or not meta_path.is_file():
            raise FileNotFoundError(f"Checkpoint block {idx} does not exist")
        data = data_path.read_bytes()
        with open(meta_path, "r", encoding="utf-8") as handle:
            meta = json.load(handle)
        if not isinstance(meta, dict):
            raise ValueError(f"Metadata for block {idx} is not a JSON object")
        return data, meta

    def save_weights(self, blob: bytes) -> None:
        """Persist the model weights blob."""
        _atomic_write_bytes(self.weights_path, bytes(blob))

    def load_weights(self) -> bytes | None:
        """Load the saved weights blob, or ``None`` if not available."""
        if not self.weights_path.is_file():
            return None
        return self.weights_path.read_bytes()

    def save_state(self, state: dict) -> None:
        """Persist pipeline state as JSON."""
        if not isinstance(state, dict):
            raise TypeError("state must be a dict")
        raw = json.dumps(
            state, indent=2, sort_keys=True, ensure_ascii=False
        ).encode("utf-8")
        _atomic_write_bytes(self.state_path, raw)

    def load_state(self) -> dict | None:
        """Load pipeline state, or ``None`` if no state has been saved."""
        if not self.state_path.is_file():
            return None
        with open(self.state_path, "r", encoding="utf-8") as handle:
            state = json.load(handle)
        if not isinstance(state, dict):
            raise ValueError("Checkpoint state is not a JSON object")
        return state

    def completed_indices(self) -> list[int]:
        """Return sorted indices of blocks with both data and metadata present."""
        if not self.work_dir.is_dir():
            return []
        indices: set[int] = set()
        for path in self.work_dir.glob("blk_*.bin"):
            name = path.name
            if not name.startswith("blk_") or not name.endswith(".bin"):
                continue
            idx_text = name[4:-4]
            if not idx_text.isdigit():
                continue
            idx = int(idx_text)
            if self._block_meta_path(idx).is_file():
                indices.add(idx)
        return sorted(indices)

    def cleanup(self) -> None:
        """Remove the checkpoint directory and all saved checkpoint data."""
        if self.work_dir.is_dir():
            shutil.rmtree(self.work_dir, ignore_errors=True)
        elif self.work_dir.exists():
            try:
                self.work_dir.unlink()
            except OSError:
                pass

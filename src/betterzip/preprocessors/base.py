"""Base definitions for reversible preprocessors."""

from __future__ import annotations

from abc import ABC, abstractmethod


class Preprocessor(ABC):
    """Reversible transform that rearranges/transforms data before compression."""

    name: str

    @abstractmethod
    def forward(self, data: bytes) -> tuple[bytes, dict]:
        """Transform ``data`` and return the transformed bytes plus metadata."""
        raise NotImplementedError

    @abstractmethod
    def inverse(self, data: bytes, meta: dict) -> bytes:
        """Undo :meth:`forward`, reconstructing the original bytes exactly."""
        raise NotImplementedError


class NoopPreprocessor(Preprocessor):
    """Identity preprocessor."""

    name = "none"

    def forward(self, data: bytes) -> tuple[bytes, dict]:
        return data, {}

    def inverse(self, data: bytes, meta: dict) -> bytes:
        return data

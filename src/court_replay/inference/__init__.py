"""Batched detection: shared across live streams, or served to workers over HTTP."""

from .batcher import BatchingDetector
from .remote import RemoteDetector

__all__ = ["BatchingDetector", "RemoteDetector"]

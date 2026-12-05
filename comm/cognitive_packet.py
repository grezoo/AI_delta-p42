"""CDC Cross-Clock-Domain Ring Buffer & CRC-64/ECMA-182 CognitivePacket (Canon Gate 2)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import threading
import time
from typing import Deque, List, Optional
import uuid

import numpy as np

_CRC64_POLY = 0x42F0E1EBA9EA3693


def _build_crc64_table() -> List[int]:
    tbl: List[int] = []
    for i in range(256):
        crc = i << 56
        for _ in range(8):
            if crc & 0x8000000000000000:
                crc = ((crc << 1) ^ _CRC64_POLY) & 0xFFFFFFFFFFFFFFFF
            else:
                crc = (crc << 1) & 0xFFFFFFFFFFFFFFFF
        tbl.append(crc)
    return tbl


_CRC64_TABLE = _build_crc64_table()


def crc64_ecma182(data: bytes) -> int:
    """Computes CRC-64/ECMA-182 checksum over raw bytes via 256-entry LUT (~20x faster)."""
    crc = 0
    for b in data:
        idx = ((crc >> 56) ^ b) & 0xFF
        crc = ((crc << 8) & 0xFFFFFFFFFFFFFFFF) ^ _CRC64_TABLE[idx]
    return crc


@dataclass(frozen=True)
class CognitivePacket:
    timestamp_ns: int
    event_uuid: str
    source_module: str
    target_module: str
    summary: str
    crc64: int
    confidence: float = 1.0
    salience_score: float = 0.5
    payload_vec: Optional[np.ndarray] = None

    @classmethod
    def create(
        cls,
        source_module: str,
        target_module: str,
        summary: str,
        payload_vec: Optional[np.ndarray] = None,
        confidence: float = 1.0,
        salience_score: float = 0.5,
    ) -> "CognitivePacket":
        ts = time.time_ns()
        ev_id = str(uuid.uuid4())
        trimmed = summary[:240]
        vec_bytes = (
            np.asarray(payload_vec, dtype=np.float32).tobytes()
            if payload_vec is not None
            else b""
        )
        raw = f"{ts}|{ev_id}|{source_module}|{target_module}|{trimmed}".encode("utf-8") + b"|" + vec_bytes
        return cls(
            timestamp_ns=ts,
            event_uuid=ev_id,
            source_module=source_module,
            target_module=target_module,
            summary=trimmed,
            crc64=crc64_ecma182(raw),
            confidence=float(max(0.0, min(1.0, confidence))),
            salience_score=float(max(0.0, min(1.0, salience_score))),
            payload_vec=payload_vec.copy() if payload_vec is not None else None,
        )

    def age_ms(self, now_ns: Optional[int] = None) -> float:
        ref = time.time_ns() if now_ns is None else now_ns
        return max(0.0, (ref - self.timestamp_ns) / 1e6)

    def verify_crc(self) -> bool:
        vec_bytes = (
            np.asarray(self.payload_vec, dtype=np.float32).tobytes()
            if self.payload_vec is not None
            else b""
        )
        raw = f"{self.timestamp_ns}|{self.event_uuid}|{self.source_module}|{self.target_module}|{self.summary}".encode("utf-8") + b"|" + vec_bytes
        return crc64_ecma182(raw) == self.crc64


class CDCRingBuffer:
    """Thread-safe Clock-Domain-Crossing FIFO Ring Buffer with time-windowed fusion."""

    def __init__(self, capacity: int = 4096) -> None:
        self.capacity = int(capacity)
        self._lock = threading.RLock()
        self._buf: Deque[CognitivePacket] = deque(maxlen=self.capacity)
        self.total_pushed: int = 0

    def push(self, pkt: CognitivePacket) -> None:
        with self._lock:
            self._buf.append(pkt)
            self.total_pushed += 1

    def pop(self) -> Optional[CognitivePacket]:
        with self._lock:
            return self._buf.popleft() if self._buf else None

    def snapshot_recent(self, n: int = 16) -> List[CognitivePacket]:
        with self._lock:
            return list(self._buf)[-n:]

    def reconstruct_window(self, window_ms: float = 500.0) -> List[CognitivePacket]:
        """Returns valid packets within the freshness window (prevents stale sensor fusion)."""
        now_ns = time.time_ns()
        with self._lock:
            return [p for p in self._buf if p.age_ms(now_ns) <= window_ms]

    def ignite_workspace(self, window_ms: float = 500.0) -> Optional[CognitivePacket]:
        """Global Neuronal Workspace competition: CRC-verified highest-salience packet ignites."""
        now_ns = time.time_ns()
        best: Optional[CognitivePacket] = None
        best_score = -1.0
        with self._lock:
            for p in self._buf:
                age = p.age_ms(now_ns)
                if age > window_ms or not p.verify_crc():
                    continue
                recency = max(0.1, 1.0 - (age / max(1.0, window_ms)))
                score = p.salience_score * p.confidence * recency
                if score > best_score:
                    best_score = score
                    best = p
        return best

    def __len__(self) -> int:
        with self._lock:
            return len(self._buf)

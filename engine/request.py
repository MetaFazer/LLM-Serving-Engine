"""Request dataclass and lifecycle state definitions."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class RequestStatus(str, Enum):
    """Lifecycle state of a generation request inside the serving engine."""

    WAITING = "WAITING"
    RUNNING = "RUNNING"
    FINISHED = "FINISHED"


@dataclass
class Request:
    """Tracks token sequence, sampling config, status, and timestamps."""

    request_id: str
    prompt_ids: list[int]
    max_new_tokens: int
    temperature: float = 0.0
    top_k: Optional[int] = None
    prompt_text: str = ""
    generated_ids: list[int] = field(default_factory=list)
    status: RequestStatus = RequestStatus.WAITING
    arrival_time: float = field(default_factory=time.perf_counter)
    first_token_time: Optional[float] = None
    finish_time: Optional[float] = None
    # True until initial prefill (or post-preemption recompute prefill) runs.
    needs_prefill: bool = True
    # Number of tokens currently materialized in the paged KV cache.
    kv_seq_len: int = 0
    # Final KV blocks held immediately prior to eviction (for telemetry).
    peak_blocks_held: int = 0
    preemption_count: int = 0

    def __post_init__(self) -> None:
        if self.max_new_tokens < 0:
            raise ValueError(
                f"max_new_tokens must be non-negative, got {self.max_new_tokens}."
            )
        if self.temperature < 0.0:
            raise ValueError(
                f"temperature must be non-negative, got {self.temperature}."
            )
        if self.top_k is not None and self.top_k <= 0:
            raise ValueError(f"top_k must be positive when set, got {self.top_k}.")

    @property
    def all_token_ids(self) -> list[int]:
        """Full sequence of prompt tokens followed by generated tokens."""
        return self.prompt_ids + self.generated_ids

    @property
    def total_seq_len(self) -> int:
        """Total number of tokens (prompt + generated so far)."""
        return len(self.prompt_ids) + len(self.generated_ids)

    @property
    def ttft_s(self) -> Optional[float]:
        """Time to first token in seconds, if at least one token was emitted."""
        if self.first_token_time is None:
            return None
        return self.first_token_time - self.arrival_time

    @property
    def latency_s(self) -> Optional[float]:
        """End-to-end latency in seconds, if the request has finished."""
        if self.finish_time is None:
            return None
        return self.finish_time - self.arrival_time

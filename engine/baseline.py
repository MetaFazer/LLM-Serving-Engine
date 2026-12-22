"""Naive single-request and static-batching baseline with contiguous KV cache.

This module serves as the "before" system for benchmarking against continuous
batching and paged KV caching:
  - Groups requests into fixed batches of size ``B``.
  - Pre-allocates a contiguous KV tensor buffer sized to ``max_seq_len`` per
    request in every batch (wasting memory on shorter sequences).
  - Uses left-padding with explicit ``attention_mask`` and ``position_ids``
    so all prompts align at their final token before decoding.
  - Does NOT evict finished requests early: finished slots remain allocated
    and keep advancing until the longest request in the batch finishes.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional, Sequence

import torch
from torch import Tensor

from engine.model import GPT2Model


@dataclass(frozen=True)
class BaselineRequest:
    """Input specification for a single baseline generation request."""

    request_id: str
    prompt: str
    max_new_tokens: int
    temperature: float = 0.0

    def __post_init__(self) -> None:
        if self.max_new_tokens < 0:
            raise ValueError(
                f"max_new_tokens must be non-negative, got {self.max_new_tokens}."
            )
        if self.temperature < 0.0:
            raise ValueError(
                f"temperature must be non-negative, got {self.temperature}."
            )


@dataclass
class RequestResult:
    """Per-request output and latency metrics produced by the baseline."""

    request_id: str
    prompt_ids: list[int]
    generated_ids: list[int]
    generated_text: str
    ttft_s: float
    latency_s: float
    wasted_decode_steps: int

    @property
    def all_token_ids(self) -> list[int]:
        """Full sequence of prompt tokens followed by generated tokens."""
        return self.prompt_ids + self.generated_ids

    @property
    def total_tokens(self) -> int:
        """Total KV slots genuinely occupied by this request."""
        return len(self.prompt_ids) + len(self.generated_ids)


@dataclass
class BaselineMetrics:
    """Aggregate throughput, latency, and KV-memory telemetry for a run."""

    results: list[RequestResult] = field(default_factory=list)
    total_time_s: float = 0.0
    total_generated_tokens: int = 0
    throughput_tok_s: float = 0.0
    mean_ttft_s: float = 0.0
    mean_latency_s: float = 0.0
    p95_latency_s: float = 0.0
    kv_bytes_per_token: int = 0
    peak_kv_reserved_tokens: int = 0
    peak_kv_used_tokens: int = 0
    peak_kv_reserved_bytes: int = 0
    peak_kv_used_bytes: int = 0
    total_kv_reserved_tokens: int = 0
    total_kv_used_tokens: int = 0
    total_kv_reserved_bytes: int = 0
    total_kv_used_bytes: int = 0
    kv_memory_waste_pct: float = 0.0
    total_wasted_decode_steps: int = 0


def _sample_next_token(logits: Tensor, temperature: float) -> Tensor:
    """Sample next token IDs of shape ``[batch, 1]`` from logits ``[batch, vocab]``."""
    if temperature == 0.0:
        return logits.argmax(dim=-1, keepdim=True)
    probs = torch.softmax(logits / temperature, dim=-1)
    return torch.multinomial(probs, num_samples=1)


def _percentile(values: Sequence[float], pct: float) -> float:
    """Linear-interpolated percentile without requiring numpy."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * frac


class StaticBatchEngine:
    """Naive static-batching engine backed by contiguous per-batch KV buffers."""

    def __init__(
        self,
        model: GPT2Model,
        tokenizer,
        max_seq_len: int = 256,
        device: Optional[str] = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.device = torch.device(
            device if device is not None else next(model.parameters()).device
        )
        self.dtype = next(model.parameters()).dtype
        self.pad_token_id = (
            tokenizer.eos_token_id
            if tokenizer.eos_token_id is not None
            else model.config.pad_token_id
        )
        self.eos_token_id = (
            tokenizer.eos_token_id
            if tokenizer.eos_token_id is not None
            else model.config.eos_token_id
        )
        self.kv_bytes_per_token = (
            2
            * model.config.n_layer
            * model.config.n_head
            * model.config.head_dim
            * torch.empty((), dtype=self.dtype).element_size()
        )

    def _allocate_contiguous_kv(
        self, batch_size: int
    ) -> list[tuple[Tensor, Tensor]]:
        """Pre-allocate a fixed ``max_seq_len`` contiguous KV buffer per layer."""
        cfg = self.model.config
        shape = (batch_size, cfg.n_head, self.max_seq_len, cfg.head_dim)
        return [
            (
                torch.zeros(shape, dtype=self.dtype, device=self.device),
                torch.zeros(shape, dtype=self.dtype, device=self.device),
            )
            for _ in range(cfg.n_layer)
        ]


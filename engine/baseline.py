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

    def _run_batch(
        self, batch: list[BaselineRequest]
    ) -> tuple[list[RequestResult], int, int]:
        """Execute one static batch without early eviction.

        Returns ``(results, batch_reserved_tokens, batch_used_tokens)``.
        """
        bsz = len(batch)
        prompt_token_lists = [
            self.tokenizer.encode(req.prompt) for req in batch
        ]
        prompt_lens = [len(ids) for ids in prompt_token_lists]
        max_prompt_len = max(prompt_lens)
        max_batch_new_tokens = max(req.max_new_tokens for req in batch)

        for req, p_len in zip(batch, prompt_lens):
            if p_len == 0:
                raise ValueError(f"Request {req.request_id!r} has an empty prompt.")
            if p_len + req.max_new_tokens > self.max_seq_len:
                raise ValueError(
                    f"Request {req.request_id!r} needs {p_len + req.max_new_tokens} "
                    f"tokens, exceeding max_seq_len={self.max_seq_len}."
                )

        batch_start = time.perf_counter()

        # Pre-allocate full contiguous KV buffer for the entire batch.
        kv_buffers = self._allocate_contiguous_kv(bsz)
        reserved_tokens = bsz * self.max_seq_len

        # Build left-padded prompt inputs so the last column holds each prompt's
        # final token regardless of individual prompt length.
        pad_lens = [max_prompt_len - p_len for p_len in prompt_lens]
        input_ids = torch.full(
            (bsz, max_prompt_len),
            self.pad_token_id,
            dtype=torch.long,
            device=self.device,
        )
        attention_mask = torch.zeros(
            (bsz, max_prompt_len),
            dtype=torch.long,
            device=self.device,
        )
        position_ids = torch.zeros(
            (bsz, max_prompt_len),
            dtype=torch.long,
            device=self.device,
        )
        for i, (ids, p_len, pad_len) in enumerate(
            zip(prompt_token_lists, prompt_lens, pad_lens)
        ):
            input_ids[i, pad_len:] = torch.tensor(
                ids, dtype=torch.long, device=self.device
            )
            attention_mask[i, pad_len:] = 1
            position_ids[i, pad_len:] = torch.arange(
                p_len, dtype=torch.long, device=self.device
            )

        generated: list[list[int]] = [[] for _ in range(bsz)]
        finished = [req.max_new_tokens == 0 for req in batch]
        ttft_s = [0.0 for _ in range(bsz)]
        finish_s = [0.0 for _ in range(bsz)]
        wasted_decode_steps = [0 for _ in range(bsz)]

        with torch.no_grad():
            if max_batch_new_tokens > 0:
                # --- Prefill ---
                logits, present_kv = self.model(
                    input_ids,
                    past_kv=None,
                    position_ids=position_ids,
                    attention_mask=attention_mask,
                    use_cache=True,
                )
                assert present_kv is not None
                for layer_idx, (k_new, v_new) in enumerate(present_kv):
                    kv_buffers[layer_idx][0][:, :, :max_prompt_len, :].copy_(k_new)
                    kv_buffers[layer_idx][1][:, :, :max_prompt_len, :].copy_(v_new)

                now = time.perf_counter()
                last_logits = logits[:, -1, :]
                next_tokens = torch.zeros(
                    (bsz, 1), dtype=torch.long, device=self.device
                )
                for i, req in enumerate(batch):
                    if finished[i]:
                        next_tokens[i, 0] = self.pad_token_id
                        finish_s[i] = now - batch_start
                        continue
                    tok = int(
                        _sample_next_token(last_logits[i : i + 1], req.temperature).item()
                    )
                    generated[i].append(tok)
                    ttft_s[i] = now - batch_start
                    next_tokens[i, 0] = tok
                    if tok == self.eos_token_id or len(generated[i]) >= req.max_new_tokens:
                        finished[i] = True
                        finish_s[i] = now - batch_start

                # --- Decode (no early eviction!) ---
                cur_pos = max_prompt_len
                while not all(finished):
                    # Count dummy decode steps executed for already-finished rows.
                    for i in range(bsz):
                        if finished[i]:
                            wasted_decode_steps[i] += 1

                    # Extend attention mask by one valid column for the step.
                    step_mask_col = torch.ones(
                        (bsz, 1), dtype=torch.long, device=self.device
                    )
                    attention_mask = torch.cat([attention_mask, step_mask_col], dim=1)

                    step_offset = cur_pos - max_prompt_len
                    step_pos_ids = torch.tensor(
                        [
                            [prompt_lens[i] + step_offset]
                            for i in range(bsz)
                        ],
                        dtype=torch.long,
                        device=self.device,
                    )

                    # Read only the filled prefix of the pre-allocated contiguous buffer.
                    past_view = [
                        (k_buf[:, :, :cur_pos, :], v_buf[:, :, :cur_pos, :])
                        for k_buf, v_buf in kv_buffers
                    ]
                    logits, present_kv = self.model(
                        next_tokens,
                        past_kv=past_view,
                        position_ids=step_pos_ids,
                        attention_mask=attention_mask,
                        use_cache=True,
                    )
                    assert present_kv is not None
                    for layer_idx, (k_new, v_new) in enumerate(present_kv):
                        kv_buffers[layer_idx][0][:, :, cur_pos : cur_pos + 1, :].copy_(
                            k_new[:, :, -1:, :]
                        )
                        kv_buffers[layer_idx][1][:, :, cur_pos : cur_pos + 1, :].copy_(
                            v_new[:, :, -1:, :]
                        )

                    cur_pos += 1
                    now = time.perf_counter()
                    last_logits = logits[:, -1, :]
                    new_next_tokens = torch.full(
                        (bsz, 1),
                        self.pad_token_id,
                        dtype=torch.long,
                        device=self.device,
                    )
                    for i, req in enumerate(batch):
                        if finished[i]:
                            continue
                        tok = int(
                            _sample_next_token(
                                last_logits[i : i + 1], req.temperature
                            ).item()
                        )
                        generated[i].append(tok)
                        new_next_tokens[i, 0] = tok
                        if (
                            tok == self.eos_token_id
                            or len(generated[i]) >= req.max_new_tokens
                        ):
                            finished[i] = True
                            finish_s[i] = now - batch_start
                    next_tokens = new_next_tokens
            else:
                elapsed = time.perf_counter() - batch_start
                finish_s = [elapsed for _ in range(bsz)]

        results: list[RequestResult] = []
        used_tokens = 0
        for i, req in enumerate(batch):
            used_tokens += len(prompt_token_lists[i]) + len(generated[i])
            results.append(
                RequestResult(
                    request_id=req.request_id,
                    prompt_ids=prompt_token_lists[i],
                    generated_ids=generated[i],
                    generated_text=self.tokenizer.decode(generated[i]),
                    ttft_s=ttft_s[i],
                    latency_s=finish_s[i],
                    wasted_decode_steps=wasted_decode_steps[i],
                )
            )
        return results, reserved_tokens, used_tokens

    def generate_single(
        self,
        prompt: str,
        max_new_tokens: int,
        temperature: float = 0.0,
        request_id: str = "req-0",
    ) -> BaselineMetrics:
        """Run a single request through the contiguous baseline."""
        return self.generate_batch(
            [
                BaselineRequest(
                    request_id=request_id,
                    prompt=prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                )
            ],
            batch_size=1,
        )

    def generate_batch(
        self,
        requests: Sequence[BaselineRequest],
        batch_size: int = 4,
    ) -> BaselineMetrics:
        """Process requests sequentially in fixed static batches of ``batch_size``."""
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")
        if not requests:
            return BaselineMetrics(kv_bytes_per_token=self.kv_bytes_per_token)

        run_start = time.perf_counter()
        all_results: list[RequestResult] = []
        peak_reserved = 0
        peak_used = 0
        total_reserved = 0
        total_used = 0

        for start in range(0, len(requests), batch_size):
            chunk = list(requests[start : start + batch_size])
            batch_results, reserved_tok, used_tok = self._run_batch(chunk)
            all_results.extend(batch_results)
            peak_reserved = max(peak_reserved, reserved_tok)
            peak_used = max(peak_used, used_tok)
            total_reserved += reserved_tok
            total_used += used_tok

        total_time = time.perf_counter() - run_start
        total_gen_tokens = sum(len(r.generated_ids) for r in all_results)
        ttfts = [r.ttft_s for r in all_results]
        latencies = [r.latency_s for r in all_results]
        waste_pct = (
            100.0 * (1.0 - total_used / total_reserved) if total_reserved > 0 else 0.0
        )

        return BaselineMetrics(
            results=all_results,
            total_time_s=total_time,
            total_generated_tokens=total_gen_tokens,
            throughput_tok_s=(
                total_gen_tokens / total_time if total_time > 0 else 0.0
            ),
            mean_ttft_s=sum(ttfts) / len(ttfts),
            mean_latency_s=sum(latencies) / len(latencies),
            p95_latency_s=_percentile(latencies, 95.0),
            kv_bytes_per_token=self.kv_bytes_per_token,
            peak_kv_reserved_tokens=peak_reserved,
            peak_kv_used_tokens=peak_used,
            peak_kv_reserved_bytes=peak_reserved * self.kv_bytes_per_token,
            peak_kv_used_bytes=peak_used * self.kv_bytes_per_token,
            total_kv_reserved_tokens=total_reserved,
            total_kv_used_tokens=total_used,
            total_kv_reserved_bytes=total_reserved * self.kv_bytes_per_token,
            total_kv_used_bytes=total_used * self.kv_bytes_per_token,
            kv_memory_waste_pct=waste_pct,
            total_wasted_decode_steps=sum(r.wasted_decode_steps for r in all_results),
        )

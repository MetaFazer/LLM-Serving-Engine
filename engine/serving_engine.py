"""High-level LLM serving engine coordinating model, paged KV cache, and scheduler."""

from __future__ import annotations

import time
import uuid
from typing import Optional

import torch
from torch import Tensor

from engine.config import EngineConfig
from engine.kv_cache import BlockManager, PagedKVContext
from engine.model import GPT2Model
from engine.request import Request
from engine.scheduler import Scheduler


def _sample_token(logits: Tensor, temperature: float, top_k: Optional[int]) -> int:
    """Sample a single token ID from a 1-D logit vector ``[vocab_size]``."""
    if temperature == 0.0:
        return int(logits.argmax(dim=-1).item())

    scaled = logits / temperature
    if top_k is not None and top_k < scaled.numel():
        top_vals, top_idx = torch.topk(scaled, k=top_k)
        probs = torch.softmax(top_vals, dim=-1)
        choice = int(torch.multinomial(probs, num_samples=1).item())
        return int(top_idx[choice].item())

    probs = torch.softmax(scaled, dim=-1)
    return int(torch.multinomial(probs, num_samples=1).item())


class ServingEngine:
    """Continuous-batching, paged-KV serving engine for GPT-2 small."""

    def __init__(
        self,
        model: GPT2Model,
        tokenizer,
        config: Optional[EngineConfig] = None,
    ) -> None:
        self.config = config or EngineConfig(model_config=model.config)
        self.model = model
        self.tokenizer = tokenizer
        self.device = torch.device(self.config.device)
        self.dtype = next(model.parameters()).dtype
        self.eos_token_id = (
            tokenizer.eos_token_id
            if tokenizer.eos_token_id is not None
            else model.config.eos_token_id
        )

        self.block_manager = BlockManager(
            num_blocks=self.config.num_blocks,
            block_size=self.config.block_size,
            num_layers=model.config.n_layer,
            num_heads=model.config.n_head,
            head_dim=model.config.head_dim,
            dtype=self.dtype,
            device=self.device,
        )
        self.scheduler = Scheduler(
            block_manager=self.block_manager,
            max_running_requests=self.config.max_running_requests,
        )

        self.kv_bytes_per_token = (
            2
            * model.config.n_layer
            * model.config.n_head
            * model.config.head_dim
            * torch.empty((), dtype=self.dtype).element_size()
        )

        # Telemetry & run history
        self.completed_requests: list[Request] = []
        self.completion_order: list[str] = []
        self.step_logs: list[str] = []
        self.peak_blocks_used: int = 0
        self.peak_tokens_used: int = 0
        self.total_generated_tokens: int = 0

    def reset_metrics(self) -> None:
        """Clear accumulated telemetry between independent benchmark runs."""
        self.completed_requests.clear()
        self.completion_order.clear()
        self.step_logs.clear()
        self.peak_blocks_used = 0
        self.peak_tokens_used = 0
        self.total_generated_tokens = 0
        self.scheduler.step_count = 0
        self.scheduler.total_preemptions = 0

    def add_request(
        self,
        prompt: str,
        max_new_tokens: int,
        temperature: float = 0.0,
        top_k: Optional[int] = None,
        request_id: Optional[str] = None,
    ) -> Request:
        """Tokenize and enqueue a new request for continuous-batching execution."""
        prompt_ids = self.tokenizer.encode(prompt)
        if not prompt_ids:
            raise ValueError("Prompt must tokenize to at least one token.")
        rid = request_id or f"req-{uuid.uuid4().hex[:8]}"
        req = Request(
            request_id=rid,
            prompt_ids=prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            prompt_text=prompt,
            arrival_time=time.perf_counter(),
        )
        self.scheduler.add_request(req)
        return req

    def has_pending(self) -> bool:
        """Return True if any request is waiting or actively running."""
        return self.scheduler.has_pending_requests()

    def _record_pool_peaks(self) -> None:
        stats = self.block_manager.get_stats()
        self.peak_blocks_used = max(self.peak_blocks_used, int(stats["used_blocks"]))
        self.peak_tokens_used = max(self.peak_tokens_used, int(stats["used_tokens"]))

    def _finalize_token(
        self,
        req: Request,
        token_id: int,
        now: float,
    ) -> tuple[str, str, bool]:
        """Append a sampled token to ``req`` and check stop conditions."""
        if req.first_token_time is None:
            req.first_token_time = now
        req.generated_ids.append(token_id)
        self.total_generated_tokens += 1

        is_finished = (
            token_id == self.eos_token_id
            or len(req.generated_ids) >= req.max_new_tokens
        )
        if is_finished:
            req.finish_time = now

        token_text = self.tokenizer.decode([token_id])
        return (req.request_id, token_text, is_finished)

    def step(self) -> list[tuple[str, str, bool]]:
        """Execute one iteration-level continuous-batching step.

        Steps:
          1. Admit waiting requests whose prompts fit in free KV blocks.
          2. Run prefill for newly admitted (or recomputing) requests and
             batched decode for active running requests via ``PagedKVContext``.
          3. Sample next token per request and record ``(request_id, token_text, is_finished)``.
          4. Immediately evict finished requests and free their KV blocks.
          5. Emit structured per-step telemetry log.
        """
        if not self.has_pending():
            return []

        prefill_reqs, decode_reqs = self.scheduler.admit()
        outputs: list[tuple[str, str, bool]] = []
        finished_reqs: list[Request] = []

        with torch.no_grad():
            # --- Prefill phase (newly admitted or preempted-then-readmitted) ---
            for req in prefill_reqs:
                if req.max_new_tokens == 0:
                    req.finish_time = time.perf_counter()
                    finished_reqs.append(req)
                    outputs.append((req.request_id, "", True))
                    continue

                prefix_ids = req.all_token_ids
                input_ids = torch.tensor(
                    [prefix_ids], dtype=torch.long, device=self.device
                )
                paged_ctx = PagedKVContext(
                    block_manager=self.block_manager,
                    request_ids=[req.request_id],
                    start_positions=[0],
                )
                logits, _ = self.model(input_ids, paged_ctx=paged_ctx)
                req.kv_seq_len = len(prefix_ids)
                req.needs_prefill = False

                tok = _sample_token(logits[0, -1, :], req.temperature, req.top_k)
                event = self._finalize_token(req, tok, time.perf_counter())
                outputs.append(event)
                if event[2]:
                    finished_reqs.append(req)

            # --- Batched decode phase (all existing active requests) ---
            if decode_reqs:
                active_decode = self.scheduler.reserve_decode_slots(decode_reqs)
                if active_decode:
                    rids = [r.request_id for r in active_decode]
                    start_positions = [r.kv_seq_len for r in active_decode]
                    step_ids = torch.tensor(
                        [[r.generated_ids[-1]] for r in active_decode],
                        dtype=torch.long,
                        device=self.device,
                    )
                    paged_ctx = PagedKVContext(
                        block_manager=self.block_manager,
                        request_ids=rids,
                        start_positions=start_positions,
                    )
                    logits, _ = self.model(step_ids, paged_ctx=paged_ctx)
                    now = time.perf_counter()
                    for i, req in enumerate(active_decode):
                        req.kv_seq_len += 1
                        tok = _sample_token(
                            logits[i, -1, :], req.temperature, req.top_k
                        )
                        event = self._finalize_token(req, tok, now)
                        outputs.append(event)
                        if event[2]:
                            finished_reqs.append(req)

        # Record peak pool occupancy BEFORE freeing finished requests this step.
        self._record_pool_peaks()

        # --- Immediate eviction & block freeing ---
        finished_ids = [r.request_id for r in finished_reqs]
        if finished_reqs:
            self.scheduler.evict_finished(finished_reqs)
            self.completed_requests.extend(finished_reqs)
            self.completion_order.extend(finished_ids)

        # --- Per-step telemetry ---
        log_line = self.scheduler.log_step(finished_ids)
        self.step_logs.append(log_line)
        return outputs

    def run_until_complete(self) -> list[Request]:
        """Drive ``step()`` until all waiting and running requests finish."""
        while self.has_pending():
            self.step()
        return list(self.completed_requests)

    def get_metrics(self) -> dict[str, int | float]:
        """Return live scheduler and KV pool metrics (used by server & benchmarks)."""
        stats = self.block_manager.get_stats()
        return {
            "running": len(self.scheduler.running),
            "waiting": len(self.scheduler.waiting),
            "blocks_used": int(stats["used_blocks"]),
            "blocks_total": int(stats["total_blocks"]),
            "blocks_free": int(stats["free_blocks"]),
            "utilization_pct": float(stats["utilization_pct"]),
            "fragmentation_waste_pct": float(stats["fragmentation_waste_pct"]),
            "peak_blocks_used": self.peak_blocks_used,
            "peak_tokens_used": self.peak_tokens_used,
            "peak_kv_reserved_tokens": self.peak_blocks_used * self.config.block_size,
            "peak_kv_reserved_bytes": (
                self.peak_blocks_used
                * self.config.block_size
                * self.kv_bytes_per_token
            ),
            "peak_kv_used_bytes": self.peak_tokens_used * self.kv_bytes_per_token,
            "kv_bytes_per_token": self.kv_bytes_per_token,
            "total_steps": self.scheduler.step_count,
            "total_preemptions": self.scheduler.total_preemptions,
            "total_generated_tokens": self.total_generated_tokens,
            "completed_requests": len(self.completed_requests),
        }

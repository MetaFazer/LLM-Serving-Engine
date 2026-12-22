"""Iteration-level continuous batching scheduler with FCFS admission and preemption."""

from __future__ import annotations

import logging
from collections import deque

from engine.kv_cache import BlockManager
from engine.request import Request, RequestStatus

logger = logging.getLogger(__name__)


class Scheduler:
    """Manages ``waiting`` and ``running`` queues across decode iterations.

    Policy:
      - **Admission (FCFS):** Admit from the front of ``waiting`` while
        ``len(running) < max_running_requests`` and the physical KV pool has
        enough free blocks for the request's full token prefix (prompt plus
        any tokens generated before a prior preemption).
      - **Decode slot reservation & preemption:** Before a decode step, if a
        running request crosses a block boundary and the pool has no free
        blocks, preempt the most recently added running request (freeing its
        blocks and placing it back at the front of ``waiting`` for recompute).
      - **Immediate eviction:** Finished requests are removed from ``running``
        and their physical blocks are returned to ``free_blocks`` right away.
    """

    def __init__(
        self,
        block_manager: BlockManager,
        max_running_requests: int = 16,
    ) -> None:
        if max_running_requests <= 0:
            raise ValueError(
                f"max_running_requests must be positive, got {max_running_requests}."
            )
        self.block_manager = block_manager
        self.max_running_requests = max_running_requests

        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        self.step_count: int = 0
        self.total_preemptions: int = 0

    def add_request(self, request: Request) -> None:
        """Enqueue a new request into the waiting queue."""
        max_cap = self.block_manager.num_blocks * self.block_manager.block_size
        if request.total_seq_len > max_cap:
            raise ValueError(
                f"Request {request.request_id!r} prompt length {request.total_seq_len} "
                f"exceeds total KV pool capacity ({max_cap} tokens)."
            )
        request.status = RequestStatus.WAITING
        request.needs_prefill = True
        request.kv_seq_len = 0
        self.waiting.append(request)

    def has_pending_requests(self) -> bool:
        """Return True if any request is waiting or currently running."""
        return bool(self.waiting or self.running)

    def admit(self) -> tuple[list[Request], list[Request]]:
        """Admit eligible waiting requests and split ``running`` into prefill/decode.

        Returns ``(prefill_requests, decode_requests)`` for the current step.
        """
        while self.waiting and len(self.running) < self.max_running_requests:
            head = self.waiting[0]
            needed_tokens = head.total_seq_len
            max_cap = self.block_manager.num_blocks * self.block_manager.block_size
            if needed_tokens > max_cap:
                raise RuntimeError(
                    f"Request {head.request_id!r} needs {needed_tokens} KV tokens, "
                    f"exceeding total pool capacity {max_cap}."
                )
            if not self.block_manager.can_allocate(needed_tokens):
                # FCFS head-of-line: wait until running requests free blocks.
                break

            req = self.waiting.popleft()
            self.block_manager.allocate_prompt(req.request_id, needed_tokens)
            req.status = RequestStatus.RUNNING
            req.needs_prefill = True
            req.kv_seq_len = 0
            req.peak_blocks_held = max(
                req.peak_blocks_held,
                len(self.block_manager.get_block_table(req.request_id)),
            )
            self.running.append(req)

        prefill_reqs = [r for r in self.running if r.needs_prefill]
        decode_reqs = [r for r in self.running if not r.needs_prefill]
        return prefill_reqs, decode_reqs

    def _preempt_request(self, req: Request) -> None:
        """Evict a running request temporarily and return it to front of ``waiting``."""
        self.running.remove(req)
        self.block_manager.free(req.request_id)
        req.status = RequestStatus.WAITING
        req.needs_prefill = True
        req.kv_seq_len = 0
        req.preemption_count += 1
        self.total_preemptions += 1
        # Place at front so it resumes ahead of newer arrivals once blocks free.
        self.waiting.appendleft(req)

    def reserve_decode_slots(
        self, decode_reqs: list[Request]
    ) -> list[Request]:
        """Ensure every active decode request has a physical KV slot for this step.

        Preempts the newest decode request(s) if multiple requests hit a block
        boundary simultaneously with insufficient free blocks.
        """
        active = list(decode_reqs)
        i = 0
        while i < len(active):
            req = active[i]
            while not self.block_manager.can_append_slot(req.kv_seq_len):
                # Find a victim (prefer the newest decode request other than req).
                if len(active) <= 1:
                    raise RuntimeError(
                        f"Out of KV cache blocks: single running request "
                        f"{req.request_id!r} cannot grow past seq_len={req.kv_seq_len} "
                        f"(pool capacity={self.block_manager.num_blocks * self.block_manager.block_size})."
                    )
                victim = active.pop()
                if victim is req:
                    # Fallback if req happened to be last: preempt previous item.
                    active.append(victim)
                    victim = active.pop(len(active) - 2)
                self._preempt_request(victim)
                if victim in active[:i]:
                    i -= 1

            self.block_manager.append_slot(req.request_id, req.kv_seq_len)
            req.peak_blocks_held = max(
                req.peak_blocks_held,
                len(self.block_manager.get_block_table(req.request_id)),
            )
            i += 1
        return active

    def evict_finished(self, finished_reqs: list[Request]) -> None:
        """Immediately remove finished requests and release all their KV blocks."""
        for req in finished_reqs:
            if req in self.running:
                self.running.remove(req)
            if req.request_id in self.block_manager.block_tables:
                req.peak_blocks_held = max(
                    req.peak_blocks_held,
                    len(self.block_manager.get_block_table(req.request_id)),
                )
                self.block_manager.free(req.request_id)
            req.status = RequestStatus.FINISHED

    def log_step(self, finished_ids: list[str]) -> str:
        """Format and emit structured per-step scheduling telemetry."""
        self.step_count += 1
        stats = self.block_manager.get_stats()
        msg = (
            f"[Step {self.step_count}] "
            f"running={len(self.running)} | "
            f"waiting={len(self.waiting)} | "
            f"blocks={stats['used_blocks']}/{stats['total_blocks']} "
            f"({stats['utilization_pct']:.1f}%) | "
            f"finished={finished_ids}"
        )
        logger.info(msg)
        return msg

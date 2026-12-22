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


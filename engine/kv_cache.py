"""Paged KV cache physical block pool and OS-style BlockManager.

Design tradeoff (honest PagedAttention note):
    Production vLLM computes attention directly over non-contiguous KV blocks
    inside a custom CUDA kernel. Because this engine targets pure PyTorch
    (CPU-first with optional CUDA), ``BlockManager.gather_kv()`` explicitly
    gathers a request's scattered physical blocks via its ``block_table`` into
    a temporary contiguous ``[1, num_heads, seq_len, head_dim]`` tensor right
    before computing scaled dot-product attention. This keeps the exact virtual
    memory paging semantics (dynamic allocation, zero contiguous over-reservation,
    instant block reuse) while trading gather copy overhead for portability and
    readability.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor


class BlockManager:
    """Manages a single pre-allocated physical KV block pool across requests.

    Physical layout:
        ``k_pool`` and ``v_pool`` each have shape:
        ``[num_blocks, num_layers, num_heads, block_size, head_dim]``.
    """

    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> None:
        if num_blocks <= 0:
            raise ValueError(f"num_blocks must be positive, got {num_blocks}.")
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}.")

        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = torch.device(device)

        pool_shape = (num_blocks, num_layers, num_heads, block_size, head_dim)
        self.k_pool: Tensor = torch.zeros(pool_shape, dtype=dtype, device=self.device)
        self.v_pool: Tensor = torch.zeros(pool_shape, dtype=dtype, device=self.device)

        # OS-style free list of physical block IDs.
        self.free_blocks: deque[int] = deque(range(num_blocks))
        # Page table mapping request_id -> ordered list of physical block IDs.
        self.block_tables: dict[str, list[int]] = {}
        # Tracks actual number of valid KV tokens stored per active request.
        self.token_counts: dict[str, int] = {}

    def blocks_needed(self, num_tokens: int) -> int:
        """Return the number of physical blocks required for ``num_tokens``."""
        if num_tokens < 0:
            raise ValueError(f"num_tokens must be non-negative, got {num_tokens}.")
        if num_tokens == 0:
            return 0
        return math.ceil(num_tokens / self.block_size)

    def can_allocate(self, num_tokens: int) -> bool:
        """Return True if enough free blocks exist for ``num_tokens``."""
        return len(self.free_blocks) >= self.blocks_needed(num_tokens)

    def can_append_slot(self, current_seq_len: int) -> bool:
        """Return True if appending one token at ``current_seq_len`` can succeed."""
        if current_seq_len % self.block_size == 0:
            return len(self.free_blocks) >= 1
        return True

    def allocate_prompt(self, request_id: str, num_tokens: int) -> list[int]:
        """Allocate initial physical blocks for a request's prompt."""
        if request_id in self.block_tables:
            raise ValueError(f"Request {request_id!r} already has allocated blocks.")
        needed = self.blocks_needed(num_tokens)
        if len(self.free_blocks) < needed:
            raise RuntimeError(
                f"Out of KV cache blocks for request {request_id!r}: "
                f"need {needed}, have {len(self.free_blocks)} free."
            )

        allocated = [self.free_blocks.popleft() for _ in range(needed)]
        self.block_tables[request_id] = allocated
        self.token_counts[request_id] = 0
        return list(allocated)

    def append_slot(self, request_id: str, current_seq_len: int) -> None:
        """Allocate a new block only when crossing a ``block_size`` boundary.

        ``current_seq_len`` is the number of tokens already stored before
        writing the next token at index ``current_seq_len``.
        """
        if request_id not in self.block_tables:
            raise KeyError(f"Request {request_id!r} is not allocated in BlockManager.")
        if current_seq_len < 0:
            raise ValueError(
                f"current_seq_len must be non-negative, got {current_seq_len}."
            )

        if current_seq_len % self.block_size == 0:
            table = self.block_tables[request_id]
            if current_seq_len >= len(table) * self.block_size:
                if not self.free_blocks:
                    raise RuntimeError(
                        f"Out of KV cache blocks when extending request {request_id!r} "
                        f"at seq_len={current_seq_len}."
                    )
                table.append(self.free_blocks.popleft())


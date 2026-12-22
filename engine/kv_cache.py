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


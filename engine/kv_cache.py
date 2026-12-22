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

    def write_kv(
        self,
        request_id: str,
        layer_idx: int,
        k_new: Tensor,
        v_new: Tensor,
        start_pos: int,
    ) -> None:
        """Write newly computed K/V tensors into the request's physical blocks.

        Args:
            request_id: Active request identifier.
            layer_idx: Transformer layer index in ``[0, num_layers)``.
            k_new: Tensor of shape ``[1, num_heads, n_tokens, head_dim]``.
            v_new: Tensor of shape ``[1, num_heads, n_tokens, head_dim]``.
            start_pos: Logical sequence offset of the first token in ``k_new``.
        """
        if request_id not in self.block_tables:
            raise KeyError(f"Request {request_id!r} is not allocated in BlockManager.")
        if not (0 <= layer_idx < self.num_layers):
            raise IndexError(
                f"layer_idx {layer_idx} out of range [0, {self.num_layers})."
            )
        if k_new.ndim != 4 or v_new.ndim != 4 or k_new.size(0) != 1 or v_new.size(0) != 1:
            raise ValueError(
                f"Expected k_new and v_new with shape [1, num_heads, n_tokens, head_dim], "
                f"got {tuple(k_new.shape)} and {tuple(v_new.shape)}."
            )
        if k_new.shape != v_new.shape:
            raise ValueError(
                f"k_new shape {tuple(k_new.shape)} != v_new shape {tuple(v_new.shape)}."
            )

        n_tokens = k_new.size(2)
        if n_tokens == 0:
            return

        table = self.block_tables[request_id]
        end_pos = start_pos + n_tokens
        capacity = len(table) * self.block_size
        if end_pos > capacity:
            raise RuntimeError(
                f"KV write overflow for request {request_id!r}: writing "
                f"[{start_pos}, {end_pos}) exceeds allocated capacity {capacity}."
            )

        pos = start_pos
        src_offset = 0
        while pos < end_pos:
            logical_block = pos // self.block_size
            block_offset = pos % self.block_size
            space_in_block = self.block_size - block_offset
            chunk = min(space_in_block, end_pos - pos)

            phys_block = table[logical_block]
            self.k_pool[
                phys_block, layer_idx, :, block_offset : block_offset + chunk, :
            ].copy_(k_new[0, :, src_offset : src_offset + chunk, :])
            self.v_pool[
                phys_block, layer_idx, :, block_offset : block_offset + chunk, :
            ].copy_(v_new[0, :, src_offset : src_offset + chunk, :])

            pos += chunk
            src_offset += chunk

        if end_pos > self.token_counts[request_id]:
            self.token_counts[request_id] = end_pos

    def gather_kv(
        self,
        request_id: str,
        layer_idx: int,
        seq_len: int,
    ) -> tuple[Tensor, Tensor]:
        """Gather scattered physical KV blocks into contiguous tensors.

        Returns ``(k, v)`` each of shape ``[1, num_heads, seq_len, head_dim]``.
        This explicit gather is the pure-PyTorch alternative to vLLM's custom
        CUDA PagedAttention kernel.
        """
        if request_id not in self.block_tables:
            raise KeyError(f"Request {request_id!r} is not allocated in BlockManager.")
        if not (0 <= layer_idx < self.num_layers):
            raise IndexError(
                f"layer_idx {layer_idx} out of range [0, {self.num_layers})."
            )
        if seq_len < 0:
            raise ValueError(f"seq_len must be non-negative, got {seq_len}.")

        table = self.block_tables[request_id]
        capacity = len(table) * self.block_size
        if seq_len > capacity:
            raise RuntimeError(
                f"gather_kv overflow for request {request_id!r}: requested "
                f"seq_len={seq_len} exceeds allocated capacity {capacity}."
            )

        out_shape = (1, self.num_heads, seq_len, self.head_dim)
        k_out = torch.empty(out_shape, dtype=self.dtype, device=self.device)
        v_out = torch.empty(out_shape, dtype=self.dtype, device=self.device)

        dst_offset = 0
        logical_block = 0
        while dst_offset < seq_len:
            chunk = min(self.block_size, seq_len - dst_offset)
            phys_block = table[logical_block]
            k_out[0, :, dst_offset : dst_offset + chunk, :].copy_(
                self.k_pool[phys_block, layer_idx, :, :chunk, :]
            )
            v_out[0, :, dst_offset : dst_offset + chunk, :].copy_(
                self.v_pool[phys_block, layer_idx, :, :chunk, :]
            )
            dst_offset += chunk
            logical_block += 1

        return k_out, v_out

    def free(self, request_id: str) -> None:
        """Immediately release all physical blocks owned by ``request_id``."""
        table = self.block_tables.pop(request_id, None)
        self.token_counts.pop(request_id, None)
        if table is None:
            raise KeyError(f"Request {request_id!r} is not allocated in BlockManager.")
        self.free_blocks.extend(table)

    def get_block_table(self, request_id: str) -> list[int]:
        """Return a copy of the request's physical block table."""
        if request_id not in self.block_tables:
            raise KeyError(f"Request {request_id!r} is not allocated in BlockManager.")
        return list(self.block_tables[request_id])

    def get_stats(self) -> dict[str, int | float]:
        """Return live pool utilization and internal fragmentation statistics."""
        free_count = len(self.free_blocks)
        used_count = self.num_blocks - free_count
        total_capacity = self.num_blocks * self.block_size
        reserved_tokens = used_count * self.block_size
        used_tokens = sum(self.token_counts.values())
        internal_waste = reserved_tokens - used_tokens
        utilization_pct = 100.0 * used_count / self.num_blocks
        fragmentation_pct = (
            100.0 * (internal_waste / reserved_tokens) if reserved_tokens > 0 else 0.0
        )
        pool_bytes = (
            self.k_pool.numel() + self.v_pool.numel()
        ) * self.k_pool.element_size()

        return {
            "used_blocks": used_count,
            "free_blocks": free_count,
            "total_blocks": self.num_blocks,
            "block_size": self.block_size,
            "total_capacity_tokens": total_capacity,
            "reserved_tokens": reserved_tokens,
            "used_tokens": used_tokens,
            "internal_waste_tokens": internal_waste,
            "utilization_pct": utilization_pct,
            "fragmentation_waste_pct": fragmentation_pct,
            "pool_bytes": pool_bytes,
            "active_requests": len(self.block_tables),
        }


@dataclass
class PagedKVContext:
    """Per-forward-pass metadata routing attention through ``BlockManager``.

    Attributes:
        block_manager: Shared physical KV block pool.
        request_ids: Request ID for each row in ``input_ids`` (length == batch).
        start_positions: Logical KV write offset for each row in ``input_ids``.
    """

    block_manager: BlockManager
    request_ids: list[str]
    start_positions: list[int]

    def __post_init__(self) -> None:
        if len(self.request_ids) != len(self.start_positions):
            raise ValueError(
                f"request_ids length ({len(self.request_ids)}) must match "
                f"start_positions length ({len(self.start_positions)})."
            )

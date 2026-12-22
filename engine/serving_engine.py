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


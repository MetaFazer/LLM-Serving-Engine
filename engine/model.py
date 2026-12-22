"""From-scratch PyTorch implementation of GPT-2 small with HF weight loading.

Implements embeddings, LayerNorm, causal multi-head self-attention, MLP
(tanh-approximated GELU / ``gelu_new``), Transformer blocks, and tied LM head
without delegating forward computation or generation to Hugging Face.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from engine.config import GPT2Config

if TYPE_CHECKING:
    from engine.kv_cache import PagedKVContext

# Type alias for contiguous per-layer KV cache: list over layers of (K, V),
# where each tensor has shape [batch, n_head, seq_len, head_dim].
KVCache = list[tuple[Tensor, Tensor]]


def gelu_new(x: Tensor) -> Tensor:
    """GPT-2's tanh-approximated GELU activation (HF ``NewGELUActivation``)."""
    return (
        0.5
        * x
        * (
            1.0
            + torch.tanh(
                math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))
            )
        )
    )



"""Configuration dataclasses for GPT-2 small and the serving engine."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class GPT2Config:
    """Architecture configuration for GPT-2 small (124M parameters).

    Matches Hugging Face's ``gpt2`` configuration exactly so pretrained
    weights can be loaded directly without modification to layer dimensions.
    """

    vocab_size: int = 50257
    max_position_embeddings: int = 1024
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    layer_norm_eps: float = 1e-5
    activation: str = "gelu_new"
    eos_token_id: int = 50256
    pad_token_id: int = 50256

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})."
            )

    @property
    def head_dim(self) -> int:
        """Dimension of each attention head."""
        return self.n_embd // self.n_head

    @property
    def mlp_hidden_dim(self) -> int:
        """Inner expansion dimension of the position-wise MLP (4 * n_embd)."""
        return 4 * self.n_embd



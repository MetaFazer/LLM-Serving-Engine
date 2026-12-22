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


@dataclass(frozen=True)
class EngineConfig:
    """Runtime configuration for the paged KV cache and continuous scheduler."""

    block_size: int = 16
    num_blocks: int = 256
    max_running_requests: int = 16
    max_seq_len: int = 256
    device: str = "cpu"
    dtype: str = "float32"
    model_name: str = "gpt2"
    model_config: GPT2Config = field(default_factory=GPT2Config)

    def __post_init__(self) -> None:
        if self.block_size <= 0:
            raise ValueError(f"block_size must be positive, got {self.block_size}.")
        if self.num_blocks <= 0:
            raise ValueError(f"num_blocks must be positive, got {self.num_blocks}.")
        if self.max_running_requests <= 0:
            raise ValueError(
                f"max_running_requests must be positive, got {self.max_running_requests}."
            )
        if self.max_seq_len <= 0 or self.max_seq_len > self.model_config.max_position_embeddings:
            raise ValueError(
                f"max_seq_len ({self.max_seq_len}) must be in "
                f"[1, {self.model_config.max_position_embeddings}]."
            )

    @property
    def total_kv_token_capacity(self) -> int:
        """Total number of token slots across all physical KV cache blocks."""
        return self.block_size * self.num_blocks

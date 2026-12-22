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


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with optional explicit KV cache."""

    def __init__(self, config: GPT2Config) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.head_dim
        self.scale = 1.0 / math.sqrt(self.head_dim)

        # Combined Q, K, V projection matching GPT-2's fused c_attn layer.
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=True)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=True)

    def _split_heads(self, x: Tensor) -> Tensor:
        """Reshape [B, T, n_embd] -> [B, n_head, T, head_dim]."""
        bsz, seq_len, _ = x.shape
        return x.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x: Tensor) -> Tensor:
        """Reshape [B, n_head, T, head_dim] -> [B, T, n_embd]."""
        bsz, _, seq_len, _ = x.shape
        return x.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_embd)

    @staticmethod
    def _build_causal_mask(
        q_len: int,
        kv_len: int,
        past_len: int,
        device: torch.device,
    ) -> Tensor:
        """Return boolean causal mask of shape [1, 1, q_len, kv_len].

        True marks positions that are ALLOWED to be attended to.
        Query index ``i`` sits at sequence offset ``past_len + i`` and may
        attend to keys at offsets ``0 .. past_len + i``.
        """
        q_pos = torch.arange(past_len, past_len + q_len, device=device).unsqueeze(1)
        k_pos = torch.arange(0, kv_len, device=device).unsqueeze(0)
        return (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)

    def _attend(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        past_len: int,
        attention_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Compute explicit causal scaled dot-product attention.

        ``q`` has shape ``[B, n_head, q_len, head_dim]`` and ``k, v`` have
        shape ``[B, n_head, kv_len, head_dim]``.
        """
        q_len = q.size(2)
        kv_len = k.size(2)
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        causal_allowed = self._build_causal_mask(q_len, kv_len, past_len, q.device)
        mask_value = torch.finfo(attn_scores.dtype).min
        attn_scores = attn_scores.masked_fill(~causal_allowed, mask_value)

        if attention_mask is not None:
            if attention_mask.shape != (q.size(0), kv_len):
                raise ValueError(
                    f"attention_mask shape {tuple(attention_mask.shape)} does not match "
                    f"expected ({q.size(0)}, {kv_len})."
                )
            pad_allowed = attention_mask.to(dtype=torch.bool, device=q.device).view(
                q.size(0), 1, 1, kv_len
            )
            attn_scores = attn_scores.masked_fill(~pad_allowed, mask_value)

        # Compute softmax in fp32 for tighter parity, then cast back.
        attn_weights = F.softmax(attn_scores.float(), dim=-1).to(attn_scores.dtype)
        # Replace NaNs that can appear on fully-masked padding query rows.
        if attention_mask is not None:
            attn_weights = torch.nan_to_num(attn_weights, nan=0.0)

        return torch.matmul(attn_weights, v)

    def forward(
        self,
        x: Tensor,
        past_kv: Optional[tuple[Tensor, Tensor]] = None,
        attention_mask: Optional[Tensor] = None,
        use_cache: bool = False,
        paged_ctx: Optional[PagedKVContext] = None,
        layer_idx: int = 0,
    ) -> tuple[Tensor, Optional[tuple[Tensor, Tensor]]]:
        """Compute causal multi-head self-attention.

        Args:
            x: Input hidden states of shape ``[batch, q_len, n_embd]``.
            past_kv: Optional contiguous tuple ``(k_past, v_past)``, each of shape
                ``[batch, n_head, past_len, head_dim]``.
            attention_mask: Optional binary mask of shape ``[batch, kv_len]``
                where ``1`` indicates a valid token and ``0`` indicates padding.
                Here ``kv_len = past_len + q_len``.
            use_cache: If True, return the updated ``(k, v)`` cache tuple.
            paged_ctx: Optional ``PagedKVContext`` to read/write KV tensors via
                ``BlockManager`` (mutually exclusive with ``past_kv``).
            layer_idx: Layer index used when writing/gathering paged KV blocks.

        Returns:
            ``(output, present_kv)`` where ``output`` has shape
            ``[batch, q_len, n_embd]``.
        """
        if past_kv is not None and paged_ctx is not None:
            raise ValueError("past_kv and paged_ctx are mutually exclusive.")

        bsz, q_len, _ = x.shape

        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=-1)

        q = self._split_heads(q)
        k = self._split_heads(k)
        v = self._split_heads(v)

        if paged_ctx is not None:
            if len(paged_ctx.request_ids) != bsz:
                raise ValueError(
                    f"paged_ctx has {len(paged_ctx.request_ids)} requests, "
                    f"but input batch size is {bsz}."
                )
            bm = paged_ctx.block_manager
            per_req_outs: list[Tensor] = []
            for i in range(bsz):
                req_id = paged_ctx.request_ids[i]
                start_pos = paged_ctx.start_positions[i]
                # Write new K/V tokens into scattered physical blocks.
                bm.write_kv(req_id, layer_idx, k[i : i + 1], v[i : i + 1], start_pos)
                # Gather scattered blocks into a temporary contiguous tensor.
                # (Pure-PyTorch alternative to vLLM's custom CUDA PagedAttention.)
                total_len = start_pos + q_len
                k_req, v_req = bm.gather_kv(req_id, layer_idx, total_len)
                per_req_outs.append(
                    self._attend(q[i : i + 1], k_req, v_req, past_len=start_pos)
                )
            out = torch.cat(per_req_outs, dim=0)
            out = self._merge_heads(out)
            out = self.c_proj(out)
            return out, None

        past_len = 0
        if past_kv is not None:
            k_past, v_past = past_kv
            past_len = k_past.size(2)
            k = torch.cat([k_past, k], dim=2)
            v = torch.cat([v_past, v], dim=2)

        present_kv: Optional[tuple[Tensor, Tensor]] = (k, v) if use_cache else None
        out = self._attend(q, k, v, past_len=past_len, attention_mask=attention_mask)
        out = self._merge_heads(out)
        out = self.c_proj(out)
        return out, present_kv


class MLP(nn.Module):
    """Position-wise feed-forward network used in GPT-2."""

    def __init__(self, config: GPT2Config) -> None:
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, config.mlp_hidden_dim, bias=True)
        self.c_proj = nn.Linear(config.mlp_hidden_dim, config.n_embd, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.c_proj(gelu_new(self.c_fc(x)))


class TransformerBlock(nn.Module):
    """Pre-LayerNorm GPT-2 Transformer decoder block."""

    def __init__(self, config: GPT2Config) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, eps=config.layer_norm_eps)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd, eps=config.layer_norm_eps)
        self.mlp = MLP(config)

    def forward(
        self,
        x: Tensor,
        past_kv: Optional[tuple[Tensor, Tensor]] = None,
        attention_mask: Optional[Tensor] = None,
        use_cache: bool = False,
        paged_ctx: Optional[PagedKVContext] = None,
        layer_idx: int = 0,
    ) -> tuple[Tensor, Optional[tuple[Tensor, Tensor]]]:
        attn_out, present_kv = self.attn(
            self.ln_1(x),
            past_kv=past_kv,
            attention_mask=attention_mask,
            use_cache=use_cache,
            paged_ctx=paged_ctx,
            layer_idx=layer_idx,
        )
        x = x + attn_out
        x = x + self.mlp(self.ln_2(x))
        return x, present_kv


class GPT2Model(nn.Module):
    """Custom PyTorch GPT-2 causal language model.

    Supports three modes:
      1. Standard full-sequence forward pass (``past_kv=None``, ``use_cache=False``).
      2. Incremental forward pass with explicit contiguous ``past_kv``,
         ``position_ids``, and ``attention_mask``.
      3. Paged KV forward pass routed through a ``PagedKVContext`` backed by
         ``BlockManager`` (supports both prefill and batched decode).
    """

    def __init__(self, config: Optional[GPT2Config] = None) -> None:
        super().__init__()
        self.config = config or GPT2Config()

        self.wte = nn.Embedding(self.config.vocab_size, self.config.n_embd)
        self.wpe = nn.Embedding(
            self.config.max_position_embeddings, self.config.n_embd
        )
        self.blocks = nn.ModuleList(
            [TransformerBlock(self.config) for _ in range(self.config.n_layer)]
        )
        self.ln_f = nn.LayerNorm(
            self.config.n_embd, eps=self.config.layer_norm_eps
        )
        self.lm_head = nn.Linear(
            self.config.n_embd, self.config.vocab_size, bias=False
        )
        # Weight tying between token embeddings and LM output projection.
        self.lm_head.weight = self.wte.weight

    def forward(
        self,
        input_ids: Tensor,
        past_kv: Optional[KVCache] = None,
        position_ids: Optional[Tensor] = None,
        attention_mask: Optional[Tensor] = None,
        use_cache: bool = False,
        paged_ctx: Optional[PagedKVContext] = None,
    ) -> tuple[Tensor, Optional[KVCache]]:
        """Run a forward pass through GPT-2.

        Args:
            input_ids: Token IDs of shape ``[batch, seq_len]``.
            past_kv: Optional list of length ``n_layer`` holding ``(k, v)`` tensors
                of shape ``[batch, n_head, past_len, head_dim]``.
            position_ids: Optional position indices of shape ``[batch, seq_len]``.
                Defaults to ``[past_len .. past_len + seq_len - 1]``.
            attention_mask: Optional binary mask of shape ``[batch, past_len + seq_len]``
                where ``1`` marks valid tokens and ``0`` marks padding.
            use_cache: Whether to return the updated contiguous KV cache.
            paged_ctx: Optional ``PagedKVContext`` for paged KV reads/writes.

        Returns:
            ``(logits, present_kv)`` where ``logits`` has shape
            ``[batch, seq_len, vocab_size]``.
        """
        if input_ids.ndim != 2:
            raise ValueError(
                f"Expected input_ids with 2 dims [batch, seq_len], got {input_ids.ndim}."
            )
        if past_kv is not None and paged_ctx is not None:
            raise ValueError("past_kv and paged_ctx are mutually exclusive.")

        bsz, seq_len = input_ids.shape
        if paged_ctx is not None:
            if len(paged_ctx.request_ids) != bsz:
                raise ValueError(
                    f"paged_ctx has {len(paged_ctx.request_ids)} requests, "
                    f"but input_ids batch size is {bsz}."
                )
            if position_ids is None:
                position_ids = torch.tensor(
                    [
                        list(range(sp, sp + seq_len))
                        for sp in paged_ctx.start_positions
                    ],
                    dtype=torch.long,
                    device=input_ids.device,
                )
            use_cache = False
        elif past_kv is not None:
            if len(past_kv) != self.config.n_layer:
                raise ValueError(
                    f"past_kv must have {self.config.n_layer} layers, got {len(past_kv)}."
                )
            past_len = past_kv[0][0].size(2)
            if position_ids is None:
                pos = torch.arange(
                    past_len,
                    past_len + seq_len,
                    dtype=torch.long,
                    device=input_ids.device,
                )
                position_ids = pos.unsqueeze(0).expand(bsz, -1)
        else:
            if position_ids is None:
                pos = torch.arange(
                    0, seq_len, dtype=torch.long, device=input_ids.device
                )
                position_ids = pos.unsqueeze(0).expand(bsz, -1)

        if position_ids.shape != (bsz, seq_len):
            raise ValueError(
                f"position_ids shape {tuple(position_ids.shape)} does not match "
                f"input_ids shape ({bsz}, {seq_len})."
            )

        if (position_ids >= self.config.max_position_embeddings).any():
            max_pos = int(position_ids.max().item())
            raise ValueError(
                f"Position index {max_pos} exceeds max_position_embeddings "
                f"({self.config.max_position_embeddings})."
            )

        hidden_states = self.wte(input_ids) + self.wpe(position_ids)

        present_kv: Optional[KVCache] = [] if use_cache else None
        for layer_idx, block in enumerate(self.blocks):
            layer_past = past_kv[layer_idx] if past_kv is not None else None
            hidden_states, layer_present = block(
                hidden_states,
                past_kv=layer_past,
                attention_mask=attention_mask,
                use_cache=use_cache,
                paged_ctx=paged_ctx,
                layer_idx=layer_idx,
            )
            if present_kv is not None and layer_present is not None:
                present_kv.append(layer_present)

        hidden_states = self.ln_f(hidden_states)
        logits = self.lm_head(hidden_states)
        return logits, present_kv

    @classmethod
    def from_pretrained_hf(
        cls,
        model_name: str = "gpt2",
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> "GPT2Model":
        """Load official Hugging Face GPT-2 weights into this custom model.

        Properly transposes Hugging Face's ``Conv1D`` weight matrices
        (``c_attn``, ``c_proj``, ``c_fc``) to match ``nn.Linear`` layout and
        preserves weight tying between ``wte`` and ``lm_head``.
        """
        from transformers import AutoModelForCausalLM

        hf_model = AutoModelForCausalLM.from_pretrained(model_name)
        hf_cfg = hf_model.config

        config = GPT2Config(
            vocab_size=hf_cfg.vocab_size,
            max_position_embeddings=hf_cfg.n_positions,
            n_layer=hf_cfg.n_layer,
            n_head=hf_cfg.n_head,
            n_embd=hf_cfg.n_embd,
            layer_norm_eps=hf_cfg.layer_norm_epsilon,
            activation=getattr(hf_cfg, "activation_function", "gelu_new"),
            eos_token_id=hf_cfg.eos_token_id,
            pad_token_id=hf_cfg.eos_token_id,
        )

        model = cls(config)
        hf_sd = hf_model.state_dict()

        # Layers stored as Conv1D in Hugging Face (in_features, out_features)
        # must be transposed for nn.Linear (out_features, in_features).
        transposed_suffixes = (
            "attn.c_attn.weight",
            "attn.c_proj.weight",
            "mlp.c_fc.weight",
            "mlp.c_proj.weight",
        )

        with torch.no_grad():
            model.wte.weight.copy_(hf_sd["transformer.wte.weight"])
            model.wpe.weight.copy_(hf_sd["transformer.wpe.weight"])
            model.ln_f.weight.copy_(hf_sd["transformer.ln_f.weight"])
            model.ln_f.bias.copy_(hf_sd["transformer.ln_f.bias"])

            for i in range(config.n_layer):
                hf_prefix = f"transformer.h.{i}"
                dst = model.blocks[i]

                dst.ln_1.weight.copy_(hf_sd[f"{hf_prefix}.ln_1.weight"])
                dst.ln_1.bias.copy_(hf_sd[f"{hf_prefix}.ln_1.bias"])
                dst.ln_2.weight.copy_(hf_sd[f"{hf_prefix}.ln_2.weight"])
                dst.ln_2.bias.copy_(hf_sd[f"{hf_prefix}.ln_2.bias"])

                mapping = [
                    (dst.attn.c_attn.weight, f"{hf_prefix}.attn.c_attn.weight"),
                    (dst.attn.c_attn.bias, f"{hf_prefix}.attn.c_attn.bias"),
                    (dst.attn.c_proj.weight, f"{hf_prefix}.attn.c_proj.weight"),
                    (dst.attn.c_proj.bias, f"{hf_prefix}.attn.c_proj.bias"),
                    (dst.mlp.c_fc.weight, f"{hf_prefix}.mlp.c_fc.weight"),
                    (dst.mlp.c_fc.bias, f"{hf_prefix}.mlp.c_fc.bias"),
                    (dst.mlp.c_proj.weight, f"{hf_prefix}.mlp.c_proj.weight"),
                    (dst.mlp.c_proj.bias, f"{hf_prefix}.mlp.c_proj.bias"),
                ]
                for param, hf_key in mapping:
                    src = hf_sd[hf_key]
                    if hf_key.endswith(transposed_suffixes):
                        src = src.t()
                    if param.shape != src.shape:
                        raise ValueError(
                            f"Shape mismatch for {hf_key}: expected {param.shape}, "
                            f"got {src.shape}."
                        )
                    param.copy_(src)

        # Ensure input/output embeddings remain tied.
        model.lm_head.weight = model.wte.weight
        model.to(device=device, dtype=dtype)
        model.eval()
        return model

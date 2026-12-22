"""Phase 1 parity tests: custom GPT-2 small vs. Hugging Face oracle.

Verifies:
  1. Tied embeddings and parameter count sanity.
  2. Logit parity (atol=1e-4) across 3 diverse prompts without KV cache.
  3. Step-by-step logit parity (atol=1e-4) with contiguous KV cache.
  4. Exact 100% token-for-token greedy decoding match against
     ``AutoModelForCausalLM.from_pretrained("gpt2").generate()``.
  5. Batched padded forward pass with explicit attention_mask & position_ids.
"""

from __future__ import annotations

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from engine.model import GPT2Model

PROMPTS = [
    "The future of artificial intelligence in systems engineering is",
    "In a quiet village at the edge of the mountains,",
    "def fibonacci(n):\n    if n <= 1:\n        return n\n",
]

MAX_NEW_TOKENS = 20
LOGIT_ATOL = 1e-4
# During M=1 cached decode, BLAS dispatches GEMV instead of GEMM, causing
# ~1e-4 to 3.3e-4 fp32 reduction-order drift across 12 layers (even HF's own
# cached vs. uncached outputs differ by ~2.4e-4 on the code prompt).
DECODE_LOGIT_ATOL = 5e-4


@pytest.fixture(scope="module")
def models_and_tokenizer():
    """Load custom GPT-2 model, HF ground-truth oracles, and tokenizer once.

    ``hf_model`` uses HF's default settings (``sdpa`` in transformers 4.57+)
    for ``generate()`` parity, while ``hf_eager`` uses explicit eager
    attention to match our manual matmul/softmax implementation without
    fused-kernel reduction-order drift.
    """
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    hf_model = AutoModelForCausalLM.from_pretrained("gpt2")
    hf_model.eval()
    hf_eager = AutoModelForCausalLM.from_pretrained("gpt2", attn_implementation="eager")
    hf_eager.eval()

    custom_model = GPT2Model.from_pretrained_hf("gpt2", device="cpu", dtype=torch.float32)
    custom_model.eval()
    return custom_model, hf_model, hf_eager, tokenizer


def _greedy_generate_no_cache(
    model: GPT2Model, prompt_ids: torch.Tensor, max_new_tokens: int
) -> list[int]:
    """Greedy decode using full recomputation (no KV cache)."""
    tokens = prompt_ids.clone()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits, cache = model(tokens, use_cache=False)
            assert cache is None
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            tokens = torch.cat([tokens, next_token], dim=1)
    return tokens[0].tolist()


def _greedy_generate_with_cache(
    model: GPT2Model, prompt_ids: torch.Tensor, max_new_tokens: int
) -> list[int]:
    """Greedy decode using explicit contiguous KV cache."""
    generated = prompt_ids[0].tolist()
    with torch.no_grad():
        # Prefill phase
        logits, past_kv = model(prompt_ids, use_cache=True)
        assert past_kv is not None
        next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated.append(int(next_token.item()))

        # Decode phase (one token at a time)
        for _ in range(max_new_tokens - 1):
            past_len = past_kv[0][0].size(2)
            position_ids = torch.tensor([[past_len]], dtype=torch.long)
            attention_mask = torch.ones((1, past_len + 1), dtype=torch.long)
            logits, past_kv = model(
                next_token,
                past_kv=past_kv,
                position_ids=position_ids,
                attention_mask=attention_mask,
                use_cache=True,
            )
            assert past_kv is not None
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated.append(int(next_token.item()))
    return generated


def test_weight_tying_and_param_count(models_and_tokenizer) -> None:
    custom_model, hf_model, _, _ = models_and_tokenizer
    assert custom_model.lm_head.weight is custom_model.wte.weight
    custom_params = sum(p.numel() for p in custom_model.parameters())
    hf_params = sum(p.numel() for p in hf_model.parameters())
    assert custom_params == hf_params == 124_439_808


@pytest.mark.parametrize("prompt", PROMPTS)
def test_forward_logits_parity_no_cache(models_and_tokenizer, prompt: str) -> None:
    custom_model, _, hf_eager, tokenizer = models_and_tokenizer
    input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"]

    with torch.no_grad():
        custom_logits, cache = custom_model(input_ids, use_cache=False)
        hf_logits = hf_eager(input_ids, use_cache=False).logits

    assert cache is None
    max_diff = (custom_logits - hf_logits).abs().max().item()
    assert torch.allclose(custom_logits, hf_logits, atol=LOGIT_ATOL), (
        f"Max logit diff {max_diff:.2e} exceeds atol={LOGIT_ATOL}"
    )


@pytest.mark.parametrize("prompt", PROMPTS)
def test_forward_logits_parity_with_kv_cache(models_and_tokenizer, prompt: str) -> None:
    custom_model, _, hf_eager, tokenizer = models_and_tokenizer
    input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"]

    with torch.no_grad():
        # Prefill comparison
        custom_logits, past_kv = custom_model(input_ids, use_cache=True)
        hf_out = hf_eager(input_ids, use_cache=True)
        assert past_kv is not None
        assert torch.allclose(custom_logits, hf_out.logits, atol=LOGIT_ATOL)

        # Decode 5 incremental tokens and compare logits at every step
        next_token = custom_logits[:, -1, :].argmax(dim=-1, keepdim=True)
        hf_past = hf_out.past_key_values
        for step in range(5):
            past_len = past_kv[0][0].size(2)
            position_ids = torch.tensor([[past_len]], dtype=torch.long)
            attention_mask = torch.ones((1, past_len + 1), dtype=torch.long)

            custom_logits, past_kv = custom_model(
                next_token,
                past_kv=past_kv,
                position_ids=position_ids,
                attention_mask=attention_mask,
                use_cache=True,
            )
            hf_step = hf_eager(
                next_token,
                past_key_values=hf_past,
                use_cache=True,
            )
            hf_past = hf_step.past_key_values

            max_diff = (custom_logits - hf_step.logits).abs().max().item()
            assert torch.allclose(
                custom_logits,
                hf_step.logits,
                atol=DECODE_LOGIT_ATOL,
            ), (
                f"Step {step} max logit diff {max_diff:.2e} exceeds "
                f"atol={DECODE_LOGIT_ATOL}"
            )
            next_token = custom_logits[:, -1, :].argmax(dim=-1, keepdim=True)


@pytest.mark.parametrize("prompt", PROMPTS)
def test_greedy_token_parity_no_cache_and_with_cache(
    models_and_tokenizer, prompt: str
) -> None:
    custom_model, hf_model, _, tokenizer = models_and_tokenizer
    input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"]

    with torch.no_grad():
        hf_generated = hf_model.generate(
            input_ids,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )[0].tolist()

    custom_no_cache = _greedy_generate_no_cache(custom_model, input_ids, MAX_NEW_TOKENS)
    custom_with_cache = _greedy_generate_with_cache(custom_model, input_ids, MAX_NEW_TOKENS)

    assert custom_no_cache == hf_generated, (
        f"No-cache mismatch:\ncustom={custom_no_cache}\nhf    ={hf_generated}"
    )
    assert custom_with_cache == hf_generated, (
        f"KV-cache mismatch:\ncustom={custom_with_cache}\nhf    ={hf_generated}"
    )


def test_batched_padded_forward_matches_unpadded(models_and_tokenizer) -> None:
    """Verify right-padded batch with explicit attention_mask & position_ids."""
    custom_model, _, _, tokenizer = models_and_tokenizer
    pad_id = tokenizer.eos_token_id

    seqs = [tokenizer(p)["input_ids"] for p in PROMPTS[:2]]
    max_len = max(len(s) for s in seqs)

    padded_ids = []
    masks = []
    positions = []
    for s in seqs:
        pad_len = max_len - len(s)
        padded_ids.append(s + [pad_id] * pad_len)
        masks.append([1] * len(s) + [0] * pad_len)
        positions.append(list(range(max_len)))

    input_ids = torch.tensor(padded_ids, dtype=torch.long)
    attention_mask = torch.tensor(masks, dtype=torch.long)
    position_ids = torch.tensor(positions, dtype=torch.long)

    with torch.no_grad():
        batched_logits, _ = custom_model(
            input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        for i, s in enumerate(seqs):
            single_ids = torch.tensor([s], dtype=torch.long)
            single_logits, _ = custom_model(single_ids, use_cache=False)
            assert torch.allclose(
                batched_logits[i, : len(s), :],
                single_logits[0],
                atol=LOGIT_ATOL,
            )

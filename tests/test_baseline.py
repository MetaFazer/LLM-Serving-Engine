"""Phase 2 tests: static batching baseline parity and memory-waste telemetry.

Verifies:
  1. A static batch of 4 prompts with different prompt lengths and different
     ``max_new_tokens`` matches Hugging Face ``generate()`` 100% token for token.
  2. Single-request convenience API matches Hugging Face ``generate()``.
  3. Contiguous KV buffer waste (%), peak reserved vs. used tokens/bytes, and
     head-of-line wasted decode steps are accurately instrumented.
  4. Requests exceeding ``max_seq_len`` raise a clear ``ValueError``.
"""

from __future__ import annotations

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from engine.baseline import BaselineRequest, StaticBatchEngine
from engine.model import GPT2Model

BATCH_SPECS = [
    ("short-1", "Hello", 6),
    ("med-1", "The principles of operating systems virtual memory teach us that", 18),
    ("short-2", "Once upon a time in", 10),
    ("long-1", "def binary_search(arr, target):\n    left, right = 0, len(arr) - 1\n", 24),
]

MAX_SEQ_LEN = 256


@pytest.fixture(scope="module")
def baseline_env():
    """Load custom model, HF oracle, tokenizer, and StaticBatchEngine once."""
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    hf_model = AutoModelForCausalLM.from_pretrained("gpt2")
    hf_model.eval()

    custom_model = GPT2Model.from_pretrained_hf("gpt2", device="cpu", dtype=torch.float32)
    engine = StaticBatchEngine(custom_model, tokenizer, max_seq_len=MAX_SEQ_LEN)
    return engine, hf_model, tokenizer


def _hf_greedy_generate(
    hf_model, tokenizer, prompt: str, max_new_tokens: int
) -> list[int]:
    """Ground-truth HF greedy token IDs (prompt + generated, stops at EOS)."""
    input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"]
    with torch.no_grad():
        out = hf_model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )
    return out[0].tolist()


def test_static_batch_token_parity_and_waste(baseline_env) -> None:
    engine, hf_model, tokenizer = baseline_env
    requests = [
        BaselineRequest(request_id=rid, prompt=prompt, max_new_tokens=max_new)
        for rid, prompt, max_new in BATCH_SPECS
    ]

    metrics = engine.generate_batch(requests, batch_size=4)
    assert len(metrics.results) == 4

    # 1. Exact token-for-token parity against HF generate()
    for res, (rid, prompt, max_new) in zip(metrics.results, BATCH_SPECS):
        assert res.request_id == rid
        expected = _hf_greedy_generate(hf_model, tokenizer, prompt, max_new)
        assert res.all_token_ids == expected, (
            f"Mismatch for {rid}:\n"
            f"  baseline={res.all_token_ids}\n"
            f"  hf      ={expected}"
        )

    # 2. Check KV memory reservation and waste calculations
    expected_reserved = 4 * MAX_SEQ_LEN
    expected_used = sum(r.total_tokens for r in metrics.results)
    expected_waste = 100.0 * (1.0 - expected_used / expected_reserved)

    assert metrics.peak_kv_reserved_tokens == expected_reserved
    assert metrics.total_kv_reserved_tokens == expected_reserved
    assert metrics.total_kv_used_tokens == expected_used
    assert metrics.peak_kv_used_tokens == expected_used
    assert metrics.kv_memory_waste_pct == pytest.approx(expected_waste, abs=1e-6)
    assert metrics.kv_memory_waste_pct > 50.0  # short prompts in 256-token buffers

    # Exact byte scaling
    expected_bytes_per_tok = 2 * 12 * 12 * 64 * 4  # 73,728 bytes (fp32)
    assert metrics.kv_bytes_per_token == expected_bytes_per_tok
    assert metrics.peak_kv_reserved_bytes == expected_reserved * expected_bytes_per_tok
    assert metrics.total_kv_used_bytes == expected_used * expected_bytes_per_tok

    # 3. Head-of-line blocking: shorter requests incur wasted decode steps
    max_gen = max(len(r.generated_ids) for r in metrics.results)
    expected_wasted_steps = sum(max_gen - len(r.generated_ids) for r in metrics.results)
    assert metrics.total_wasted_decode_steps == expected_wasted_steps
    assert metrics.total_wasted_decode_steps > 0

    # 4. Throughput and latency telemetry are populated and positive
    assert metrics.total_time_s > 0.0
    assert metrics.throughput_tok_s > 0.0
    assert metrics.mean_ttft_s > 0.0
    assert metrics.mean_latency_s >= metrics.mean_ttft_s
    assert metrics.p95_latency_s >= metrics.mean_latency_s


def test_single_request_parity(baseline_env) -> None:
    engine, hf_model, tokenizer = baseline_env
    prompt = "Large language model serving systems optimize"
    max_new = 12

    metrics = engine.generate_single(prompt, max_new_tokens=max_new)
    assert len(metrics.results) == 1
    expected = _hf_greedy_generate(hf_model, tokenizer, prompt, max_new)
    assert metrics.results[0].all_token_ids == expected
    assert metrics.total_wasted_decode_steps == 0
    assert metrics.total_kv_reserved_tokens == MAX_SEQ_LEN


def test_multi_batch_and_max_seq_len_validation(baseline_env) -> None:
    engine, _, _ = baseline_env
    requests = [
        BaselineRequest(request_id=f"r-{i}", prompt=p, max_new_tokens=4)
        for i, (_, p, _) in enumerate(BATCH_SPECS)
    ]
    # Run in 2 batches of size 2
    metrics = engine.generate_batch(requests, batch_size=2)
    assert metrics.peak_kv_reserved_tokens == 2 * MAX_SEQ_LEN
    assert metrics.total_kv_reserved_tokens == 4 * MAX_SEQ_LEN
    assert metrics.total_kv_used_tokens == sum(r.total_tokens for r in metrics.results)

    # Exceeding max_seq_len raises ValueError
    with pytest.raises(ValueError, match="exceeding max_seq_len"):
        engine.generate_single("Hello", max_new_tokens=MAX_SEQ_LEN)

"""Phase 4 tests: continuous batching eviction, block reuse, and HF parity.

Verifies:
  1. 8 concurrent requests with heavily skewed ``max_new_tokens``
     (``[5, 60, 8, 50, 10, 45, 6, 40]``) under constrained ``num_blocks``:
       - Requests genuinely wait until early ones finish and free blocks.
       - Short requests complete strictly before long requests.
       - All physical KV blocks return to 0 used at completion.
       - Every single request matches Hugging Face ``generate()`` token for token.
  2. Preemption & recompute under aggressive memory pressure still preserves
     zero leaked blocks and 100% token-for-token greedy parity.
  3. Structured per-step telemetry log format is emitted.
"""

from __future__ import annotations

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from engine.config import EngineConfig
from engine.model import GPT2Model
from engine.serving_engine import ServingEngine

SKEWED_WORKLOAD = [
    ("s1", "The fastest way to learn systems", 5),
    ("l1", "Operating systems manage virtual memory by", 60),
    ("s2", "In distributed consensus algorithms,", 8),
    ("l2", "def quicksort(arr):\n    if len(arr) <= 1:\n", 50),
    ("s3", "PyTorch tensors store contiguous", 10),
    ("l3", "Once upon a time in a bustling port city,", 45),
    ("s4", "Continuous batching improves", 6),
    ("l4", "The key advantage of paged attention is", 40),
]


@pytest.fixture(scope="module")
def serving_env():
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    hf_model = AutoModelForCausalLM.from_pretrained("gpt2")
    hf_model.eval()
    custom_model = GPT2Model.from_pretrained_hf("gpt2", device="cpu", dtype=torch.float32)
    return custom_model, hf_model, tokenizer


def _hf_greedy_generate(
    hf_model, tokenizer, prompt: str, max_new_tokens: int
) -> list[int]:
    inp = tokenizer(prompt, return_tensors="pt")["input_ids"]
    with torch.no_grad():
        out = hf_model.generate(
            inp,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )
    return out[0].tolist()


def test_continuous_batching_skewed_workload_parity_and_reuse(serving_env) -> None:
    custom_model, hf_model, tokenizer = serving_env
    # Constrained pool: 16 blocks * 16 tokens = 256 token slots across 8 requests
    # (which collectively need >300 tokens if all ran simultaneously), forcing
    # waiting + immediate block reuse once short requests finish.
    cfg = EngineConfig(
        block_size=16,
        num_blocks=16,
        max_running_requests=4,
        device="cpu",
        model_config=custom_model.config,
    )
    engine = ServingEngine(custom_model, tokenizer, config=cfg)

    for rid, prompt, max_new in SKEWED_WORKLOAD:
        engine.add_request(
            prompt=prompt,
            max_new_tokens=max_new,
            temperature=0.0,
            request_id=rid,
        )

    completed = engine.run_until_complete()
    assert len(completed) == len(SKEWED_WORKLOAD)

    # 1. Confirm telemetry logs captured queuing (waiting > 0) and exact format.
    assert len(engine.step_logs) > 0
    assert any("waiting=" in line and "waiting=0" not in line for line in engine.step_logs)
    assert engine.step_logs[0].startswith("[Step 1] running=")
    assert "blocks=" in engine.step_logs[0]
    assert "finished=" in engine.step_logs[0]

    # 2. Short requests MUST complete strictly before long requests.
    completion_pos = {rid: idx for idx, rid in enumerate(engine.completion_order)}
    short_ids = ["s1", "s2", "s3", "s4"]
    long_ids = ["l1", "l2", "l3", "l4"]
    # Every short request in the first wave finishes before its long peers finish.
    assert completion_pos["s1"] < completion_pos["l1"]
    assert completion_pos["s2"] < completion_pos["l1"]
    assert completion_pos["s2"] < completion_pos["l2"]
    assert max(completion_pos[s] for s in short_ids) < completion_pos["l1"]
    assert max(completion_pos[s] for s in short_ids) < max(
        completion_pos[l] for l in long_ids
    )

    # 3. Zero leaked blocks at the end.
    stats = engine.block_manager.get_stats()
    assert stats["used_blocks"] == 0
    assert stats["free_blocks"] == cfg.num_blocks
    assert stats["active_requests"] == 0

    # 4. Exact 100% token-for-token parity against HF generate() for all 8 requests.
    by_id = {req.request_id: req for req in completed}
    for rid, prompt, max_new in SKEWED_WORKLOAD:
        expected = _hf_greedy_generate(hf_model, tokenizer, prompt, max_new)
        actual = by_id[rid].all_token_ids
        assert actual == expected, (
            f"Parity mismatch for {rid}:\n  engine={actual}\n  hf    ={expected}"
        )


def test_preemption_recompute_preserves_parity_and_frees_all_blocks(serving_env) -> None:
    """Tight block pool triggers preemption during decode while keeping exact parity."""
    custom_model, hf_model, tokenizer = serving_env
    # Each prompt (~7-9 tokens) fits in 1 block of 16 tokens initially, so both
    # admit together (2/4 blocks used). As both grow past 16 tokens and then 32
    # tokens, both contend for the 5th block -> forces preemption & recompute.
    cfg = EngineConfig(
        block_size=16,
        num_blocks=4,
        max_running_requests=2,
        device="cpu",
        model_config=custom_model.config,
    )
    engine = ServingEngine(custom_model, tokenizer, config=cfg)
    specs = [
        ("p1", "Artificial intelligence systems rely heavily on", 30),
        ("p2", "Virtual memory paging allows processes to", 30),
    ]
    for rid, prompt, max_new in specs:
        engine.add_request(prompt=prompt, max_new_tokens=max_new, request_id=rid)

    completed = engine.run_until_complete()
    assert len(completed) == 2
    assert engine.scheduler.total_preemptions >= 1

    # All blocks must be returned to the free pool.
    assert engine.block_manager.get_stats()["used_blocks"] == 0
    assert engine.block_manager.get_stats()["free_blocks"] == 4

    # Still 100% token-for-token identical to HF generate()!
    by_id = {r.request_id: r for r in completed}
    for rid, prompt, max_new in specs:
        expected = _hf_greedy_generate(hf_model, tokenizer, prompt, max_new)
        assert by_id[rid].all_token_ids == expected

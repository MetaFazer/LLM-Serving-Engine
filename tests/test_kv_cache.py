"""Phase 3 tests: BlockManager unit tests and Paged KV parity across boundaries.

Verifies:
  1. Physical KV pool shape ``[num_blocks, num_layers, num_heads, block_size, head_dim]``.
  2. Dynamic block allocation across boundaries (15 -> 16 -> 17 -> 32 -> 33).
  3. Immediate freeing, block reuse, and OOM rejection (``can_allocate == False``).
  4. Interleaved writes/gathers across non-contiguous blocks with zero leakage.
  5. Exact 100% token-for-token parity generating 40 tokens with Paged KV
     (``block_size=16``, spanning multiple blocks) vs. Hugging Face ``generate()``.
  6. Batched paged decode with heterogeneous sequence lengths and scattered blocks.
"""

from __future__ import annotations

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from engine.kv_cache import BlockManager, PagedKVContext
from engine.model import GPT2Model


def _make_small_bm(num_blocks: int = 8, block_size: int = 16) -> BlockManager:
    return BlockManager(
        num_blocks=num_blocks,
        block_size=block_size,
        num_layers=2,
        num_heads=4,
        head_dim=8,
        dtype=torch.float32,
        device="cpu",
    )


def test_pool_shape_and_initial_stats() -> None:
    bm = _make_small_bm(num_blocks=8, block_size=16)
    expected_shape = (8, 2, 4, 16, 8)
    assert tuple(bm.k_pool.shape) == expected_shape
    assert tuple(bm.v_pool.shape) == expected_shape

    stats = bm.get_stats()
    assert stats["used_blocks"] == 0
    assert stats["free_blocks"] == 8
    assert stats["total_blocks"] == 8
    assert stats["total_capacity_tokens"] == 128
    assert stats["fragmentation_waste_pct"] == 0.0
    assert stats["active_requests"] == 0


def test_block_boundary_allocation_and_free() -> None:
    bm = _make_small_bm(num_blocks=6, block_size=16)
    # Allocate 15 tokens -> 1 block (indices 0..14 used, slot 15 still free)
    table = bm.allocate_prompt("req-a", 15)
    assert len(table) == 1
    assert bm.get_stats()["used_blocks"] == 1

    # Slot 15 fits in block 0 (15 % 16 != 0)
    bm.append_slot("req-a", 15)
    assert len(bm.get_block_table("req-a")) == 1

    # Slot 16 crosses boundary -> allocates 2nd block
    bm.append_slot("req-a", 16)
    assert len(bm.get_block_table("req-a")) == 2

    # Slot 17 stays in 2nd block
    bm.append_slot("req-a", 17)
    assert len(bm.get_block_table("req-a")) == 2

    # Slot 32 crosses boundary -> allocates 3rd block
    bm.append_slot("req-a", 32)
    assert len(bm.get_block_table("req-a")) == 3

    # Slot 33 stays in 3rd block
    bm.append_slot("req-a", 33)
    assert len(bm.get_block_table("req-a")) == 3
    assert bm.get_stats()["used_blocks"] == 3
    assert bm.get_stats()["free_blocks"] == 3

    # Free immediately returns all 3 blocks
    bm.free("req-a")
    assert bm.get_stats()["used_blocks"] == 0
    assert bm.get_stats()["free_blocks"] == 6
    assert bm.get_stats()["active_requests"] == 0

    with pytest.raises(KeyError):
        bm.free("req-a")


def test_oom_rejection() -> None:
    bm = _make_small_bm(num_blocks=3, block_size=16)
    assert bm.can_allocate(48) is True
    assert bm.can_allocate(49) is False

    bm.allocate_prompt("r1", 32)  # uses 2 blocks, 1 left
    assert bm.can_allocate(16) is True
    assert bm.can_allocate(17) is False

    with pytest.raises(RuntimeError, match="Out of KV cache blocks"):
        bm.allocate_prompt("r2", 20)

    bm.allocate_prompt("r2", 16)  # uses last block
    assert bm.get_stats()["free_blocks"] == 0
    assert bm.can_append_slot(16) is False
    assert bm.can_append_slot(15) is True

    with pytest.raises(RuntimeError, match="Out of KV cache blocks"):
        bm.append_slot("r2", 16)

    # Freeing r1 restores capacity for r2 to grow
    bm.free("r1")
    assert bm.can_append_slot(16) is True
    bm.append_slot("r2", 16)
    assert len(bm.get_block_table("r2")) == 2


def test_interleaved_non_contiguous_write_and_gather() -> None:
    bm = _make_small_bm(num_blocks=6, block_size=4)
    torch.manual_seed(42)

    bm.allocate_prompt("a", 4)  # gets block 0
    bm.allocate_prompt("b", 4)  # gets block 1
    bm.append_slot("a", 4)      # gets block 2
    bm.append_slot("b", 4)      # gets block 3
    bm.append_slot("a", 8)      # gets block 4

    assert bm.get_block_table("a") == [0, 2, 4]
    assert bm.get_block_table("b") == [1, 3]

    k_a = torch.randn(1, 4, 10, 8)
    v_a = torch.randn(1, 4, 10, 8)
    k_b = torch.randn(1, 4, 7, 8)
    v_b = torch.randn(1, 4, 7, 8)

    bm.write_kv("a", layer_idx=1, k_new=k_a, v_new=v_a, start_pos=0)
    bm.write_kv("b", layer_idx=1, k_new=k_b, v_new=v_b, start_pos=0)

    gk_a, gv_a = bm.gather_kv("a", layer_idx=1, seq_len=10)
    gk_b, gv_b = bm.gather_kv("b", layer_idx=1, seq_len=7)

    assert torch.equal(gk_a, k_a)
    assert torch.equal(gv_a, v_a)
    assert torch.equal(gk_b, k_b)
    assert torch.equal(gv_b, v_b)

    stats = bm.get_stats()
    assert stats["used_blocks"] == 5
    assert stats["reserved_tokens"] == 20
    assert stats["used_tokens"] == 17
    assert stats["internal_waste_tokens"] == 3
    assert stats["fragmentation_waste_pct"] == pytest.approx(15.0)


@pytest.fixture(scope="module")
def paged_model_env():
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    hf_model = AutoModelForCausalLM.from_pretrained("gpt2")
    hf_model.eval()
    custom_model = GPT2Model.from_pretrained_hf("gpt2", device="cpu", dtype=torch.float32)
    return custom_model, hf_model, tokenizer


def test_paged_kv_40_token_parity_across_multiple_blocks(paged_model_env) -> None:
    """Generate 40 new tokens with block_size=16 (spanning >= 3 scattered blocks)."""
    custom_model, hf_model, tokenizer = paged_model_env
    prompt = "Paging virtual memory blocks allows large language models to"
    prompt_ids = tokenizer.encode(prompt)
    max_new_tokens = 40

    bm = BlockManager(
        num_blocks=16,
        block_size=16,
        num_layers=custom_model.config.n_layer,
        num_heads=custom_model.config.n_head,
        head_dim=custom_model.config.head_dim,
        dtype=torch.float32,
        device="cpu",
    )

    # Fragment the free list first using a dummy request so physical blocks
    # allocated to our real request are genuinely non-contiguous.
    bm.allocate_prompt("frag-0", 16)
    bm.allocate_prompt("req", len(prompt_ids))
    bm.allocate_prompt("frag-1", 16)

    with torch.no_grad():
        input_ids = torch.tensor([prompt_ids], dtype=torch.long)
        logits, cache = custom_model(
            input_ids,
            paged_ctx=PagedKVContext(bm, ["req"], [0]),
        )
        assert cache is None
        generated = list(prompt_ids)
        next_tok = int(logits[:, -1, :].argmax(dim=-1).item())
        generated.append(next_tok)

        for _ in range(max_new_tokens - 1):
            cur_len = len(generated) - 1
            bm.append_slot("req", cur_len)
            step_input = torch.tensor([[next_tok]], dtype=torch.long)
            logits, _ = custom_model(
                step_input,
                paged_ctx=PagedKVContext(bm, ["req"], [cur_len]),
            )
            next_tok = int(logits[:, -1, :].argmax(dim=-1).item())
            generated.append(next_tok)

        hf_out = hf_model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )[0].tolist()

    # Confirm the request spanned at least 3 blocks and used non-contiguous IDs.
    req_blocks = bm.get_block_table("req")
    assert len(req_blocks) >= 3
    assert generated == hf_out, (
        f"Paged KV parity mismatch!\n  paged={generated}\n  hf   ={hf_out}"
    )

    # Free everything and verify zero leaked blocks.
    bm.free("frag-0")
    bm.free("req")
    bm.free("frag-1")
    assert bm.get_stats()["used_blocks"] == 0
    assert bm.get_stats()["free_blocks"] == 16


def test_batched_paged_decode_parity(paged_model_env) -> None:
    """Two requests of different prompt lengths decoding together in one batch."""
    custom_model, hf_model, tokenizer = paged_model_env
    prompts = [
        ("r-short", "Hello world"),
        ("r-long", "The architecture of modern transformer inference engines relies on"),
    ]
    max_new = 18

    bm = BlockManager(
        num_blocks=16,
        block_size=8,
        num_layers=custom_model.config.n_layer,
        num_heads=custom_model.config.n_head,
        head_dim=custom_model.config.head_dim,
        dtype=torch.float32,
        device="cpu",
    )

    seqs: dict[str, list[int]] = {}
    last_tokens: dict[str, int] = {}

    with torch.no_grad():
        # Individual prefills
        for rid, text in prompts:
            ids = tokenizer.encode(text)
            bm.allocate_prompt(rid, len(ids))
            logits, _ = custom_model(
                torch.tensor([ids], dtype=torch.long),
                paged_ctx=PagedKVContext(bm, [rid], [0]),
            )
            first_tok = int(logits[:, -1, :].argmax(dim=-1).item())
            seqs[rid] = ids + [first_tok]
            last_tokens[rid] = first_tok

        # Interleaved batched decode across heterogeneous sequence lengths
        for _ in range(max_new - 1):
            rids = [rid for rid, _ in prompts]
            start_positions = [len(seqs[rid]) - 1 for rid in rids]
            for rid, sp in zip(rids, start_positions):
                bm.append_slot(rid, sp)
            step_ids = torch.tensor(
                [[last_tokens[rid]] for rid in rids], dtype=torch.long
            )
            logits, _ = custom_model(
                step_ids,
                paged_ctx=PagedKVContext(bm, rids, start_positions),
            )
            for i, rid in enumerate(rids):
                tok = int(logits[i, -1, :].argmax(dim=-1).item())
                seqs[rid].append(tok)
                last_tokens[rid] = tok

        for rid, text in prompts:
            inp = tokenizer(text, return_tensors="pt")["input_ids"]
            hf_out = hf_model.generate(
                inp,
                max_new_tokens=max_new,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )[0].tolist()
            assert seqs[rid] == hf_out, f"Mismatch for {rid}"
            bm.free(rid)

    assert bm.get_stats()["used_blocks"] == 0

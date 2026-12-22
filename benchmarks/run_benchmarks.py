"""Phase 6 synthetic workload benchmark: Static+Contiguous vs. Continuous+Paged.

Generates a reproducible synthetic workload (fixed seed, 32 requests, prompt
lengths 10-40 tokens, 70% short 10-25 output tokens, 30% long 80-140 output
tokens) and runs the exact same workload on:
  1. ``StaticBatchEngine`` (fixed batches, contiguous ``max_seq_len`` KV buffers,
     no early eviction).
  2. ``ServingEngine`` (iteration-level continuous batching, paged KV blocks,
     immediate eviction & block reuse).

Outputs:
  - Formatted comparison table to stdout
  - ``benchmarks/results/metrics.json``
  - ``benchmarks/results/throughput_latency.png``
  - ``benchmarks/results/memory_waste.png``
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from transformers import AutoTokenizer

from engine.baseline import BaselineRequest, StaticBatchEngine
from engine.config import EngineConfig
from engine.model import GPT2Model
from engine.serving_engine import ServingEngine

SEED = 42
NUM_REQUESTS = 32
BATCH_SIZE = 8
MAX_SEQ_LEN = 256
BLOCK_SIZE = 16
NUM_BLOCKS = 256
BYTES_PER_MB = 1024.0 * 1024.0

RESULTS_DIR = PROJECT_ROOT / "benchmarks" / "results"

# Diverse seed sentences repeated/sliced cleanly to hit target prompt token lengths.
BASE_SNIPPETS = [
    "Modern large language model serving engines balance throughput and latency carefully.",
    "Virtual memory paging decouples logical token addresses from contiguous physical RAM.",
    "Continuous batching schedules requests at every decode iteration to eliminate stalls.",
    "In distributed systems engineering, tail latency often matters more than mean latency.",
    "PyTorch executes transformer attention across layers using cached key and value tensors.",
    "A well-designed benchmark isolates memory fragmentation from scheduling overhead.",
    "Operating systems reclaim freed page frames immediately for newly arriving processes.",
    "When short and long queries share a static batch, fast requests suffer head-of-line delay.",
]


@dataclass(frozen=True)
class WorkloadItem:
    request_id: str
    prompt: str
    prompt_len: int
    max_new_tokens: int
    is_long: bool


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * frac


def build_synthetic_workload(
    tokenizer,
    num_requests: int = NUM_REQUESTS,
    seed: int = SEED,
) -> list[WorkloadItem]:
    """Generate a deterministic skewed workload (70% short, 30% long)."""
    rng = random.Random(seed)
    items: list[WorkloadItem] = []

    for i in range(num_requests):
        target_prompt_len = rng.randint(10, 40)
        is_long = rng.random() >= 0.70
        max_new = rng.randint(80, 140) if is_long else rng.randint(10, 25)

        # Assemble enough tokens from diverse snippets, then trim to exact length.
        snippet_pool = BASE_SNIPPETS[i % len(BASE_SNIPPETS) :] + BASE_SNIPPETS[: i % len(BASE_SNIPPETS)]
        text = " ".join(snippet_pool)
        ids = tokenizer.encode(text)[:target_prompt_len]
        prompt = tokenizer.decode(ids)
        # Re-encode to confirm exact token length used by both engines.
        actual_len = len(tokenizer.encode(prompt))
        items.append(
            WorkloadItem(
                request_id=f"bench-{i:02d}",
                prompt=prompt,
                prompt_len=actual_len,
                max_new_tokens=max_new,
                is_long=is_long,
            )
        )
    return items


def run_static_baseline(
    model: GPT2Model,
    tokenizer,
    workload: list[WorkloadItem],
) -> dict[str, object]:
    """Run all requests through StaticBatchEngine with t=0 burst arrival times."""
    print("\n[1/2] Running Static Batching + Contiguous KV Cache baseline...", flush=True)
    engine = StaticBatchEngine(
        model=model,
        tokenizer=tokenizer,
        max_seq_len=MAX_SEQ_LEN,
        device="cpu",
    )

    kv_bpt = engine.kv_bytes_per_token
    all_ttfts: list[float] = []
    all_latencies: list[float] = []
    total_gen_tokens = 0
    total_reserved_tokens = 0
    total_used_tokens = 0
    peak_reserved_tokens = 0
    peak_used_tokens = 0
    total_wasted_decode_steps = 0

    t0 = time.perf_counter()
    for start in range(0, len(workload), BATCH_SIZE):
        chunk = workload[start : start + BATCH_SIZE]
        batch_reqs = [
            BaselineRequest(
                request_id=item.request_id,
                prompt=item.prompt,
                max_new_tokens=item.max_new_tokens,
                temperature=0.0,
            )
            for item in chunk
        ]
        batch_offset = time.perf_counter() - t0
        m = engine.generate_batch(batch_reqs, batch_size=len(chunk))

        for r in m.results:
            all_ttfts.append(batch_offset + r.ttft_s)
            all_latencies.append(batch_offset + r.latency_s)

        total_gen_tokens += m.total_generated_tokens
        total_reserved_tokens += m.total_kv_reserved_tokens
        total_used_tokens += m.total_kv_used_tokens
        peak_reserved_tokens = max(peak_reserved_tokens, m.peak_kv_reserved_tokens)
        peak_used_tokens = max(peak_used_tokens, m.peak_kv_used_tokens)
        total_wasted_decode_steps += m.total_wasted_decode_steps

        batch_idx = start // BATCH_SIZE + 1
        num_batches = math.ceil(len(workload) / BATCH_SIZE)
        print(
            f"  Batch {batch_idx}/{num_batches} done | "
            f"gen={m.total_generated_tokens} tok | "
            f"wasted_steps={m.total_wasted_decode_steps} | "
            f"elapsed={time.perf_counter() - t0:.2f}s",
            flush=True,
        )

    total_time = time.perf_counter() - t0
    waste_pct = 100.0 * (1.0 - total_used_tokens / total_reserved_tokens)
    peak_waste_pct = 100.0 * (1.0 - peak_used_tokens / peak_reserved_tokens)

    return {
        "name": "Static + Contiguous",
        "total_time_s": total_time,
        "total_generated_tokens": total_gen_tokens,
        "throughput_tok_s": total_gen_tokens / total_time,
        "mean_ttft_s": sum(all_ttfts) / len(all_ttfts),
        "mean_latency_s": sum(all_latencies) / len(all_latencies),
        "p95_latency_s": _percentile(all_latencies, 95.0),
        "peak_kv_reserved_tokens": peak_reserved_tokens,
        "peak_kv_used_tokens": peak_used_tokens,
        "peak_kv_reserved_mb": (peak_reserved_tokens * kv_bpt) / BYTES_PER_MB,
        "peak_kv_used_mb": (peak_used_tokens * kv_bpt) / BYTES_PER_MB,
        "total_kv_reserved_tokens": total_reserved_tokens,
        "total_kv_used_tokens": total_used_tokens,
        "kv_waste_pct": waste_pct,
        "peak_kv_waste_pct": peak_waste_pct,
        "total_wasted_decode_steps": total_wasted_decode_steps,
        "total_preemptions": 0,
        "total_steps": None,
    }


def run_continuous_paged(
    model: GPT2Model,
    tokenizer,
    workload: list[WorkloadItem],
) -> dict[str, object]:
    """Run all requests through ServingEngine with t=0 burst arrival times."""
    print("\n[2/2] Running Continuous Batching + Paged KV Cache engine...", flush=True)
    cfg = EngineConfig(
        block_size=BLOCK_SIZE,
        num_blocks=NUM_BLOCKS,
        max_running_requests=BATCH_SIZE,
        max_seq_len=MAX_SEQ_LEN,
        device="cpu",
        model_config=model.config,
    )
    engine = ServingEngine(model=model, tokenizer=tokenizer, config=cfg)
    kv_bpt = engine.kv_bytes_per_token

    t0 = time.perf_counter()
    for item in workload:
        req = engine.add_request(
            prompt=item.prompt,
            max_new_tokens=item.max_new_tokens,
            temperature=0.0,
            request_id=item.request_id,
        )
        req.arrival_time = t0

    step = 0
    while engine.has_pending():
        engine.step()
        step += 1
        if step % 25 == 0 or not engine.has_pending():
            m = engine.get_metrics()
            print(
                f"  Step {step:>3} | done={m['completed_requests']:>2}/{len(workload)} | "
                f"running={m['running']} waiting={m['waiting']} | "
                f"blocks={m['blocks_used']}/{m['blocks_total']} | "
                f"elapsed={time.perf_counter() - t0:.2f}s",
                flush=True,
            )

    total_time = time.perf_counter() - t0
    completed = engine.completed_requests
    assert engine.block_manager.get_stats()["used_blocks"] == 0, "Leaked KV blocks!"

    ttfts = [r.ttft_s for r in completed if r.ttft_s is not None]
    latencies = [r.latency_s for r in completed if r.latency_s is not None]
    total_gen_tokens = sum(len(r.generated_ids) for r in completed)

    # Exact per-request block reservation vs. valid tokens (apples-to-apples with baseline).
    total_used_tokens = sum(r.total_seq_len for r in completed)
    total_reserved_tokens = sum(
        math.ceil(r.total_seq_len / BLOCK_SIZE) * BLOCK_SIZE for r in completed
    )
    waste_pct = 100.0 * (1.0 - total_used_tokens / total_reserved_tokens)

    peak_reserved_tokens = engine.peak_blocks_used * BLOCK_SIZE
    peak_used_tokens = engine.peak_tokens_used
    peak_waste_pct = 100.0 * (1.0 - peak_used_tokens / peak_reserved_tokens)

    return {
        "name": "Continuous + Paged",
        "total_time_s": total_time,
        "total_generated_tokens": total_gen_tokens,
        "throughput_tok_s": total_gen_tokens / total_time,
        "mean_ttft_s": sum(ttfts) / len(ttfts),
        "mean_latency_s": sum(latencies) / len(latencies),
        "p95_latency_s": _percentile(latencies, 95.0),
        "peak_kv_reserved_tokens": peak_reserved_tokens,
        "peak_kv_used_tokens": peak_used_tokens,
        "peak_kv_reserved_mb": (peak_reserved_tokens * kv_bpt) / BYTES_PER_MB,
        "peak_kv_used_mb": (peak_used_tokens * kv_bpt) / BYTES_PER_MB,
        "total_kv_reserved_tokens": total_reserved_tokens,
        "total_kv_used_tokens": total_used_tokens,
        "kv_waste_pct": waste_pct,
        "peak_kv_waste_pct": peak_waste_pct,
        "total_wasted_decode_steps": 0,
        "total_preemptions": engine.scheduler.total_preemptions,
        "total_steps": engine.scheduler.step_count,
    }


def _annotate_bars(ax, bars, fmt: str = "{:.2f}") -> None:
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            fmt.format(height),
            xy=(bar.get_x() + bar.get_width() / 2.0, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )



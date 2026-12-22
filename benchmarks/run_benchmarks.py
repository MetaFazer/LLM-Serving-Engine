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



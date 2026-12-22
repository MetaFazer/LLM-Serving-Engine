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


def generate_charts(
    static_m: dict[str, object],
    paged_m: dict[str, object],
    out_dir: Path,
) -> None:
    """Create throughput/latency and KV memory waste comparison PNG charts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = ["Static +\nContiguous KV", "Continuous +\nPaged KV"]
    colors = ["#7B8794", "#2563EB"]

    # --- Chart 1: Throughput & Latency ---
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
    fig.suptitle(
        f"Static vs. Continuous Batching — GPT-2 Small CPU ({NUM_REQUESTS} Skewed Requests)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )

    # Panel 1: Throughput
    tp_vals = [float(static_m["throughput_tok_s"]), float(paged_m["throughput_tok_s"])]
    bars = axes[0].bar(labels, tp_vals, color=colors, width=0.58)
    _annotate_bars(axes[0], bars, "{:.1f}")
    speedup = tp_vals[1] / tp_vals[0]
    axes[0].set_title(f"Total Throughput ({speedup:.2f}x)", fontweight="bold")
    axes[0].set_ylabel("Tokens / sec (higher is better)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].set_axisbelow(True)
    axes[0].set_ylim(0, max(tp_vals) * 1.22)

    # Panel 2: Mean & p95 End-to-End Latency
    x = [0, 1]
    width = 0.34
    mean_lat = [float(static_m["mean_latency_s"]), float(paged_m["mean_latency_s"])]
    p95_lat = [float(static_m["p95_latency_s"]), float(paged_m["p95_latency_s"])]
    b1 = axes[1].bar([v - width / 2 for v in x], mean_lat, width, label="Mean", color="#2563EB")
    b2 = axes[1].bar([v + width / 2 for v in x], p95_lat, width, label="p95", color="#F59E0B")
    _annotate_bars(axes[1], b1, "{:.1f}s")
    _annotate_bars(axes[1], b2, "{:.1f}s")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_title("End-to-End Latency", fontweight="bold")
    axes[1].set_ylabel("Seconds (lower is better)")
    axes[1].legend(frameon=False)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    axes[1].set_axisbelow(True)
    axes[1].set_ylim(0, max(p95_lat) * 1.22)

    # Panel 3: Mean TTFT
    ttft_vals = [float(static_m["mean_ttft_s"]), float(paged_m["mean_ttft_s"])]
    bars = axes[2].bar(labels, ttft_vals, color=colors, width=0.58)
    _annotate_bars(axes[2], bars, "{:.2f}s")
    axes[2].set_title("Mean Time to First Token (TTFT)", fontweight="bold")
    axes[2].set_ylabel("Seconds (lower is better)")
    axes[2].grid(axis="y", linestyle="--", alpha=0.4)
    axes[2].set_axisbelow(True)
    axes[2].set_ylim(0, max(ttft_vals) * 1.22)

    fig.tight_layout()
    fig.savefig(out_dir / "throughput_latency.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # --- Chart 2: KV Memory Reserved vs Used & Waste % ---
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))
    fig.suptitle(
        f"KV Cache Memory Efficiency — Contiguous vs. Paged (block_size={BLOCK_SIZE})",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )

    x = [0, 1]
    width = 0.34
    reserved_mb = [
        float(static_m["peak_kv_reserved_mb"]),
        float(paged_m["peak_kv_reserved_mb"]),
    ]
    used_mb = [
        float(static_m["peak_kv_used_mb"]),
        float(paged_m["peak_kv_used_mb"]),
    ]
    b1 = axes[0].bar(
        [v - width / 2 for v in x], reserved_mb, width, label="Peak Reserved", color="#DC2626"
    )
    b2 = axes[0].bar(
        [v + width / 2 for v in x], used_mb, width, label="Peak Used", color="#16A34A"
    )
    _annotate_bars(axes[0], b1, "{:.1f}")
    _annotate_bars(axes[0], b2, "{:.1f}")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_title("Peak KV Memory (MB)", fontweight="bold")
    axes[0].set_ylabel("MB")
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].set_axisbelow(True)
    axes[0].set_ylim(0, max(reserved_mb) * 1.22)

    waste_vals = [float(static_m["kv_waste_pct"]), float(paged_m["kv_waste_pct"])]
    bars = axes[1].bar(labels, waste_vals, color=["#DC2626", "#16A34A"], width=0.58)
    _annotate_bars(axes[1], bars, "{:.1f}%")
    reduction = waste_vals[0] - waste_vals[1]
    axes[1].set_title(f"KV Memory Wasted (-{reduction:.1f} pp)", fontweight="bold")
    axes[1].set_ylabel("Waste % (lower is better)")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    axes[1].set_axisbelow(True)
    axes[1].set_ylim(0, max(waste_vals) * 1.25)

    fig.tight_layout()
    fig.savefig(out_dir / "memory_waste.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def print_comparison_table(
    static_m: dict[str, object],
    paged_m: dict[str, object],
) -> None:
    """Print a crisp side-by-side summary table."""
    speedup = float(paged_m["throughput_tok_s"]) / float(static_m["throughput_tok_s"])
    waste_reduction_pp = float(static_m["kv_waste_pct"]) - float(paged_m["kv_waste_pct"])
    waste_rel_reduction = 100.0 * waste_reduction_pp / float(static_m["kv_waste_pct"])

    rows = [
        (
            "Total Time (s)",
            f"{static_m['total_time_s']:.2f}",
            f"{paged_m['total_time_s']:.2f}",
            f"{static_m['total_time_s'] / paged_m['total_time_s']:.2f}x faster",
        ),
        (
            "Total Throughput (tok/s)",
            f"{static_m['throughput_tok_s']:.2f}",
            f"{paged_m['throughput_tok_s']:.2f}",
            f"{speedup:.2f}x",
        ),
        (
            "Mean Latency (s)",
            f"{static_m['mean_latency_s']:.2f}",
            f"{paged_m['mean_latency_s']:.2f}",
            f"{(paged_m['mean_latency_s'] / static_m['mean_latency_s'] - 1) * 100:+.1f}%",
        ),
        (
            "p95 Latency (s)",
            f"{static_m['p95_latency_s']:.2f}",
            f"{paged_m['p95_latency_s']:.2f}",
            f"{(paged_m['p95_latency_s'] / static_m['p95_latency_s'] - 1) * 100:+.1f}%",
        ),
        (
            "Mean TTFT (s)",
            f"{static_m['mean_ttft_s']:.2f}",
            f"{paged_m['mean_ttft_s']:.2f}",
            f"{(paged_m['mean_ttft_s'] / static_m['mean_ttft_s'] - 1) * 100:+.1f}%",
        ),
        (
            "Peak KV Reserved (MB)",
            f"{static_m['peak_kv_reserved_mb']:.2f}",
            f"{paged_m['peak_kv_reserved_mb']:.2f}",
            f"-{(1 - paged_m['peak_kv_reserved_mb'] / static_m['peak_kv_reserved_mb']) * 100:.1f}%",
        ),
        (
            "Peak KV Used (MB)",
            f"{static_m['peak_kv_used_mb']:.2f}",
            f"{paged_m['peak_kv_used_mb']:.2f}",
            "actual active",
        ),
        (
            "KV Memory Wasted (%)",
            f"{static_m['kv_waste_pct']:.1f}%",
            f"{paged_m['kv_waste_pct']:.1f}%",
            f"-{waste_reduction_pp:.1f} pp ({waste_rel_reduction:.1f}% less)",
        ),
        (
            "Wasted Decode Steps",
            f"{static_m['total_wasted_decode_steps']}",
            f"{paged_m['total_wasted_decode_steps']}",
            "eliminated",
        ),
    ]

    print("\n" + "=" * 86)
    print(f"{'Metric':<28} | {'Static + Contig':>16} | {'Cont. + Paged':>15} | {'Delta':>18}")
    print("-" * 86)
    for metric, s_val, p_val, delta in rows:
        print(f"{metric:<28} | {s_val:>16} | {p_val:>15} | {delta:>18}")
    print("=" * 86)


def main() -> None:
    print("=== Phase 6: Synthetic Workload Benchmarks ===")
    print(
        f"Config: requests={NUM_REQUESTS}, batch/max_running={BATCH_SIZE}, "
        f"max_seq_len={MAX_SEQ_LEN}, block_size={BLOCK_SIZE}, "
        f"num_blocks={NUM_BLOCKS}, seed={SEED}, device=cpu"
    )

    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    model = GPT2Model.from_pretrained_hf("gpt2", device="cpu", dtype=torch.float32)

    workload = build_synthetic_workload(tokenizer)
    n_long = sum(1 for item in workload if item.is_long)
    n_short = len(workload) - n_long
    avg_prompt = sum(item.prompt_len for item in workload) / len(workload)
    avg_out = sum(item.max_new_tokens for item in workload) / len(workload)
    print(
        f"Workload: {n_short} short + {n_long} long | "
        f"avg_prompt={avg_prompt:.1f} tok | avg_max_new={avg_out:.1f} tok"
    )

    static_metrics = run_static_baseline(model, tokenizer, workload)
    paged_metrics = run_continuous_paged(model, tokenizer, workload)

    print_comparison_table(static_metrics, paged_metrics)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    speedup = float(paged_metrics["throughput_tok_s"]) / float(static_metrics["throughput_tok_s"])
    waste_reduction_pp = float(static_metrics["kv_waste_pct"]) - float(paged_metrics["kv_waste_pct"])
    waste_rel_reduction_pct = 100.0 * waste_reduction_pp / float(static_metrics["kv_waste_pct"])

    payload = {
        "config": {
            "seed": SEED,
            "num_requests": NUM_REQUESTS,
            "batch_size": BATCH_SIZE,
            "max_seq_len": MAX_SEQ_LEN,
            "block_size": BLOCK_SIZE,
            "num_blocks": NUM_BLOCKS,
            "device": "cpu",
            "dtype": "float32",
            "model": "gpt2",
            "short_requests": n_short,
            "long_requests": n_long,
            "avg_prompt_tokens": avg_prompt,
            "avg_max_new_tokens": avg_out,
        },
        "static_contiguous": static_metrics,
        "continuous_paged": paged_metrics,
        "comparison": {
            "throughput_speedup_x": speedup,
            "kv_waste_reduction_pp": waste_reduction_pp,
            "kv_waste_relative_reduction_pct": waste_rel_reduction_pct,
        },
        "workload_summary": [asdict(item) for item in workload],
    }

    metrics_path = RESULTS_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    generate_charts(static_metrics, paged_metrics, RESULTS_DIR)

    print(f"\nSaved metrics : {metrics_path}")
    print(f"Saved charts  : {RESULTS_DIR / 'throughput_latency.png'}")
    print(f"                {RESULTS_DIR / 'memory_waste.png'}")


if __name__ == "__main__":
    main()

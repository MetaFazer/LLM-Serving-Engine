# LLM Serving Engine (Continuous Batching + Paged KV Cache)

A production-style, from-scratch **LLM Serving Engine** in Python and PyTorch running **GPT-2 small (`gpt2`, 124M parameters)** on CPU (with optional CUDA support). Built without black-box `model.generate()` calls, verified **100% token-for-token** against Hugging Face's `generate()` oracle across every layer of the stack.

---

## Why This Exists: Two Core Serving Bottlenecks

Naive LLM inference servers suffer from two well-known systems problems:

1. **Head-of-line blocking (Static Batching):** Grouping prompts into fixed batches forces short requests to sit idle in occupied batch slots—running dummy decode steps—until the longest sequence in the batch hits `<EOS>` or `max_new_tokens`.
2. **KV cache fragmentation (Contiguous Allocation):** Pre-allocating a contiguous KV buffer sized to `max_seq_len` per request wastes the majority of memory on shorter prompts and completions.

This engine solves both from first principles:

- **Iteration-level Continuous Batching (`engine/scheduler.py`):** Admits waiting requests whenever capacity frees up, batches heterogeneous-length decode steps together, preempts safely under extreme block pressure, and immediately evicts finished requests at every single decode step.
- **OS-Style Paged KV Cache (`engine/kv_cache.py`):** Pre-allocates one physical KV block pool (`[num_blocks, num_layers, num_heads, block_size, head_dim]`), dynamically assigns fixed-size blocks (`block_size=16`) via per-request `block_tables`, allocates a new block only on `block_size` boundaries, and immediately returns freed blocks to a `deque` free list.

---

## Architecture

```mermaid
flowchart LR
    Client["Async Clients<br/>(HTTP / SSE)"] -->|POST /generate/stream| API["FastAPI Server<br/>(server/app.py)"]
    API -->|GET /metrics, /health| Metrics["Live Telemetry<br/>Snapshot"]
    API -->|asyncio.Queue inbox| Loop["Background Engine Loop<br/>(asyncio.to_thread)"]
    Loop --> Engine["ServingEngine<br/>(engine/serving_engine.py)"]
    Engine --> Sched["Scheduler<br/>waiting / running queues<br/>FCFS + preemption + eviction"]
    Engine --> Model["Custom GPT-2 Small<br/>(engine/model.py)<br/>wte/wpe, LN, MHA, MLP, tied LM head"]
    Sched <-->|allocate / append / free| BM["BlockManager<br/>(engine/kv_cache.py)<br/>free_blocks + block_tables"]
    Model <-->|write_kv / gather_kv<br/>via PagedKVContext| Pool["Physical KV Block Pool<br/>k_pool, v_pool<br/>[num_blocks, L, H, block_size, D]"]
    Engine -->|SSE token stream| API
```

---

## Benchmarks

Reproducible synthetic workload (`seed=42`, `32` requests arriving at `t=0`: `22` short `10–25` output tokens, `10` long `80–140` output tokens, average prompt `23.8` tokens, `batch_size / max_running = 8`, `max_seq_len = 256`, `block_size = 16`, `num_blocks = 256`, `gpt2` fp32 on CPU):

| Metric | Static + Contiguous KV | Continuous + Paged KV | Delta |
| :--- | :---: | :---: | :---: |
| Total Time (s) | 107.28 | 48.16 | **2.23x faster** |
| Total Throughput (tok/s) | 13.92 | 31.00 | **2.23x** |
| Mean End-to-End Latency (s) | 54.87 | 20.74 | **-62.2%** |
| p95 End-to-End Latency (s) | 103.86 | 47.06 | **-54.7%** |
| Mean Time to First Token — TTFT (s) | 46.13 | 10.69 | **-76.8%** |
| Peak KV Memory Reserved (MB) | 144.00 | 56.25 | **-60.9%** |
| Peak KV Memory Used (MB) | 47.11 | 50.77 | actual active |
| **KV Memory Wasted (%)** | **72.5%** | **10.9%** | **-61.6 pp (85.0% less)** |
| Wasted Decode Steps | 2,571 | 0 | **eliminated** |

*Raw metrics:* [benchmarks/results/metrics.json](benchmarks/results/metrics.json)

### Throughput & Latency
![Throughput and Latency Comparison](benchmarks/results/throughput_latency.png)

### KV Memory Efficiency
![KV Memory Reserved vs Used and Waste Percentage](benchmarks/results/memory_waste.png)

---


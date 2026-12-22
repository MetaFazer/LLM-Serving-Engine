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

## Design Tradeoffs

- **Honest PagedAttention (`gather_kv` vs. Custom CUDA Kernel):** Production vLLM computes attention directly over non-contiguous physical blocks inside a fused CUDA PagedAttention kernel. Because this repository targets pure PyTorch (CPU-first with optional CUDA), `BlockManager.gather_kv()` explicitly gathers a request's scattered blocks via its `block_table` into a temporary contiguous `[1, num_heads, seq_len, head_dim]` tensor right before scaled dot-product attention. This preserves exact virtual-memory paging semantics (dynamic allocation, minimal internal fragmentation, immediate block reuse) while trading gather copy overhead for portability and readability.
- **CPU-First fp32 Execution:** Running GPT-2 small in `float32` on CPU keeps the project reproducible on any laptop without a GPU. During full-sequence/prefill passes our custom model matches Hugging Face's eager attention bit-for-bit (`0.0` max logit diff); during `M=1` incremental decode, BLAS GEMV-vs-GEMM dispatch creates `~1e-4` to `3.3e-4` fp32 drift across 12 layers (even HF's own cached vs. uncached outputs differ by `~2.4e-4` on code prompts), while greedy decoding remains **100% token-for-token identical** to `AutoModelForCausalLM.from_pretrained("gpt2").generate()`.
- **Preemption Strategy:** Under tight block budgets when multiple running requests cross a `block_size` boundary simultaneously, the scheduler preempts the newest decode request back to the front of `waiting` and recomputes its KV prefix upon re-admission, avoiding OOM crashes and maintaining exact greedy parity.
- **Single-Request Prefill Within a Step:** Newly admitted requests run prefill individually before existing decode requests run as one batched paged forward pass, keeping prefill/decode masking simple and free of cross-request padding.

---

## Repository Structure

```text
llm-serving-engine/
├── engine/
│   ├── __init__.py          # Public package exports
│   ├── config.py            # GPT2Config & EngineConfig dataclasses
│   ├── model.py             # From-scratch PyTorch GPT-2 small + HF weight loader
│   ├── kv_cache.py          # Physical KV pool, BlockManager & PagedKVContext
│   ├── request.py           # Request dataclass & lifecycle states
│   ├── scheduler.py         # Iteration-level continuous batching scheduler
│   ├── serving_engine.py    # High-level engine coordinating model, KV pool & scheduler
│   └── baseline.py          # Static-batching baseline with contiguous KV buffers
├── server/
│   ├── __init__.py
│   └── app.py               # FastAPI SSE streaming server (/generate/stream, /metrics, /health)
├── scripts/
│   ├── verify_env.py        # Phase 0 environment & gpt2 download check
│   └── test_client.py       # Async httpx client firing 6 concurrent SSE requests
├── benchmarks/
│   ├── run_benchmarks.py    # Reproducible Static vs. Continuous benchmark suite
│   └── results/             # metrics.json, throughput_latency.png, memory_waste.png
├── tests/
│   ├── test_model.py        # Custom GPT-2 vs. HF logit & greedy parity tests
│   ├── test_baseline.py     # Static batching parity & memory waste tests
│   ├── test_kv_cache.py     # BlockManager unit tests & multi-block Paged KV parity
│   └── test_scheduler.py    # Skewed concurrency, eviction, preemption & parity tests
├── pytest.ini
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Install Dependencies & Verify Environment
```bash
pip install -r requirements.txt
python -u scripts/verify_env.py
```

### 2. Run the Full Test Suite
```powershell
# PowerShell (set HF_HUB_OFFLINE="1" once gpt2 is cached to skip Hub update checks)
$env:HF_HUB_OFFLINE="1"; pytest -v
```
```bash
# Bash
HF_HUB_OFFLINE=1 pytest -v
```

### 3. Launch the Streaming Server & Concurrent Client
**Terminal 1 — Start FastAPI SSE server**
```powershell
# PowerShell
$env:HF_HUB_OFFLINE="1"; uvicorn server.app:app --host 127.0.0.1 --port 8000
```
```bash
# Bash
HF_HUB_OFFLINE=1 uvicorn server.app:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — Fire 6 concurrent streaming prompts & check `/metrics`**
```bash
python -u scripts/test_client.py --url http://127.0.0.1:8000
```

Optional environment variables for `server/app.py`: `LLM_BLOCK_SIZE` (default `16`), `LLM_NUM_BLOCKS` (default `256`), `LLM_MAX_RUNNING` (default `16`), `LLM_DEVICE` (default `cpu`), `LLM_MODEL_NAME` (default `gpt2`).

### 4. Reproduce Benchmarks & Charts
```powershell
# PowerShell
$env:HF_HUB_OFFLINE="1"; python -u benchmarks/run_benchmarks.py
```
```bash
# Bash
HF_HUB_OFFLINE=1 python -u benchmarks/run_benchmarks.py
```

---

## Verification Summary

- `tests/test_model.py` — tied weights, param count (`124,439,808`), logit parity, greedy token parity (no-cache & contiguous KV), batched padded forward.
- `tests/test_baseline.py` — static batch parity across variable prompt & output lengths, single-request parity, waste % & wasted-decode-step telemetry.
- `tests/test_kv_cache.py` — physical pool shape, block boundary transitions (`15 -> 16 -> 17 -> 32 -> 33`), freeing/reuse, OOM rejection, interleaved non-contiguous writes/gathers, 40-token multi-block Paged KV parity, batched paged decode parity.
- `tests/test_scheduler.py` — 8 skewed concurrent requests under constrained `num_blocks=16` (queuing, short-before-long completion, zero leaked blocks, 100% HF parity) and aggressive preemption/recompute parity (`num_blocks=4`).
